import Foundation
import HydraCore
import HydraFormat
import HydraReference
import Testing

@testable import HydraMetal

/// The chain of trust runs from OpenAI to the GPU: an independent transcription of
/// `gpt_oss/torch/model.py` produces reference vectors; `HydraReference` reproduces them
/// to 1e-12; these tests check that the Metal kernels reproduce `HydraReference`. Every
/// link is verified separately.
struct AttentionKernelTests {

    static func deterministic(_ count: Int, seed: UInt64) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z = z ^ (z >> 31)
            return Float(Double(z % 20000) / 10000.0 - 1.0)
        }
    }

    /// Deviation relative to the vector's magnitude, not to each component: near zero, the
    /// per-component relative deviation measures catastrophic cancellation, not the kernel.
    static func deviation(_ actual: [Float], _ expected: [Double]) -> Double {
        var scale = 0.0
        for value in expected { scale = max(scale, abs(value)) }
        var worst = 0.0
        for (a, e) in zip(actual, expected) {
            worst = max(worst, abs(Double(a) - e) / max(scale, 1e-9))
        }
        return worst
    }

    @Test("RMSNorm: the GPU agrees with the CPU reference")
    func rmsNorm() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let size = 2880  // GPT-OSS's real dimension
        let x = Self.deterministic(size, seed: 11)
        let scale = Self.deterministic(size, seed: 12).map { $0 * 0.5 + 1.0 }

        let gpu = try kernels.rmsNorm(x, scale: scale)
        // The scale goes through a BF16 round trip on the GPU side: the reference must see the
        // same values, otherwise we would measure the quantization and not the kernel.
        let quantized = BF16.decode(BF16.encode(scale)).map(Double.init)
        let cpu = ReferenceOps.rmsNorm(x.map(Double.init), scale: quantized, eps: 1e-5)

        #expect(Self.deviation(gpu, cpu) < 1e-6)
    }

    @Test("RoPE: the GPU agrees, split into halves included")
    func rope() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let heads = 8, headDim = 64
        let x = Self.deterministic(heads * headDim, seed: 21)

        let (cosTable, sinTable) = ReferenceOps.cosSin(positions: [137])
        let cos = cosTable[0].map(Float.init)
        let sin = sinTable[0].map(Float.init)

        let gpu = try kernels.applyRoPE(x, heads: heads, headDim: headDim, cos: cos, sin: sin)

        for head in 0..<heads {
            let slice = Array(x[(head * headDim)..<((head + 1) * headDim)]).map(Double.init)
            let cpu = ReferenceOps.applyRoPE(
                slice, cos: cos.map(Double.init), sin: sin.map(Double.init))
            let actual = Array(gpu[(head * headDim)..<((head + 1) * headDim)])
            #expect(Self.deviation(actual, cpu) < 1e-6, "head \(head)")
        }
    }

    @Test("SwiGLU: the GPU reproduces the asymmetric clamping and the +1")
    func swiglu() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        var x = Self.deterministic(2 * 2880, seed: 31).map { $0 * 12.0 }
        // Values that cross the thresholds in both directions.
        x[0] = 20; x[1] = -20; x[2] = -20; x[3] = 20

        let gpu = try kernels.swiglu(x)
        let cpu = ReferenceOps.swiglu(x.map(Double.init))

        #expect(gpu.count == x.count / 2)
        #expect(Self.deviation(gpu, cpu) < 1e-6)
    }

    @Test("Attention with sinks: the GPU agrees, in full attention")
    func attentionFull() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let qHeads = 64, kvHeads = 8, headDim = 64, keyCount = 40  // GQA groups of 8, as shipped
        let qMult = qHeads / kvHeads

        let query = Self.deterministic(qHeads * headDim, seed: 41)
        let k = Self.deterministic(keyCount * kvHeads * headDim, seed: 42)
        let v = Self.deterministic(keyCount * kvHeads * headDim, seed: 43)
        let sinks = Self.deterministic(qHeads, seed: 44)
        let smScale = 1.0 / Float(headDim).squareRoot()

        let gpu = try kernels.attentionDecode(
            query: query, kCache: k.map(Float16.init), vCache: v.map(Float16.init),
            sinks: sinks, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            keyCount: keyCount, smScale: smScale)

        // Reference: a single query, at the last position, against every key.
        // The cache is FP16 and the sinks BF16 on the GPU side: the reference must see the
        // same values so that the deviation measured is the kernel's.
        let kQuantized = k.map { Double(Float16($0)) }
        let vQuantized = v.map { Double(Float16($0)) }
        let sinkQuantized = BF16.decode(BF16.encode(sinks)).map(Double.init)

        for head in 0..<qHeads {
            let kvHead = head / qMult
            var accumulator = [Double](repeating: 0, count: headDim)
            var logits = [Double](repeating: 0, count: keyCount)
            var peak = sinkQuantized[head]
            for key in 0..<keyCount {
                var dot = 0.0
                for i in 0..<headDim {
                    dot += Double(query[head * headDim + i])
                        * kQuantized[(key * kvHeads + kvHead) * headDim + i]
                }
                logits[key] = dot * Double(smScale)
                peak = max(peak, logits[key])
            }
            var denominator = exp(sinkQuantized[head] - peak)
            for value in logits { denominator += exp(value - peak) }
            for key in 0..<keyCount {
                let weight = exp(logits[key] - peak) / denominator
                for i in 0..<headDim {
                    accumulator[i] += weight * vQuantized[(key * kvHeads + kvHead) * headDim + i]
                }
            }
            let actual = Array(gpu[(head * headDim)..<((head + 1) * headDim)])
            #expect(Self.deviation(actual, accumulator) < 1e-4, "head \(head)")
        }
    }

    /// Gemma's own attention shape, over a window long enough to give every simdgroup real
    /// work, the regime the split-K decode kernel changed.
    ///
    /// The kernel divides the key range across the threadgroup's simdgroups and merges their
    /// partial softmaxes. The existing coverage runs 64-wide heads over 40 keys, which splits
    /// five keys to a simdgroup; this runs 256-wide heads over 600, and is the case where a
    /// merge that drifts would actually show. It also pins the shape that first exposed the
    /// empty-simdgroup NaN: a window shorter than the split is checked separately below.
    /// Both of Gemma's attention geometries, the 512-wide one especially.
    ///
    /// Its full-attention layers are 512 wide against the sliding layers' 256, and every
    /// kernel test ran 64 or 256, so the per-lane accumulator, sized for 8 slices where a
    /// 512-wide head needs 16, was indexed out of bounds on one layer in six with nothing to
    /// catch it. The width is the parameter that matters here, not the window.
    @Test("Attention agrees at both of Gemma's head widths over a long window",
        arguments: [(16, 8, 256), (16, 2, 512)])
    func attentionLongWindow(shape: (Int, Int, Int)) throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let (qHeads, kvHeads, headDim) = shape
        let keyCount = 600
        let qMult = qHeads / kvHeads

        let query = Self.deterministic(qHeads * headDim, seed: 71)
        let k = Self.deterministic(keyCount * kvHeads * headDim, seed: 72)
        let v = Self.deterministic(keyCount * kvHeads * headDim, seed: 73)
        // Gemma has no learned sinks: it passes an unreachable one, which must stay
        // negligible against real logits however the merge rescales it.
        let sinks = [Float](repeating: -1e30, count: qHeads)
        let smScale: Float = 1.0

        let gpu = try kernels.attentionDecode(
            query: query, kCache: k.map(Float16.init), vCache: v.map(Float16.init),
            sinks: sinks, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            keyCount: keyCount, smScale: smScale)

        let kQuantized = k.map { Double(Float16($0)) }
        let vQuantized = v.map { Double(Float16($0)) }

        for head in 0..<qHeads {
            let kvHead = head / qMult
            var accumulator = [Double](repeating: 0, count: headDim)
            var logits = [Double](repeating: 0, count: keyCount)
            var peak = -Double.infinity
            for key in 0..<keyCount {
                var dot = 0.0
                for i in 0..<headDim {
                    dot += Double(query[head * headDim + i])
                        * kQuantized[(key * kvHeads + kvHead) * headDim + i]
                }
                logits[key] = dot * Double(smScale)
                peak = max(peak, logits[key])
            }
            var denominator = 0.0
            for value in logits { denominator += exp(value - peak) }
            for key in 0..<keyCount {
                let weight = exp(logits[key] - peak) / denominator
                for i in 0..<headDim {
                    accumulator[i] += weight * vQuantized[(key * kvHeads + kvHead) * headDim + i]
                }
            }
            let actual = Array(gpu[(head * headDim)..<((head + 1) * headDim)])
            #expect(Self.deviation(actual, accumulator) < 1e-4, "head \(head), dim \(headDim)")
        }
    }

    /// A window shorter than the number of simdgroups the work is split across.
    ///
    /// The first split-K attempt seeded the idle simdgroups' running maximum with -INFINITY to
    /// mean "empty". The merge then evaluates `exp(-inf - max)`, which is NaN, and NaN reaches
    /// every logit in the model. It passed every kernel test, all of which run more keys than
    /// simdgroups, and failed only end to end. This is the case that catches it.
    @Test("Attention is finite when the window is shorter than the split")
    func attentionShorterThanSplit() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let qHeads = 16, kvHeads = 2, headDim = 512

        for keyCount in [1, 2, 3, 7] {
            let query = Self.deterministic(qHeads * headDim, seed: 81)
            let k = Self.deterministic(keyCount * kvHeads * headDim, seed: 82)
            let v = Self.deterministic(keyCount * kvHeads * headDim, seed: 83)
            let gpu = try kernels.attentionDecode(
                query: query, kCache: k.map(Float16.init), vCache: v.map(Float16.init),
                sinks: [Float](repeating: -1e30, count: qHeads),
                qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                keyCount: keyCount, smScale: 1.0)
            #expect(gpu.allSatisfy { $0.isFinite }, "\(keyCount) keys produced a non-finite value")
        }
    }

    /// The sliding-window layers' ring must give exactly the same result as linear storage, as
    /// long as the window has not overflowed.
    @Test("The circular cache equals linear storage before overflow")
    func ringMatchesLinear() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let qHeads = 8, kvHeads = 2, headDim = 64, keyCount = 20
        let ringSize = 256

        let query = Self.deterministic(qHeads * headDim, seed: 51)
        let k = Self.deterministic(ringSize * kvHeads * headDim, seed: 52).map(Float16.init)
        let v = Self.deterministic(ringSize * kvHeads * headDim, seed: 53).map(Float16.init)
        let sinks = Self.deterministic(qHeads, seed: 54)
        let smScale = 1.0 / Float(headDim).squareRoot()

        let linear = try kernels.attentionDecode(
            query: query, kCache: k, vCache: v, sinks: sinks,
            qHeads: qHeads, kvHeads: kvHeads, headDim: headDim, keyCount: keyCount,
            ringSize: 0, startPosition: 0, smScale: smScale)
        let ring = try kernels.attentionDecode(
            query: query, kCache: k, vCache: v, sinks: sinks,
            qHeads: qHeads, kvHeads: kvHeads, headDim: headDim, keyCount: keyCount,
            ringSize: ringSize, startPosition: 0, smScale: smScale)

        #expect(linear == ring)
    }

    /// A very negative sink must stop weighing: attention becomes classical again and the
    /// weights sum to 1. With a single key, the output is then exactly V.
    @Test("A negligible sink makes attention classical")
    func sinkVanishes() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let qHeads = 4, kvHeads = 1, headDim = 64
        let query = Self.deterministic(qHeads * headDim, seed: 61)
        let k = Self.deterministic(kvHeads * headDim, seed: 62).map(Float16.init)
        let v = Self.deterministic(kvHeads * headDim, seed: 63).map(Float16.init)

        let negligible = try kernels.attentionDecode(
            query: query, kCache: k, vCache: v,
            sinks: [Float](repeating: -1e9, count: qHeads),
            qHeads: qHeads, kvHeads: kvHeads, headDim: headDim, keyCount: 1, smScale: 0.125)

        for head in 0..<qHeads {
            for i in 0..<headDim {
                #expect(abs(negligible[head * headDim + i] - Float(v[i])) < 1e-3)
            }
        }

        // With a zero sink the mass is shared: the output must move away from V.
        let active = try kernels.attentionDecode(
            query: query, kCache: k, vCache: v,
            sinks: [Float](repeating: 0, count: qHeads),
            qHeads: qHeads, kvHeads: kvHeads, headDim: headDim, keyCount: 1, smScale: 0.125)
        var differs = false
        for i in 0..<headDim where abs(active[i] - negligible[i]) > 1e-4 { differs = true }
        #expect(differs, "the sink has no effect: it is not being taken into account")
    }

    @Test("Router: the GPU selects and weights like the reference")
    func routerTopK() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        for expertCount in [32, 128] {
            let logits = Self.deterministic(expertCount, seed: UInt64(70 + expertCount))
            let (indices, weights) = try kernels.routerTopK(logits, topK: 4)
            let cpu = ReferenceOps.router(logits.map(Double.init), topK: 4)

            #expect(indices == cpu.indices, "\(expertCount) experts")
            #expect(Self.deviation(weights, cpu.weights) < 1e-6)
            #expect(abs(weights.reduce(0, +) - 1.0) < 1e-5)
        }
    }
}

// MARK: - Keys split across threadgroups

extension AttentionKernelTests {

    /// The double-precision answer, including the sink as one term of the denominator.
    ///
    /// Written out rather than shared with the tests above because the sink is the term the
    /// split gets wrong if it gets anything wrong, and those tests pass an unreachable one.
    static func referenceAttention(
        query: [Float], k: [Float], v: [Float], sink: Float,
        head: Int, qHeads: Int, kvHeads: Int, headDim: Int, keyCount: Int, smScale: Float
    ) -> [Double] {
        let kvHead = head / (qHeads / kvHeads)
        var logits = [Double](repeating: 0, count: keyCount)
        var peak = Double(sink)
        for key in 0..<keyCount {
            var dot = 0.0
            for i in 0..<headDim {
                dot += Double(query[head * headDim + i])
                    * Double(Float16(k[(key * kvHeads + kvHead) * headDim + i]))
            }
            logits[key] = dot * Double(smScale)
            peak = max(peak, logits[key])
        }
        var denominator = exp(Double(sink) - peak)
        for value in logits { denominator += exp(value - peak) }

        var accumulator = [Double](repeating: 0, count: headDim)
        for key in 0..<keyCount {
            let weight = exp(logits[key] - peak) / denominator
            for i in 0..<headDim {
                accumulator[i] += weight
                    * Double(Float16(v[(key * kvHeads + kvHead) * headDim + i]))
            }
        }
        return accumulator
    }

    /// The chunk count is chosen, not assumed, and the choice is what decides which kernel runs.
    ///
    /// Pinned here because the tests below are only worth their runtime if they actually reach
    /// the split kernel, and nothing in a passing comparison would say whether they did.
    @Test("Splitting is chosen only where it can pay")
    func chunkSelection() {
        // Too few keys to divide: each chunk needs enough of them to keep its simdgroups busy.
        #expect(ForwardEncoder.attentionChunks(keyCount: 1) == nil)
        #expect(ForwardEncoder.attentionChunks(keyCount: 400) == nil)

        // Above the threshold it is the measured optimum, and it stops climbing there. M-068
        // swept 2 through 32 on every shipped attention shape: the surface is flat and 8 is its
        // broad floor, so a longer history buys more keys a chunk rather than more chunks.
        #expect(ForwardEncoder.attentionChunks(keyCount: 512) == 4)
        #expect(ForwardEncoder.attentionChunks(keyCount: 1024) == 8)
        #expect(ForwardEncoder.attentionChunks(keyCount: 4096) == 8)
        #expect(ForwardEncoder.attentionChunks(keyCount: 21000) == 8)
        #expect(ForwardEncoder.attentionChunks(keyCount: 200_000) == 8)

        // And never past what the partial buffers are sized for.
        #expect(ForwardEncoder.preferredAttentionChunks <= ForwardEncoder.maxAttentionChunks)
    }

    /// No reachable chunk count leaves a threadgroup with no keys.
    ///
    /// This is what makes the sink seeding a belt rather than the only thing holding the kernel
    /// up, and it is a property of the selection rule alone: `attentionChunks` never returns
    /// more chunks than `keyCount / 256`, so `ceil(keyCount / chunks)` keys a chunk always
    /// reaches the last one. Written as a test rather than as a comment because it is exactly
    /// the sort of thing a later change to the chunk floor would quietly break, and a chunk with
    /// no keys is a NaN in every logit rather than a slow path.
    @Test("No reachable split leaves a chunk empty")
    func noChunkIsEmpty() {
        for qHeads in [1, 2, 4, 8, 16, 32, 64, 128, 255] {
            _ = qHeads
            for keyCount in stride(from: 1, through: 40000, by: 7) {
                guard let chunks = ForwardEncoder.attentionChunks(keyCount: keyCount)
                else { continue }
                let perChunk = (keyCount + chunks - 1) / chunks
                #expect(
                    (chunks - 1) * perChunk < keyCount,
                    "\(keyCount) keys over \(chunks) chunks strands the last one")
            }
        }
    }

    /// The split kernel and its merge reproduce the double-precision answer, sink included.
    ///
    /// The sink is the term to watch. It is one entry in the denominator, and the split runs
    /// the same online softmax in every chunk, so the obvious implementation counts it once a
    /// chunk. At sixteen chunks that inflates the denominator and scales every component of
    /// the output down, by an amount that depends on how the sink compares with the real
    /// logits: small enough to look like drift, large enough to change what the model says.
    /// So the sink here is deliberately competitive rather than the unreachable -1e30 that
    /// Gemma passes, which would hide the fault completely.
    @Test("Split attention matches the reference, at Qwen's and Gemma's shapes",
        arguments: [(16, 2, 128), (16, 2, 512), (8, 8, 256)])
    func splitMatchesReference(shape: (Int, Int, Int)) throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let (qHeads, kvHeads, headDim) = shape
        let keyCount = 3000
        let smScale: Float = 0.125

        #expect(
            ForwardEncoder.attentionChunks(keyCount: keyCount) != nil,
            "this shape does not reach the split kernel, so it tests nothing")

        let query = Self.deterministic(qHeads * headDim, seed: 91)
        let k = Self.deterministic(keyCount * kvHeads * headDim, seed: 92)
        let v = Self.deterministic(keyCount * kvHeads * headDim, seed: 93)
        // Comparable with the real logits, so miscounting it moves the answer.
        let sinks = (0..<qHeads).map { Float($0 % 5) * 0.25 }

        let gpu = try kernels.attentionDecodeEncoded(
            query: query, kCache: k.map(Float16.init), vCache: v.map(Float16.init),
            sinks: sinks, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            keyCount: keyCount, smScale: smScale)

        #expect(gpu.allSatisfy { $0.isFinite })
        for head in 0..<qHeads {
            let expected = Self.referenceAttention(
                query: query, k: k, v: v, sink: sinks[head], head: head,
                qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                keyCount: keyCount, smScale: smScale)
            let actual = Array(gpu[(head * headDim)..<((head + 1) * headDim)])
            #expect(Self.deviation(actual, expected) < 1e-4, "head \(head), dim \(headDim)")
        }
    }

    /// Reading a key row once for four query heads must not change a single number.
    ///
    /// The grouped kernel exists because Qwen puts sixteen query heads over two key/value heads,
    /// so seven eighths of what the old kernel moved was a row another threadgroup had already
    /// fetched. Measured at 21,504 keys it delivered 8.4 GB/s of useful bytes while moving about
    /// 67 on a machine that reads 100.
    ///
    /// Reordering work is exactly the kind of change that is right on average and wrong in the
    /// last digit, so this compares the two kernels against each other on the same input rather
    /// than each against a tolerance. The online softmax accumulates in the same order in both,
    /// so they agree closely; the bound here is the same one the reference tests use.
    @Test("Grouping query heads changes nothing but the traffic",
        arguments: [(16, 2, 128), (16, 2, 256), (8, 2, 64)])
    func groupedMatchesUngrouped(shape: (Int, Int, Int)) throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let (qHeads, kvHeads, headDim) = shape
        let keyCount = 3000
        let smScale: Float = 0.125

        // The shape must actually reach the kernel under test. Two thirds of the shipped shapes
        // do not, and a test that silently exercises the fallback would pass for ever.
        #expect(qHeads % ForwardEncoder.attentionHeadGroup == 0)
        #expect((qHeads / kvHeads) % ForwardEncoder.attentionHeadGroup == 0)
        #expect(headDim <= ForwardEncoder.groupedAttentionMaxHeadDim)
        #expect(ForwardEncoder.attentionChunks(keyCount: keyCount) != nil)

        let query = Self.deterministic(qHeads * headDim, seed: 111)
        let k = Self.deterministic(keyCount * kvHeads * headDim, seed: 112)
        let v = Self.deterministic(keyCount * kvHeads * headDim, seed: 113)
        let sinks = (0..<qHeads).map { Float($0 % 5) * 0.25 }

        func run(grouped: Bool) throws -> [Float] {
            ForwardEncoder.groupedAttentionEnabled = grouped
            defer { ForwardEncoder.groupedAttentionEnabled = true }
            return try kernels.attentionDecodeEncoded(
                query: query, kCache: k.map(Float16.init), vCache: v.map(Float16.init),
                sinks: sinks, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                keyCount: keyCount, smScale: smScale)
        }

        let ungrouped = try run(grouped: false)
        let grouped = try run(grouped: true)
        #expect(grouped.allSatisfy { $0.isFinite })
        #expect(Self.deviation(grouped, ungrouped.map(Double.init)) < 1e-4,
                "grouping moved the answer at \(qHeads)x\(kvHeads)x\(headDim)")

        // And both still agree with the reference, so neither drifted together.
        for head in [0, qHeads / 2, qHeads - 1] {
            let expected = Self.referenceAttention(
                query: query, k: k, v: v, sink: sinks[head], head: head,
                qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                keyCount: keyCount, smScale: smScale)
            let actual = Array(grouped[(head * headDim)..<((head + 1) * headDim)])
            #expect(Self.deviation(actual, expected) < 1e-4, "head \(head)")
        }
    }

    @Test("A shape the group does not divide falls back rather than reading the wrong row")
    func groupingIsRefusedWhereItWouldBeWrong() {
        // A group straddling two key/value heads would read one row for four queries that do not
        // share it, which is not slower, it is wrong. Gemma's sliding layers put sixteen query
        // heads over eight key/value heads, a ratio of two, and its global layers are 512 wide.
        let group = ForwardEncoder.attentionHeadGroup
        #expect((16 / 8) % group != 0, "Gemma's sliding ratio must not qualify")
        #expect(512 > ForwardEncoder.groupedAttentionMaxHeadDim, "nor its global width")
        #expect((16 / 2) % group == 0, "Qwen's ratio must qualify")
    }

    /// Every key count around a chunk boundary, where the last chunk is the ragged one.
    ///
    /// Chunks are `ceil(keyCount / chunks)` keys wide, so the last one gets a short slice
    /// whenever the count does not divide, and the merge has to weight it by its own denominator
    /// rather than by an equal share.
    ///
    /// It does **not** get an empty slice: `noChunkIsEmpty` below shows the selection rule makes
    /// that unreachable. The kernel still seeds every chunk's running maximum with the sink
    /// rather than with -infinity, which is defence rather than a tested path, and the tested
    /// version of the same mistake is `chunkSelection` plus the invariant test.
    @Test("Split attention is exact at every key count around a boundary")
    func splitHandlesRaggedChunks() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let qHeads = 8, kvHeads = 2, headDim = 64
        let smScale: Float = 0.25
        let sinks = (0..<qHeads).map { Float($0) * 0.1 - 0.2 }

        for keyCount in [511, 512, 513, 767, 768, 769, 1023, 1024, 1025, 1279] {
            let query = Self.deterministic(qHeads * headDim, seed: 101)
            let k = Self.deterministic(keyCount * kvHeads * headDim, seed: 102)
            let v = Self.deterministic(keyCount * kvHeads * headDim, seed: 103)

            let gpu = try kernels.attentionDecodeEncoded(
                query: query, kCache: k.map(Float16.init), vCache: v.map(Float16.init),
                sinks: sinks, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                keyCount: keyCount, smScale: smScale)

            #expect(gpu.allSatisfy { $0.isFinite }, "\(keyCount) keys produced a non-finite value")
            for head in 0..<qHeads {
                let expected = Self.referenceAttention(
                    query: query, k: k, v: v, sink: sinks[head], head: head,
                    qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                    keyCount: keyCount, smScale: smScale)
                let actual = Array(gpu[(head * headDim)..<((head + 1) * headDim)])
                #expect(
                    Self.deviation(actual, expected) < 1e-4,
                    "\(keyCount) keys, head \(head)")
            }
        }
    }

    /// The ring buffer wraps the same way on both paths.
    ///
    /// A chunk's keys are contiguous in *position*, not in the cache, so a chunk boundary and a
    /// ring wrap are independent and can fall anywhere relative to each other. Both kernels do
    /// the same modulo, and this is the cheapest way to say they agree that they do.
    @Test("Split and unsplit agree through a ring wrap")
    func splitAgreesWithUnsplitOnARing() throws {
        let kernels = AttentionKernels(context: try MetalContext())
        let qHeads = 8, kvHeads = 2, headDim = 64
        let ringSize = 1024, keyCount = 1024, startPosition = 700
        let smScale: Float = 0.25

        let query = Self.deterministic(qHeads * headDim, seed: 111)
        let k = Self.deterministic(ringSize * kvHeads * headDim, seed: 112)
        let v = Self.deterministic(ringSize * kvHeads * headDim, seed: 113)
        let sinks = (0..<qHeads).map { Float($0) * 0.05 }

        #expect(ForwardEncoder.attentionChunks(keyCount: keyCount) != nil)

        let split = try kernels.attentionDecodeEncoded(
            query: query, kCache: k.map(Float16.init), vCache: v.map(Float16.init),
            sinks: sinks, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            keyCount: keyCount, ringSize: ringSize, startPosition: startPosition,
            smScale: smScale)
        let single = try kernels.attentionDecode(
            query: query, kCache: k.map(Float16.init), vCache: v.map(Float16.init),
            sinks: sinks, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            keyCount: keyCount, ringSize: ringSize, startPosition: startPosition,
            smScale: smScale)

        let worst = zip(split, single).map { abs($0 - $1) }.max() ?? .infinity
        #expect(split.allSatisfy { $0.isFinite })
        #expect(worst < 1e-5, "the two paths differ by \(worst) through a wrap")
    }
}
