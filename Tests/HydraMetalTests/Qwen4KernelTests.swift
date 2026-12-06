import Foundation
import HydraCore
import HydraFormat
import HydraReference
import Metal
import Testing

@testable import HydraMetal

/// Qwen 4's kernels against `Qwen4ReferenceOps` (D-030).
@Suite("Qwen 4 kernels")
struct Qwen4KernelTests {

    private func values(_ count: Int, seed: UInt64, scale: Float = 1) -> [Float] {
        var state = seed | 1
        return (0..<count).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(Int(state >> 33) % 2000 - 1000) / 1000 * scale
        }
    }

    private struct GPU {
        let context: MetalContext
        let encoder: ForwardEncoder
        init() throws {
            context = try MetalContext()
            encoder = ForwardEncoder(context: context)
        }
        func floats(_ v: [Float]) -> MTLBuffer {
            v.withUnsafeBytes {
                context.device.makeBuffer(
                    bytes: $0.baseAddress!, length: max($0.count, 4),
                    options: .storageModeShared)!
            }
        }
        func uints(_ v: [UInt32]) -> MTLBuffer {
            v.withUnsafeBytes {
                context.device.makeBuffer(
                    bytes: $0.baseAddress!, length: max($0.count, 4),
                    options: .storageModeShared)!
            }
        }
        func bf16(_ v: [Float]) -> MTLBuffer {
            let bits = v.map { BF16.fromFloat($0) }
            return bits.withUnsafeBytes {
                context.device.makeBuffer(
                    bytes: $0.baseAddress!, length: max($0.count, 4),
                    options: .storageModeShared)!
            }
        }
        func halves(_ v: [Float]) -> MTLBuffer {
            let h = v.map { Float16($0) }
            return h.withUnsafeBytes {
                context.device.makeBuffer(
                    bytes: $0.baseAddress!, length: max($0.count, 4),
                    options: .storageModeShared)!
            }
        }
        func zeros(_ count: Int) -> MTLBuffer {
            context.device.makeBuffer(length: max(count, 1) * 4, options: .storageModeShared)!
        }
        func read(_ b: MTLBuffer, _ count: Int) -> [Float] {
            Array(UnsafeBufferPointer(
                start: b.contents().bindMemory(to: Float.self, capacity: count), count: count))
        }
        func readU(_ b: MTLBuffer, _ count: Int) -> [UInt32] {
            Array(UnsafeBufferPointer(
                start: b.contents().bindMemory(to: UInt32.self, capacity: count), count: count))
        }
        func run(_ body: (MTLCommandBuffer) throws -> Void) throws {
            let command = context.commandQueue.makeCommandBuffer()!
            try body(command)
            context.commit(command)
            try context.wait(command)
        }
    }

    /// BF16-rounded, as the GPU sees a weight.
    private func rounded(_ v: [Float]) -> [Double] {
        v.map { Double(BF16.toFloat(BF16.fromFloat($0))) }
    }

    private func worst(_ a: [Float], _ b: [Double]) -> Double {
        zip(a, b).map { abs(Double($0) - $1) / max(1, abs($1)) }.max() ?? 0
    }

    @Test("The hyper-connection mixes and injects as the reference does")
    func hyperConnection() throws {
        let gpu = try GPU()
        let tokens = 3, streams = 4, size = 64, rank = 32
        let downRows = rank + streams
        let hidden = values(tokens * streams * size, seed: 0x11, scale: 3)
        let norm = values(streams * size, seed: 0x12).map { 1 + $0 / 4 }
        let down = values(downRows * streams * size, seed: 0x13, scale: 0.2)
        let up = values(streams * size * rank, seed: 0x14, scale: 0.5)

        // The projections run on the CPU here, from the GPU's own normed output, so the test
        // isolates the three kernels rather than re-testing the affine projection.
        let hBuf = gpu.floats(hidden), normBuf = gpu.bf16(norm)
        let normed = gpu.zeros(tokens * streams * size)
        try gpu.run {
            try gpu.encoder.qwen4GroupRMSNorm(
                input: (hBuf, 0), weight: (normBuf, 0), output: (normed, 0),
                tokens: tokens, groups: streams, size: size, eps: 1e-6, in: $0)
        }
        let normedValues = gpu.read(normed, tokens * streams * size)
        var downOut: [Float] = [], upOut: [Float] = []
        for t in 0..<tokens {
            let n = Array(normedValues[(t * streams * size)..<((t + 1) * streams * size)])
            let d = (0..<downRows).map { r in
                (0..<(streams * size)).reduce(Float(0)) { $0 + down[r * streams * size + $1] * n[$1] }
            }
            downOut += d
            let w = (0..<rank).map { i -> Float in let v = d[i] / Float(streams); return v / (1 + exp(-v)) }
            upOut += (0..<(streams * size)).map { r in
                (0..<rank).reduce(Float(0)) { $0 + up[r * rank + $1] * w[$1] }
            }
        }
        let downBuf = gpu.floats(downOut), upBuf = gpu.floats(upOut)
        let squashed = gpu.zeros(tokens * rank)
        let mixed = gpu.zeros(tokens * size), inject = gpu.zeros(tokens * streams)
        try gpu.run {
            try gpu.encoder.qwen4HyperSquash(
                down: downBuf, output: squashed, tokens: tokens, downRows: downRows, rank: rank,
                streams: streams, in: $0)
            try gpu.encoder.qwen4HyperMix(
                up: upBuf, normed: normed, down: downBuf, mixed: (mixed, 0), inject: inject,
                tokens: tokens, size: size, streams: streams, rank: rank, downRows: downRows,
                in: $0)
            try gpu.encoder.qwen4HyperInject(
                hidden: hBuf, x: (mixed, 0), inject: inject, tokens: tokens, size: size,
                streams: streams, in: $0)
        }

        let downM = (0..<downRows).map { r in
            (0..<(streams * size)).map { Double(down[r * streams * size + $0]) }
        }
        let upM = (0..<(streams * size)).map { r in (0..<rank).map { Double(up[r * rank + $0]) } }
        let after = gpu.read(hBuf, tokens * streams * size)
        for t in 0..<tokens {
            let h = hidden[(t * streams * size)..<((t + 1) * streams * size)].map(Double.init)
            let ref = Qwen4ReferenceOps.hyperMix(
                hidden: h, norm: rounded(norm), down: downM, up: upM, streams: streams,
                rank: rank, eps: 1e-6, injects: true)
            let gotMixed = Array(gpu.read(mixed, tokens * size)[(t * size)..<((t + 1) * size)])
            #expect(worst(gotMixed, ref.mixed) < 1e-4, "mixed, token \(t)")
            let gotInject = Array(gpu.read(inject, tokens * streams)[(t * streams)..<((t + 1) * streams)])
            #expect(worst(gotInject, ref.inject) < 1e-4, "inject, token \(t)")
            let refAfter = Qwen4ReferenceOps.inject(h, x: ref.mixed, weights: ref.inject)
            let gotAfter = Array(after[(t * streams * size)..<((t + 1) * streams * size)])
            #expect(worst(gotAfter, refAfter) < 1e-4, "injected, token \(t)")
        }
    }

    @Test("The engram gate and its dilated convolution match the reference across chunks")
    func engram() throws {
        let gpu = try GPU()
        let tokens = 7, streams = 4, size = 32
        let channels = streams * size, kernel = 4, dilation = 3
        let keys = values(tokens * channels, seed: 0x21)
        let queries = values(tokens * channels, seed: 0x22)
        let valuesV = values(tokens * size, seed: 0x23)
        let weight = values(channels * kernel, seed: 0x24)
        let hidden = values(tokens * channels, seed: 0x25)

        let gated = gpu.zeros(tokens * channels)
        try gpu.run {
            try gpu.encoder.qwen4EngramGate(
                key: gpu.floats(keys), query: gpu.floats(queries), value: gpu.floats(valuesV),
                gated: gated, tokens: tokens, streams: streams, size: size, in: $0)
        }
        let gatedValues = gpu.read(gated, tokens * channels)
        var refGated: [[Double]] = []
        for t in 0..<tokens {
            let r = Qwen4ReferenceOps.engramGated(
                key: keys[(t * channels)..<((t + 1) * channels)].map(Double.init),
                query: queries[(t * channels)..<((t + 1) * channels)].map(Double.init),
                value: valuesV[(t * size)..<((t + 1) * size)].map(Double.init),
                streams: streams)
            refGated.append(r)
            #expect(worst(Array(gatedValues[(t * channels)..<((t + 1) * channels)]), r) < 1e-5)
        }

        // The convolution, fed the gated values as its normed input to keep the test small,
        // in two chunks (4 then 3) so the carried history is exercised.
        let h = gpu.floats(hidden), w = gpu.bf16(weight)
        let state = gpu.zeros((kernel - 1) * dilation * channels)
        for (start, count) in [(0, 4), (4, 3)] {
            let g = gpu.floats(Array(gatedValues[(start * channels)..<((start + count) * channels)]))
            let hChunk = gpu.floats(Array(gpu.read(h, tokens * channels)[(start * channels)..<((start + count) * channels)]))
            try gpu.run {
                try gpu.encoder.qwen4EngramConv(
                    hidden: hChunk, gated: g, normed: g, weight: (w, 0), state: state,
                    tokens: count, channels: channels, kernel: kernel, dilation: dilation, in: $0)
            }
            let out = gpu.read(hChunk, count * channels)
            let p = h.contents().bindMemory(to: Float.self, capacity: tokens * channels)
            for i in 0..<(count * channels) { p[start * channels + i] = out[i] }
        }
        let wM = (0..<channels).map { c in (0..<kernel).map { Double(BF16.toFloat(BF16.fromFloat(weight[c * kernel + $0]))) } }
        let gatedD = (0..<tokens).map { t in gatedValues[(t * channels)..<((t + 1) * channels)].map(Double.init) }
        let conv = Qwen4ReferenceOps.dilatedConv(gatedD, weight: wM, dilation: dilation)
        let final = gpu.read(h, tokens * channels)
        for t in 0..<tokens {
            let ref = (0..<channels).map { Double(hidden[t * channels + $0]) + gatedD[t][$0] + conv[t][$0] }
            #expect(worst(Array(final[(t * channels)..<((t + 1) * channels)]), ref) < 1e-4, "token \(t)")
        }
    }

    @Test("The indexer selects the reference's positions and attends over them", arguments: [1, 5])
    func indexer(tokens: Int) throws {
        let gpu = try GPU()
        let heads = 2, dim = 32, ratio = 4, topK = 3, rotary = 8
        let width = (heads + 1) * dim
        let firstPosition = 37 - tokens + 1   // the last query sits at position 37
        let blockCount = (firstPosition + tokens) / ratio
        let blockKeys = values(blockCount * dim, seed: 0x31)
        let query = values(tokens * heads * dim, seed: 0x32)
        let maxPositions = (topK + 1) * ratio
        let stride = blockCount

        let scores = gpu.zeros(tokens * stride)
        let positions = gpu.zeros(tokens * max(maxPositions, firstPosition + tokens))
        let counts = gpu.zeros(tokens)
        let listWidth = max(maxPositions, firstPosition + tokens)
        try gpu.run {
            try gpu.encoder.qwen4IndexerScores(
                query: gpu.floats(query), blocks: gpu.floats(blockKeys), scores: scores,
                tokens: tokens, heads: heads, dim: dim, blockCount: blockCount, stride: stride,
                firstPosition: firstPosition, ratio: ratio, in: $0)
            try gpu.encoder.qwen4IndexerSelect(
                scores: scores, positions: positions, counts: counts, tokens: tokens,
                stride: stride, topK: topK, ratio: ratio, maxPositions: listWidth,
                firstPosition: firstPosition, in: $0)
        }
        let got = gpu.readU(positions, tokens * listWidth)
        let gotCounts = gpu.readU(counts, tokens)
        let bk = (0..<blockCount).map { b in (0..<dim).map { Double(blockKeys[b * dim + $0]) } }
        var lists: [[Int]] = []
        for t in 0..<tokens {
            let q = (0..<heads).map { h in (0..<dim).map { Double(query[(t * heads + h) * dim + $0]) } }
            let ref = Qwen4ReferenceOps.indexerPositions(
                query: q, blockKeys: bk, position: firstPosition + t, ratio: ratio, topK: topK)
            let list = (0..<Int(gotCounts[t])).map { Int(got[t * listWidth + $0]) }
            #expect(list.sorted() == ref, "token \(t) at \(firstPosition + t)")
            lists.append(list)
        }

        // Attention over the list equals attention over those keys alone.
        let qHeads = 4, kvHeads = 2, headDim = 16
        let capacity = firstPosition + tokens
        let kCache = values(capacity * kvHeads * headDim, seed: 0x41)
        let vCache = values(capacity * kvHeads * headDim, seed: 0x42)
        let q = values(tokens * qHeads * headDim, seed: 0x43)
        let out = gpu.zeros(tokens * qHeads * headDim)
        let scale: Float = 0.25
        try gpu.run {
            try gpu.encoder.qwen4AttentionIndexed(
                query: gpu.floats(q), keyCache: gpu.halves(kCache), valueCache: gpu.halves(vCache),
                positions: positions, counts: counts, output: out, tokens: tokens,
                qHeads: qHeads, kvHeads: kvHeads, headDim: headDim, maxPositions: listWidth,
                smScale: scale, in: $0)
        }
        let result = gpu.read(out, tokens * qHeads * headDim)
        func h(_ x: Float) -> Double { Double(Float(Float16(x))) }
        for t in 0..<tokens {
            for head in 0..<qHeads {
                let kv = head / (qHeads / kvHeads)
                let logits = lists[t].map { p in
                    (0..<headDim).reduce(0.0) {
                        $0 + Double(q[(t * qHeads + head) * headDim + $1])
                            * h(kCache[(p * kvHeads + kv) * headDim + $1])
                    } * Double(scale)
                }
                let m = logits.max()!
                let e = logits.map { exp($0 - m) }
                let z = e.reduce(0, +)
                let ref = (0..<headDim).map { i in
                    zip(lists[t], e).reduce(0.0) { $0 + $1.1 * h(vCache[($1.0 * kvHeads + kv) * headDim + i]) } / z
                }
                let gotHead = Array(result[((t * qHeads + head) * headDim)..<((t * qHeads + head + 1) * headDim)])
                #expect(worst(gotHead, ref) < 1e-4)
            }
        }
        _ = width; _ = rotary
    }

    @Test("Block keys pool, norm and rotate to the block's first position")
    func blockKeys() throws {
        let gpu = try GPU()
        let heads = 2, dim = 32, ratio = 4, rotary = 8
        let width = (heads + 1) * dim
        // Positions 6...9 in this chunk; 4 and 5 already in the ring. Block 1 (4...7) and
        // block 2 (8...11) is incomplete, so only block 1 completes here.
        let firstPosition = 6, tokens = 4
        let qk = values(tokens * width, seed: 0x51)
        var ringValues = [Float](repeating: 0, count: ratio * dim)
        let early = values(2 * dim, seed: 0x52)
        for (k, p) in [4, 5].enumerated() {
            for i in 0..<dim { ringValues[(p % ratio) * dim + i] = early[k * dim + i] }
        }
        let norm = values(dim, seed: 0x53).map { 1 + $0 / 4 }
        let ring = gpu.floats(ringValues), blocks = gpu.zeros(4 * dim), qkBuf = gpu.floats(qk)
        let theta: Float = 10_000
        try gpu.run {
            try gpu.encoder.qwen4IndexerBlockKeys(
                qk: qkBuf, ring: ring, norm: (gpu.bf16(norm), 0), blocks: blocks,
                heads: heads, dim: dim, ratio: ratio, rotaryDim: rotary,
                firstPosition: firstPosition, firstBlock: 1, count: 1, theta: theta, eps: 1e-6,
                in: $0)
        }
        var raw: [[Double]] = early.chunked(dim).map { $0.map(Double.init) }
        for t in 0..<2 { raw.append((0..<dim).map { Double(qk[t * width + heads * dim + $0]) }) }
        let pooled = (0..<dim).map { i in raw.reduce(0) { $0 + $1[i] } / 4 }
        let normed = Qwen4ReferenceOps.groupRMSNorm(pooled, weight: rounded(norm), size: dim, eps: 1e-6)
        let freqs = QwenReferenceOps.partialInverseFrequencies(rotaryDim: rotary, theta: Double(theta))
        let ref = QwenReferenceOps.applyPartialRoPE(normed, position: 4, frequencies: freqs)
        #expect(worst(Array(gpu.read(blocks, 4 * dim)[dim..<(2 * dim)]), ref) < 1e-4)
    }

    @Test("The engram hash reproduces the reference's table sizes and multipliers")
    func engramHash() {
        let extras = Qwen4Extras()
        #expect(extras.tableSizes(engramIndex: 0).prefix(3) == [10_000_019, 10_000_079, 10_000_103])
        #expect(extras.tableSizes(engramIndex: 0).last == 10_000_339)
        #expect(extras.multipliers(engramIndex: 0, vocabSize: 248_320)
            == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071])
    }
}

extension Array {
    fileprivate func chunked(_ size: Int) -> [[Element]] {
        stride(from: 0, to: count, by: size).map { Array(self[$0..<Swift.min($0 + size, count)]) }
    }
}
