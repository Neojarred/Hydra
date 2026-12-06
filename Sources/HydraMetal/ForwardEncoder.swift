import Foundation
import HydraCore
import Metal

/// Encodes the passes of a decoding step into a **shared** command buffer.
///
/// This is the essential difference from the test wrappers: those create a buffer, commit
/// it and wait, which costs **45 µs measured** per call. One 20B token needs close to two
/// hundred passes; issuing them separately would cost more time in synchronization than in
/// compute. Here everything accumulates into one buffer the caller commits once.
///
/// Splitting into two buffers per layer is not an aesthetic choice: the CPU must read the
/// expert identifiers the router produces before it knows which blobs to read from SSD.
/// That dependency imposes the boundary, and it is what gives the pipeline its
/// `cb1` → I/O → `cb2` shape.
public struct ForwardEncoder: Sendable {

    public let context: MetalContext

    public init(context: MetalContext) {
        self.context = context
    }

    // MARK: - Encoding helpers

    /// Commits a command buffer, closing the shared compute encoder first.
    ///
    /// Dispatches now share one encoder per command buffer, so it is still open when the work
    /// is done being encoded. Committing without closing it is a Metal assertion failure.
    public func commit(_ commandBuffer: MTLCommandBuffer) {
        context.commit(commandBuffer)
    }

    /// Every dispatch in the forward pass passes through here, so this is where they are
    /// counted. Off by default and read by the CLI: a count is the only way to rank
    /// "reduce the dispatches" against anything else, and M-053 measured the GPU idle for a
    /// quarter to a half of every token without ever establishing how many launches that is.
    public static let dispatchCounter = DispatchCounter()

    public final class DispatchCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var counts: [String: Int] = [:]
        public var enabled = false

        private var groups: [String: Int] = [:]

        func record(_ function: String, threadgroups: Int = 0) {
            guard enabled else { return }
            lock.lock()
            counts[function, default: 0] += 1
            groups[function, default: 0] += threadgroups
            lock.unlock()
        }

        /// Mean threadgroups a dispatch, which is the number M-061 says to look at: a launch of
        /// one threadgroup cannot be filled by anything, whatever the count beside it.
        public func widths() -> [String: Double] {
            lock.lock(); defer { lock.unlock() }
            return groups.reduce(into: [:]) { out, pair in
                out[pair.key] = Double(pair.value) / Double(max(counts[pair.key] ?? 1, 1))
            }
        }
        public func reset() { lock.lock(); counts = [:]; groups = [:]; lock.unlock() }
        public func snapshot() -> [String: Int] {
            lock.lock(); defer { lock.unlock() }; return counts
        }
        public var total: Int { snapshot().values.reduce(0, +) }
    }

    func encode(
        _ function: String, in commandBuffer: MTLCommandBuffer,
        threadgroups: Int, threadsPerThreadgroup: Int,
        _ configure: (MTLComputeCommandEncoder) -> Void
    ) throws {
        Self.dispatchCounter.record(function, threadgroups: threadgroups)
        let pipeline = try context.pipeline(function)
        let encoder = try context.encoder(for: commandBuffer, name: function)
        encoder.setComputePipelineState(pipeline)
        configure(encoder)
        encoder.dispatchThreadgroups(
            MTLSize(width: threadgroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(threadsPerThreadgroup, pipeline.maxTotalThreadsPerThreadgroup),
                height: 1, depth: 1))
    }

    /// The threadgroup width Metal will use for a linear dispatch, for the width statistic.
    private func pipelineWidth(_ function: String) -> Int {
        (try? context.pipeline(function))?.maxTotalThreadsPerThreadgroup ?? 1024
    }

    func encodeLinear(
        _ function: String, in commandBuffer: MTLCommandBuffer, elements: Int,
        _ configure: (MTLComputeCommandEncoder) -> Void
    ) throws {
        // `dispatchThreads` lets Metal pick the grouping, so the width recorded is the thread
        // count over a full threadgroup: the same quantity the explicit path reports.
        Self.dispatchCounter.record(
            function,
            threadgroups: max(1, elements / max(1, pipelineWidth(function))))
        let pipeline = try context.pipeline(function)
        let encoder = try context.encoder(for: commandBuffer, name: function)
        encoder.setComputePipelineState(pipeline)
        configure(encoder)
        encoder.dispatchThreads(
            MTLSize(width: elements, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(elements, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    /// Threadgroup width for a GEMV: enough lanes to cover a row's work groups, rounded up
    /// to a SIMD group.
    /// Rows a threadgroup covers when one simdgroup owns a row. Eight gives 256 threads,
    /// which is the widest a threadgroup runs without spilling occupancy on this family.
    static let rowsPerThreadgroup = 8

    /// Threads a decode-attention threadgroup runs, so eight simdgroups split the key range.
    /// Public because the test harness must dispatch the same shape production does.
    public static let attentionThreads = 256

    /// The widest attention head `attention_decode` can serve, matching
    /// `kMaxAttentionHeadDim` in the shader. Gemma's full-attention layers are 512.
    public static let maxAttentionHeadDim = 512

    /// Experts the router kernels can select for one token, matching `kMaxRouterTopK` in the
    /// shader.
    ///
    /// Qwen3.6-35B-A3B routes to exactly eight, so this is met with no margin. The kernel
    /// clamps to it so it cannot read past its own arrays, which means exceeding it would
    /// route on the first eight and produce plausible wrong output. The dispatch sites refuse
    /// instead. The guard used to exist only in the test harness, which is how a bound met
    /// exactly by production goes unnoticed.
    public static let maxRouterTopK = 8

    private func gemvWidth(units: Int) -> Int {
        min(256, max(32, (units + 31) / 32 * 32))
    }

    // MARK: - Passes

    public func rmsNorm(
        input: MTLBuffer, inputOffset: Int = 0,
        scale: MTLBuffer, scaleOffset: Int,
        output: MTLBuffer, outputOffset: Int = 0,
        size: Int, eps: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var epsilon = eps
        try encode("rms_norm", in: commandBuffer, threadgroups: 1, threadsPerThreadgroup: 256) {
            $0.setBuffer(input, offset: inputOffset, index: 0)
            $0.setBuffer(scale, offset: scaleOffset, index: 1)
            $0.setBuffer(output, offset: outputOffset, index: 2)
            $0.setBytes(&count, length: 4, index: 3)
            $0.setBytes(&epsilon, length: 4, index: 4)
        }
    }

    /// Dense BF16 projection: `y = W·x + bias`.
    public func denseProjection(
        weights: MTLBuffer, weightsOffset: Int,
        bias: MTLBuffer?, biasOffset: Int,
        input: MTLBuffer, inputOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        rows: Int, cols: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        // `bf16_gemv` reads eight BF16 values a group and computes `cols / 8` groups, so a
        // width that is not a multiple of eight **silently drops the remainder**: the columns
        // past the last whole group contribute nothing and the result is finite, plausible and
        // wrong. Every shipped model is a multiple of eight wide, which is why this went
        // unnoticed; a test configuration twelve wide is what found it, after the divergence
        // had been mistaken for rounding.
        precondition(
            cols % 8 == 0,
            "bf16_gemv needs a width that is a multiple of 8, got \(cols)")
        var dims = SIMD2<UInt32>(UInt32(rows), UInt32(cols))
        var hasBias = UInt32(bias == nil ? 0 : 1)
        try encode(
            "bf16_gemv", in: commandBuffer,
            threadgroups: rows, threadsPerThreadgroup: gemvWidth(units: cols / 8)
        ) {
            $0.setBuffer(weights, offset: weightsOffset, index: 0)
            $0.setBuffer(bias ?? weights, offset: bias == nil ? 0 : biasOffset, index: 1)
            $0.setBuffer(input, offset: inputOffset, index: 2)
            $0.setBuffer(output, offset: outputOffset, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
            $0.setBytes(&hasBias, length: 4, index: 5)
        }
    }

    // MARK: - Gemma 4

    /// RMSNorm with no learned scale, `v_norm` and the router's, which have no tensor.
    public func rmsNormUnscaled(
        input: MTLBuffer, inputOffset: Int = 0,
        output: MTLBuffer, outputOffset: Int = 0,
        size: Int, eps: Float, in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var epsilon = eps
        try encode(
            "rms_norm_unscaled", in: commandBuffer, threadgroups: 1, threadsPerThreadgroup: 256
        ) {
            $0.setBuffer(input, offset: inputOffset, index: 0)
            $0.setBuffer(output, offset: outputOffset, index: 1)
            $0.setBytes(&count, length: 4, index: 2)
            $0.setBytes(&epsilon, length: 4, index: 3)
        }
    }

    /// `gelu_pytorch_tanh(gate) · up`, over two separate vectors.
    public func geluMultiply(
        gate: MTLBuffer, gateOffset: Int = 0,
        up: MTLBuffer, upOffset: Int = 0,
        output: MTLBuffer, outputOffset: Int = 0,
        size: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        try encodeLinear("gelu_mul", in: commandBuffer, elements: size) {
            $0.setBuffer(gate, offset: gateOffset, index: 0)
            $0.setBuffer(up, offset: upOffset, index: 1)
            $0.setBuffer(output, offset: outputOffset, index: 2)
            $0.setBytes(&count, length: 4, index: 3)
        }
    }

    /// `x · w · factor`, with `w` in BF16. The router's scale.
    public func scaleByBF16(
        target: MTLBuffer, targetOffset: Int = 0,
        scale: MTLBuffer, scaleOffset: Int, factor: Float, size: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var multiplier = factor
        try encodeLinear("scale_by_bf16", in: commandBuffer, elements: size) {
            $0.setBuffer(target, offset: targetOffset, index: 0)
            $0.setBuffer(scale, offset: scaleOffset, index: 1)
            $0.setBytes(&count, length: 4, index: 2)
            $0.setBytes(&multiplier, length: 4, index: 3)
        }
    }

    /// `x · s`, with a single BF16 value broadcast over the vector.
    public func scaleByScalar(
        target: MTLBuffer, targetOffset: Int = 0,
        scale: MTLBuffer, scaleOffset: Int, size: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        try encodeLinear("scale_by_bf16_scalar", in: commandBuffer, elements: size) {
            $0.setBuffer(target, offset: targetOffset, index: 0)
            $0.setBuffer(scale, offset: scaleOffset, index: 1)
            $0.setBytes(&count, length: 4, index: 2)
        }
    }

    /// Gemma's router selection: softmax over all experts, top-k, renormalize, per-expert
    /// scale. Not interchangeable with `routerTopK`.
    public func gemmaRouterTopK(
        logits: MTLBuffer, logitsOffset: Int = 0,
        perExpertScale: MTLBuffer, perExpertScaleOffset: Int,
        indices: MTLBuffer, indicesOffset: Int = 0,
        weights: MTLBuffer, weightsOffset: Int = 0,
        expertCount: Int, topK: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            topK <= Self.maxRouterTopK,
            "the router kernel selects at most \(Self.maxRouterTopK) experts, asked \(topK)")
        var dims = SIMD2<UInt32>(UInt32(expertCount), UInt32(topK))
        try encode(
            "gemma_router_topk", in: commandBuffer, threadgroups: 1, threadsPerThreadgroup: 32
        ) {
            $0.setBuffer(logits, offset: logitsOffset, index: 0)
            $0.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 1)
            $0.setBuffer(indices, offset: indicesOffset, index: 2)
            $0.setBuffer(weights, offset: weightsOffset, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
        }
    }

    /// Where a projection's weights come from, and how they are decoded.
    ///
    /// The seam that lets one Gemma topology serve two checkpoints. Every projection in the
    /// layer runner, attention, the dense MLP, the router, the experts, the head, is
    /// `y = W · x`; what differs between the BF16 build and the MLX 4-bit one is only how `W`
    /// is written down. Resolving that to a value here keeps the forward pass a single
    /// implementation, which is the one thing D-023 will not trade away: a second copy would
    /// run, return finite numbers, and disagree by a little.
    public enum ProjectionSource {
        case bf16(buffer: MTLBuffer, offset: Int)
        case mlxAffine(
            words: MTLBuffer, wordsOffset: Int,
            scales: MTLBuffer, scalesOffset: Int,
            biases: MTLBuffer, biasesOffset: Int,
            bits: Int, groupSize: Int)
    }

    /// `y = W · x`, whichever way `W` is stored.
    public func encodeProjection(
        _ source: ProjectionSource,
        input: MTLBuffer, inputOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        rows: Int, cols: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        switch source {
        case let .bf16(buffer, offset):
            try denseProjection(
                weights: buffer, weightsOffset: offset, bias: nil, biasOffset: 0,
                input: input, inputOffset: inputOffset,
                output: output, outputOffset: outputOffset,
                rows: rows, cols: cols, in: commandBuffer)
        case let .mlxAffine(words, wordsOffset, scales, scalesOffset, biases, biasesOffset,
                            bits, groupSize):
            try mlxAffineProjection(
                words: words, wordsOffset: wordsOffset,
                scales: scales, scalesOffset: scalesOffset,
                biases: biases, biasesOffset: biasesOffset,
                input: input, inputOffset: inputOffset,
                output: output, outputOffset: outputOffset,
                rows: rows, cols: cols, bits: bits, groupSize: groupSize,
                in: commandBuffer)
        }
    }

    /// `y = W · x` for an MLX affine-quantized matrix: packed values, per-group scale and bias.
    public func mlxAffineProjection(
        words: MTLBuffer, wordsOffset: Int,
        scales: MTLBuffer, scalesOffset: Int,
        biases: MTLBuffer, biasesOffset: Int,
        input: MTLBuffer, inputOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        rows: Int, cols: Int, bits: Int, groupSize: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(
            UInt32(rows), UInt32(cols), UInt32(bits), UInt32(groupSize))
        // One simdgroup a row, eight rows a threadgroup: the reduction becomes a single
        // `simd_sum` with no barrier, and the threadgroup count drops eightfold.
        // Specialized per width: see the kernel's own note.
        guard bits == 4 || bits == 5 || bits == 6 || bits == 8 else {
            throw MetalContext.ContextError.functionMissing("mlx_affine_gemv_\(bits)")
        }
        if bits == 5 {
            // Thirty-two values, five words, is the smallest whole unit at 5 bits (D-030).
            precondition(
                cols % 32 == 0 && groupSize % 32 == 0,
                "5-bit rows and groups must be multiples of 32 columns, got \(cols) / \(groupSize)")
        } else if bits == 6 {
            // Sixteen values, three words, is the smallest whole unit at 6 bits, and the kernel
            // reads the scale once a unit. A row or a group that is not a multiple of sixteen
            // would have a unit straddle it.
            precondition(
                cols % 16 == 0 && groupSize % 16 == 0,
                "6-bit rows and groups must be multiples of 16 columns, got \(cols) / \(groupSize)")
        } else {
            // A word must not straddle a group, which is what lets the kernel look the scale up
            // once per word. Every MLX group size is a power of two and at least 32, so this
            // refuses nothing real; it exists because the alternative to refusing is decoding
            // part of a row with a neighbouring group's scale and returning a finite wrong
            // answer.
            precondition(
                groupSize >= 32 / bits && groupSize % (32 / bits) == 0
                    && groupSize & (groupSize - 1) == 0,
                "group of \(groupSize) does not align with \(32 / bits) values a word")
        }
        try encode(
            "mlx_affine_gemv_\(bits)", in: commandBuffer,
            threadgroups: (rows + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup,
            threadsPerThreadgroup: Self.rowsPerThreadgroup * 32
        ) {
            $0.setBuffer(words, offset: wordsOffset, index: 0)
            $0.setBuffer(scales, offset: scalesOffset, index: 1)
            $0.setBuffer(biases, offset: biasesOffset, index: 2)
            $0.setBuffer(input, offset: inputOffset, index: 3)
            $0.setBuffer(output, offset: outputOffset, index: 4)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
        }
    }

    /// `Y = W · X` for an MLX affine matrix against `tokens` vectors at once.
    ///
    /// Bit-identical to calling `mlxAffineProjection` once per token, the kernel keeps each
    /// token's accumulation order, so it is a drop-in for prefill's per-token loop and the
    /// test can assert equality rather than a tolerance.
    ///
    /// - Parameters:
    ///   - input: `[tokens][cols]`, row-major.
    ///   - output: `[tokens][rows]`, row-major.
    /// Rows a simdgroup carries together. **Must equal `kRowBlock` in `gemma.metal`.**
    public static let rowBlock = 4

    /// Tokens carried together by the batched projection.
    ///
    /// **Must equal `kBatchTile` in `gemma.metal`**, and the two are edited together. They are
    /// one number in two languages, which is the shape of defect this project keeps meeting:
    /// changing the kernel alone left the transposed activations padded to 8 while the kernel
    /// read 16 at a time, so it read past the padding and the batched projection stopped
    /// matching the per-token one. That test is what caught it, immediately, and is the reason
    /// it stays a bit-exact comparison rather than a tolerance.
    ///
    /// Still 4 x 8, and re-confirmed at Qwen's shapes rather than inherited from M-045's sweep
    /// at 128 tokens. A sweep that moved only the kernel's constant reported 2 x 16 as 3.6x
    /// faster; with both constants moved together it is **twice as slow** end to end on both
    /// models. The first number was a kernel reading past activations padded for a tile it no
    /// longer used (M-063).
    public static let batchTile = 8

    /// `tokens` rounded up to the tile, which is how a transposed activation buffer is sized.
    public static func paddedTokens(_ tokens: Int) -> Int {
        (tokens + batchTile - 1) / batchTile * batchTile
    }

    /// Rearranges a chunk's activations from `[tokens][cols]` to `[cols][paddedTokens]`.
    ///
    /// The batched projection wants a column's tile of tokens contiguous. Padding rows are
    /// zeroed so the kernel needs no bounds test.
    public func transposeActivations(
        input: MTLBuffer, inputOffset: Int, output: MTLBuffer, outputOffset: Int,
        tokens: Int, cols: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        let padded = Self.paddedTokens(tokens)
        var dims = SIMD3<UInt32>(UInt32(tokens), UInt32(cols), UInt32(padded))
        let pipeline = try context.pipeline("transpose_activations")
        let encoder = try context.encoder(for: commandBuffer, name: "transpose_activations")
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: inputOffset, index: 0)
        encoder.setBuffer(output, offset: outputOffset, index: 1)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 2)
        encoder.dispatchThreads(
            MTLSize(width: cols, height: padded, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
    }

    /// Values in one chunk of the batched projection: four 32-bit words, so 32 at 4 bits and
    /// 16 at 8, at 6 bits the three-word unit, which is also 16, and at 5 bits the five-word
    /// unit, which is 32.
    public static func valuesPerChunk(bits: Int) -> Int {
        switch bits {
        case 5: return 32
        case 6: return 16
        default: return 4 * (32 / bits)
        }
    }

    /// Chunks a column range divides into at a given bit width, which is how `chunkSums` is
    /// sized.
    public static func chunkCount(cols: Int, bits: Int) -> Int {
        cols / valuesPerChunk(bits: bits)
    }

    /// The most chunks any supported width needs for `cols`, which is what a `sums` buffer
    /// shared across widths must hold. Sixteen values a chunk is the narrowest, at 6 and 8.
    public static func maximumChunkCount(cols: Int) -> Int { cols / 16 }

    /// Per-chunk sums of the activations, for the batched projection's bias term.
    ///
    /// `Σx` is row-independent, so computing it once here removes one instruction per value
    /// per token from the projection's inner loop, half of it. Depends on the bit width,
    /// because the chunk's width in columns does.
    public func chunkSums(
        input: MTLBuffer, inputOffset: Int, output: MTLBuffer, outputOffset: Int,
        tokens: Int, cols: Int, bits: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        let padded = Self.paddedTokens(tokens)
        let chunks = Self.chunkCount(cols: cols, bits: bits)
        guard chunks > 0 else { return }
        var dims = SIMD3<UInt32>(
            UInt32(chunks), UInt32(padded), UInt32(Self.valuesPerChunk(bits: bits)))
        let pipeline = try context.pipeline("chunk_sums")
        let encoder = try context.encoder(for: commandBuffer, name: "chunk_sums")
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: inputOffset, index: 0)
        encoder.setBuffer(output, offset: outputOffset, index: 1)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 2)
        encoder.dispatchThreads(
            MTLSize(width: chunks, height: padded, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
    }

    /// - Parameters:
    ///   - input: `[cols][paddedTokens]`, from `transposeActivations`.
    ///   - sums: `[chunks][paddedTokens]`, from `chunkSums` at the same bit width.
    ///   - output: `[tokens][rows]`, row-major.
    public func mlxAffineBatchedProjection(
        words: MTLBuffer, wordsOffset: Int,
        scales: MTLBuffer, scalesOffset: Int,
        biases: MTLBuffer, biasesOffset: Int,
        input: MTLBuffer, inputOffset: Int,
        sums: MTLBuffer, sumsOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        rows: Int, cols: Int, tokens: Int, bits: Int, groupSize: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        guard bits == 4 || bits == 5 || bits == 6 || bits == 8 else {
            throw MetalContext.ContextError.functionMissing("mlx_affine_gemm_\(bits)")
        }
        var dims = SIMD4<UInt32>(
            UInt32(rows), UInt32(cols), UInt32(tokens), UInt32(groupSize))
        var padded = UInt32(Self.paddedTokens(tokens))
        // Four tokens a tile for a batch that small: the eight-token tile is computed whole.
        let name = tokens <= 4 && bits != 6
            ? "mlx_affine_gemm_\(bits)_t4" : "mlx_affine_gemm_\(bits)"
        try encode(
            name, in: commandBuffer,
            threadgroups: (rows + Self.rowsPerThreadgroup * Self.rowBlock - 1)
                / (Self.rowsPerThreadgroup * Self.rowBlock),
            threadsPerThreadgroup: Self.rowsPerThreadgroup * 32
        ) {
            $0.setBuffer(words, offset: wordsOffset, index: 0)
            $0.setBuffer(scales, offset: scalesOffset, index: 1)
            $0.setBuffer(biases, offset: biasesOffset, index: 2)
            $0.setBuffer(input, offset: inputOffset, index: 3)
            $0.setBuffer(output, offset: outputOffset, index: 4)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
            $0.setBytes(&padded, length: 4, index: 6)
            $0.setBuffer(sums, offset: sumsOffset, index: 7)
        }
    }

    /// `hidden += rmsNorm(x, scale)` and `residual = hidden`, in one dispatch.
    public func fusedNormAddCopy(
        input: MTLBuffer, scale: MTLBuffer, scaleOffset: Int,
        hidden: MTLBuffer, residual: MTLBuffer,
        size: Int, eps: Float, in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var epsilon = eps
        try encode(
            "fused_norm_add_copy", in: commandBuffer,
            threadgroups: 1, threadsPerThreadgroup: 256
        ) {
            $0.setBuffer(input, offset: 0, index: 0)
            $0.setBuffer(scale, offset: scaleOffset, index: 1)
            $0.setBuffer(hidden, offset: 0, index: 2)
            $0.setBuffer(residual, offset: 0, index: 3)
            $0.setBytes(&count, length: 4, index: 4)
            $0.setBytes(&epsilon, length: 4, index: 5)
        }
    }

    /// `out = rmsNorm(x) · scale · factor`, the router's input, in one dispatch.
    public func fusedUnscaledNormScale(
        input: MTLBuffer, scale: MTLBuffer, scaleOffset: Int, output: MTLBuffer,
        size: Int, eps: Float, factor: Float, in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var epsilon = eps
        var multiplier = factor
        try encode(
            "fused_unscaled_norm_scale", in: commandBuffer,
            threadgroups: 1, threadsPerThreadgroup: 256
        ) {
            $0.setBuffer(input, offset: 0, index: 0)
            $0.setBuffer(scale, offset: scaleOffset, index: 1)
            $0.setBuffer(output, offset: 0, index: 2)
            $0.setBytes(&count, length: 4, index: 3)
            $0.setBytes(&epsilon, length: 4, index: 4)
            $0.setBytes(&multiplier, length: 4, index: 5)
        }
    }

    /// RMS-normalizes every head of a vector in one dispatch, one threadgroup to a head.
    ///
    /// - Parameter scale: the per-head weight, shared across heads, or `nil` for `v_norm`,
    ///   which is built without one and has no tensor in the checkpoint.
    public func rmsNormHeads(
        vector: MTLBuffer, scale: MTLBuffer?, scaleOffset: Int,
        heads: Int, headDim: Int, eps: Float, in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(headDim), scale == nil ? 0 : 1)
        var epsilon = eps
        try encode(
            "rms_norm_heads", in: commandBuffer,
            threadgroups: heads, threadsPerThreadgroup: min(256, max(32, headDim))
        ) {
            $0.setBuffer(vector, offset: 0, index: 0)
            // A kernel argument must be bound even when the flag says it is unused.
            $0.setBuffer(scale ?? vector, offset: scale == nil ? 0 : scaleOffset, index: 1)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)
            $0.setBytes(&epsilon, length: 4, index: 3)
        }
    }

    /// True when a projection source has a batched form. Only the MLX affine build does;
    /// BF16 has no GEMM and its caller falls back to the per-token path.
    public static func supportsBatching(_ source: ProjectionSource) -> Bool {
        if case .mlxAffine = source { return true }
        return false
    }

    /// The bit width a projection decodes at, or nil if it has no batched form.
    public static func bits(of source: ProjectionSource) -> Int? {
        if case .mlxAffine(_, _, _, _, _, _, let bits, _) = source { return bits }
        return nil
    }

    /// `Y = W · X` over a chunk, from a resolved projection source.
    public func encodeBatchedProjection(
        _ source: ProjectionSource,
        input: MTLBuffer, sums: MTLBuffer, output: MTLBuffer,
        rows: Int, cols: Int, tokens: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        guard case .mlxAffine(
            let words, let wordsOffset, let scales, let scalesOffset,
            let biases, let biasesOffset, let bits, let groupSize) = source
        else { throw MetalContext.ContextError.functionMissing("mlx_affine_gemm") }
        try mlxAffineBatchedProjection(
            words: words, wordsOffset: wordsOffset, scales: scales, scalesOffset: scalesOffset,
            biases: biases, biasesOffset: biasesOffset, input: input, inputOffset: 0,
            sums: sums, sumsOffset: 0, output: output, outputOffset: 0,
            rows: rows, cols: cols, tokens: tokens, bits: bits, groupSize: groupSize,
            in: commandBuffer)
    }

    // MARK: - Batched forms, for prefill

    /// Attention for a whole prefill chunk, one threadgroup a (token, head).
    ///
    /// - Parameter window: the sliding bound, or 0 for a full-attention layer. It has to
    ///   reproduce `KVCache.visibleRange`, which is where it comes from.
    public func attentionPrefill(
        query: MTLBuffer, keyCache: MTLBuffer, valueCache: MTLBuffer,
        sinks: MTLBuffer, sinksOffset: Int, output: MTLBuffer,
        qHeads: Int, kvHeads: Int, headDim: Int, tokens: Int,
        firstPosition: Int, window: Int, ringSize: Int, smScale: Float,
        /// One entry a token, the end of its bidirectional image block, or `nil` for none.
        /// Only Gemma's windowed layers pass one; every text-only path leaves it nil.
        blockEnds: MTLBuffer? = nil,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            headDim <= Self.maxAttentionHeadDim,
            "headDim \(headDim) exceeds attention_prefill's accumulator")
        var dims = SIMD4<UInt32>(
            UInt32(qHeads), UInt32(kvHeads), UInt32(headDim), UInt32(tokens))
        var span = SIMD4<UInt32>(
            UInt32(ringSize), UInt32(firstPosition), UInt32(window), 0)
        var scale = smScale
        Self.dispatchCounter.record("attention_prefill")
        let pipeline = try context.pipeline("attention_prefill")
        let encoder = try context.encoder(for: commandBuffer, name: "attention_prefill")
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(query, offset: 0, index: 0)
        encoder.setBuffer(keyCache, offset: 0, index: 1)
        encoder.setBuffer(valueCache, offset: 0, index: 2)
        encoder.setBuffer(sinks, offset: sinksOffset, index: 3)
        encoder.setBuffer(output, offset: 0, index: 4)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
        encoder.setBytes(&span, length: MemoryLayout<SIMD4<UInt32>>.size, index: 6)
        encoder.setBytes(&scale, length: 4, index: 7)
            // A zeroed scratch when there are none: the kernel reads one entry a token either
            // way, and zero means "ordinary token, causal only".
            encoder.setBuffer(
                blockEnds
                    ?? context.zeroedScratch("attention.blocks", bytes: max(tokens, 1) * 4) ?? query,
                offset: 0, index: 8)
        encoder.dispatchThreadgroups(
            MTLSize(width: qHeads, height: tokens, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(Self.attentionThreads, pipeline.maxTotalThreadsPerThreadgroup),
                height: 1, depth: 1))
    }

    /// `rmsNorm` over a chunk, one threadgroup a token.
    ///
    /// Same thread count and reduction order as the single-token kernel, so a chunk's result
    /// is bit-identical to normalizing its tokens one at a time, which prefill's contract
    /// requires.
    public func rmsNormBatched(
        input: MTLBuffer, inputOffset: Int, scale: MTLBuffer, scaleOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        tokens: Int, size: Int, eps: Float, in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var epsilon = eps
        try encode(
            "rms_norm_batched", in: commandBuffer,
            threadgroups: tokens, threadsPerThreadgroup: 256
        ) {
            $0.setBuffer(input, offset: inputOffset, index: 0)
            $0.setBuffer(scale, offset: scaleOffset, index: 1)
            $0.setBuffer(output, offset: outputOffset, index: 2)
            $0.setBytes(&count, length: 4, index: 3)
            $0.setBytes(&epsilon, length: 4, index: 4)
        }
    }

    /// `fusedNormAddCopy` over a chunk, one threadgroup a token.
    public func fusedNormAddCopyBatched(
        input: MTLBuffer, inputOffset: Int, scale: MTLBuffer, scaleOffset: Int,
        hidden: MTLBuffer, hiddenOffset: Int, residual: MTLBuffer, residualOffset: Int,
        tokens: Int, size: Int, eps: Float, in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var epsilon = eps
        try encode(
            "fused_norm_add_copy_batched", in: commandBuffer,
            threadgroups: tokens, threadsPerThreadgroup: 256
        ) {
            $0.setBuffer(input, offset: inputOffset, index: 0)
            $0.setBuffer(scale, offset: scaleOffset, index: 1)
            $0.setBuffer(hidden, offset: hiddenOffset, index: 2)
            $0.setBuffer(residual, offset: residualOffset, index: 3)
            $0.setBytes(&count, length: 4, index: 4)
            $0.setBytes(&epsilon, length: 4, index: 5)
        }
    }

    /// `fusedUnscaledNormScale` over a chunk, one threadgroup a token.
    public func fusedUnscaledNormScaleBatched(
        input: MTLBuffer, inputOffset: Int, scale: MTLBuffer, scaleOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        tokens: Int, size: Int, eps: Float, factor: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var epsilon = eps
        var multiplier = factor
        try encode(
            "fused_unscaled_norm_scale_batched", in: commandBuffer,
            threadgroups: tokens, threadsPerThreadgroup: 256
        ) {
            $0.setBuffer(input, offset: inputOffset, index: 0)
            $0.setBuffer(scale, offset: scaleOffset, index: 1)
            $0.setBuffer(output, offset: outputOffset, index: 2)
            $0.setBytes(&count, length: 4, index: 3)
            $0.setBytes(&epsilon, length: 4, index: 4)
            $0.setBytes(&multiplier, length: 4, index: 5)
        }
    }

    /// `applyRoPE` over a chunk, each token against its own rotary table.
    public func applyRoPEBatched(
        vector: MTLBuffer, vectorOffset: Int,
        cos: MTLBuffer, sin: MTLBuffer, tableStride: Int,
        tokens: Int, heads: Int, headDim: Int, rotaryDim: Int? = nil,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        let rotary = rotaryDim ?? headDim
        precondition(rotary > 0 && rotary <= headDim && rotary % 2 == 0, "rotary \(rotary)")
        var dims = SIMD4<UInt32>(
            UInt32(heads), UInt32(headDim), UInt32(rotary / 2), UInt32(tableStride))
        let pipeline = try context.pipeline("rope_apply_batched")
        let encoder = try context.encoder(for: commandBuffer, name: "rope_apply_batched")
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(vector, offset: vectorOffset, index: 0)
        encoder.setBuffer(cos, offset: 0, index: 1)
        encoder.setBuffer(sin, offset: 0, index: 2)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: heads * rotary / 2, height: tokens, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
    }

    // MARK: - Qwen linear attention

    /// One decode step of the gated delta rule, every value head of a layer.
    ///
    /// The state is read and written in place: this is the layer's whole memory, and the step
    /// advances it. Dispatched one threadgroup a value head, one thread a column of the state.
    public func qwenDeltaRuleStep(
        state: MTLBuffer, stateOffset: Int,
        query: MTLBuffer, key: MTLBuffer, value: MTLBuffer,
        // q, k and v are contiguous spans of one convolved vector in the block, so they are
        // the same buffer at three offsets rather than three buffers.
        queryOffset: Int = 0, keyOffset: Int = 0, valueOffset: Int = 0,
        a: MTLBuffer, b: MTLBuffer,
        // BF16 and offset, because in the installed model these are two short spans of the
        // resident file rather than buffers of their own.
        logA: MTLBuffer, logAOffset: Int = 0,
        dtBias: MTLBuffer, dtBiasOffset: Int = 0,
        output: MTLBuffer,
        valueHeads: Int, keyHeads: Int, keyDim: Int, valueDim: Int, eps: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            valueHeads % keyHeads == 0,
            "value heads share key heads in whole groups, got \(valueHeads) and \(keyHeads)")
        var dims = SIMD4<UInt32>(
            UInt32(valueHeads), UInt32(keyHeads), UInt32(keyDim), UInt32(valueDim))
        var epsilon = eps
        // One thread a column, and at least enough to run the key-dimension reduction above it.
        let threads = max(valueDim, min(keyDim, 256))
        try encode(
            "qwen_delta_rule_step", in: commandBuffer,
            threadgroups: valueHeads, threadsPerThreadgroup: threads
        ) {
            $0.setBuffer(state, offset: stateOffset, index: 0)
            $0.setBuffer(query, offset: queryOffset, index: 1)
            $0.setBuffer(key, offset: keyOffset, index: 2)
            $0.setBuffer(value, offset: valueOffset, index: 3)
            $0.setBuffer(a, offset: 0, index: 4)
            $0.setBuffer(b, offset: 0, index: 5)
            $0.setBuffer(logA, offset: logAOffset, index: 6)
            $0.setBuffer(dtBias, offset: dtBiasOffset, index: 7)
            $0.setBuffer(output, offset: 0, index: 8)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 9)
            $0.setBytes(&epsilon, length: 4, index: 10)
        }
    }

    /// One decode step of the depthwise causal convolution, advancing its window.
    ///
    /// `window` is `[kernel - 1][convDim]`, zeroed at the start of a sequence, and is updated
    /// in place: the call both reads the previous tokens and appends this one.
    public func qwenCausalConvStep(
        window: MTLBuffer, windowOffset: Int,
        input: MTLBuffer,
        weight: MTLBuffer, weightOffset: Int = 0,
        bias: MTLBuffer?, biasOffset: Int = 0,
        output: MTLBuffer, convDim: Int, kernel: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD3<UInt32>(UInt32(convDim), UInt32(kernel), bias == nil ? 0 : 1)
        try encodeLinear("qwen_causal_conv_step", in: commandBuffer, elements: convDim) {
            $0.setBuffer(window, offset: windowOffset, index: 0)
            $0.setBuffer(input, offset: 0, index: 1)
            $0.setBuffer(weight, offset: weightOffset, index: 2)
            // A kernel argument must be bound even when the flag says it is unused.
            $0.setBuffer(bias ?? input, offset: bias == nil ? 0 : biasOffset, index: 3)
            $0.setBuffer(output, offset: 0, index: 4)
            $0.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 5)
        }
    }

    /// The gated delta rule over a whole chunk, one dispatch instead of one a token.
    ///
    /// The state is carried across the chunk in device memory and left advanced by `tokens`,
    /// exactly as `tokens` calls to the step form would leave it.
    public func qwenDeltaRuleChunk(
        state: MTLBuffer, stateOffset: Int,
        qkv: MTLBuffer, a: MTLBuffer, b: MTLBuffer,
        logA: MTLBuffer, logAOffset: Int = 0,
        dtBias: MTLBuffer, dtBiasOffset: Int = 0,
        output: MTLBuffer, tokens: Int,
        valueHeads: Int, keyHeads: Int, keyDim: Int, valueDim: Int, eps: Float,
        snapshots: MTLBuffer? = nil,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            valueHeads % keyHeads == 0,
            "value heads share key heads in whole groups, got \(valueHeads) and \(keyHeads)")
        precondition(tokens > 0, "a chunk of no tokens is a caller's mistake, not a no-op")
        var dims = SIMD4<UInt32>(
            UInt32(valueHeads), UInt32(keyHeads), UInt32(keyDim), UInt32(valueDim))
        var count = UInt32(tokens)
        var epsilon = eps
        var snapshotting: UInt32 = snapshots == nil ? 0 : 1
        let threads = max(valueDim, min(keyDim, 256))
        try encode(
            "qwen_delta_rule_chunk", in: commandBuffer,
            threadgroups: valueHeads, threadsPerThreadgroup: threads
        ) {
            $0.setBuffer(state, offset: stateOffset, index: 0)
            $0.setBuffer(qkv, offset: 0, index: 1)
            $0.setBuffer(a, offset: 0, index: 2)
            $0.setBuffer(b, offset: 0, index: 3)
            $0.setBuffer(logA, offset: logAOffset, index: 4)
            $0.setBuffer(dtBias, offset: dtBiasOffset, index: 5)
            $0.setBuffer(output, offset: 0, index: 6)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 7)
            $0.setBytes(&count, length: 4, index: 8)
            $0.setBytes(&epsilon, length: 4, index: 9)
            $0.setBuffer(snapshots ?? state, offset: 0, index: 10)
            $0.setBytes(&snapshotting, length: 4, index: 11)
        }
    }

    /// The depthwise causal convolution over a whole chunk, one dispatch instead of one a token.
    public func qwenCausalConvChunk(
        window: MTLBuffer, windowOffset: Int,
        input: MTLBuffer,
        weight: MTLBuffer, weightOffset: Int = 0,
        bias: MTLBuffer?, biasOffset: Int = 0,
        output: MTLBuffer, tokens: Int, convDim: Int, kernel: Int,
        snapshots: MTLBuffer? = nil,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(kernel >= 1 && kernel <= 8, "the window is held in eight registers")
        precondition(tokens > 0, "a chunk of no tokens is a caller's mistake, not a no-op")
        var dims = SIMD3<UInt32>(UInt32(convDim), UInt32(kernel), bias == nil ? 0 : 1)
        var count = UInt32(tokens)
        var snapshotting: UInt32 = snapshots == nil ? 0 : 1
        try encodeLinear("qwen_causal_conv_chunk", in: commandBuffer, elements: convDim) {
            $0.setBuffer(window, offset: windowOffset, index: 0)
            $0.setBuffer(input, offset: 0, index: 1)
            $0.setBuffer(weight, offset: weightOffset, index: 2)
            $0.setBuffer(bias ?? weight, offset: bias == nil ? 0 : biasOffset, index: 3)
            $0.setBuffer(output, offset: 0, index: 4)
            $0.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 5)
            $0.setBytes(&count, length: 4, index: 6)
            $0.setBuffer(snapshots ?? window, offset: 0, index: 7)
            $0.setBytes(&snapshotting, length: 4, index: 8)
        }
    }

    /// Splits `q_proj`'s output into the query and its gate, per head.
    public func qwenSplitQueryGate(
        combined: MTLBuffer, query: MTLBuffer, gate: MTLBuffer,
        heads: Int, headDim: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(heads), UInt32(headDim))
        try encodeLinear(
            "qwen_split_query_gate", in: commandBuffer, elements: heads * headDim
        ) {
            $0.setBuffer(combined, offset: 0, index: 0)
            $0.setBuffer(query, offset: 0, index: 1)
            $0.setBuffer(gate, offset: 0, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
        }
    }

    /// `output · sigmoid(gate)`, in place, applied after attention.
    public func qwenApplyOutputGate(
        output: MTLBuffer, gate: MTLBuffer, count: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var size = UInt32(count)
        try encodeLinear("qwen_apply_output_gate", in: commandBuffer, elements: count) {
            $0.setBuffer(output, offset: 0, index: 0)
            $0.setBuffer(gate, offset: 0, index: 1)
            $0.setBytes(&size, length: 4, index: 2)
        }
    }

    /// The gated RMS norm on a linear layer's output, one threadgroup a value head.
    public func qwenGatedRMSNormHeads(
        input: MTLBuffer, weight: MTLBuffer, weightOffset: Int, gate: MTLBuffer,
        output: MTLBuffer, heads: Int, dim: Int, eps: Float, sigmoidGate: Bool = false,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(UInt32(heads), UInt32(dim), sigmoidGate ? 1 : 0, 0)
        var epsilon = eps
        try encode(
            "qwen_gated_rms_norm_heads", in: commandBuffer,
            threadgroups: heads, threadsPerThreadgroup: min(256, max(32, dim))
        ) {
            $0.setBuffer(input, offset: 0, index: 0)
            $0.setBuffer(weight, offset: weightOffset, index: 1)
            $0.setBuffer(gate, offset: 0, index: 2)
            $0.setBuffer(output, offset: 0, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
            $0.setBytes(&epsilon, length: 4, index: 5)
        }
    }

    /// `silu(gate) · up`, Qwen's SwiGLU.
    public func qwenSiluMultiply(
        gate: MTLBuffer, gateOffset: Int = 0, up: MTLBuffer, upOffset: Int = 0,
        output: MTLBuffer, outputOffset: Int = 0, size: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        try encodeLinear("qwen_silu_multiply", in: commandBuffer, elements: size) {
            $0.setBuffer(gate, offset: gateOffset, index: 0)
            $0.setBuffer(up, offset: upOffset, index: 1)
            $0.setBuffer(output, offset: outputOffset, index: 2)
            $0.setBytes(&count, length: 4, index: 3)
        }
    }

    /// Scales a vector by `sigmoid` of a single logit, in place.
    public func qwenScaleBySigmoid(
        target: MTLBuffer, logit: MTLBuffer, size: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        try encodeLinear("qwen_scale_by_sigmoid", in: commandBuffer, elements: size) {
            $0.setBuffer(target, offset: 0, index: 0)
            $0.setBuffer(logit, offset: 0, index: 1)
            $0.setBytes(&count, length: 4, index: 2)
        }
    }

    /// `cap · tanh(logits / cap)`, in place.
    public func softcapLogits(
        _ logits: MTLBuffer, offset: Int = 0, size: Int, cap: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var limit = cap
        try encodeLinear("logit_softcap", in: commandBuffer, elements: size) {
            $0.setBuffer(logits, offset: offset, index: 0)
            $0.setBytes(&count, length: 4, index: 1)
            $0.setBytes(&limit, length: 4, index: 2)
        }
    }

    /// MXFP4 expert projection: `y = W·x + bias`.
    public func expertProjection(
        blocks: MTLBuffer, blocksOffset: Int,
        scales: MTLBuffer, scalesOffset: Int,
        bias: MTLBuffer?, biasOffset: Int,
        input: MTLBuffer, inputOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        rows: Int, cols: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(rows), UInt32(cols))
        var hasBias = UInt32(bias == nil ? 0 : 1)
        // Variant chosen after a paired measurement: ×1.04 over the reference, with no
        // change in outputs (docs/02-MEASUREMENTS.md, M-005).
        try encode(
            "mxfp4_gemv_vectorized", in: commandBuffer,
            threadgroups: rows, threadsPerThreadgroup: gemvWidth(units: cols / 32)
        ) {
            $0.setBuffer(blocks, offset: blocksOffset, index: 0)
            $0.setBuffer(scales, offset: scalesOffset, index: 1)
            $0.setBuffer(bias ?? blocks, offset: bias == nil ? 0 : biasOffset, index: 2)
            $0.setBuffer(input, offset: inputOffset, index: 3)
            $0.setBuffer(output, offset: outputOffset, index: 4)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 5)
            $0.setBytes(&hasBias, length: 4, index: 6)
        }
    }

    /// RoPE in place over `heads` vectors of `headDim`.
    ///
    /// `rotaryDim` is how many leading components of each head turn, paired `i` with
    /// `i + rotaryDim / 2`; the rest pass through. Omitted, the whole head turns. The table
    /// holds at least `rotaryDim / 2` entries.
    public func applyRoPE(
        vector: MTLBuffer, vectorOffset: Int,
        cos: MTLBuffer, sin: MTLBuffer, tableOffset: Int,
        heads: Int, headDim: Int, rotaryDim: Int? = nil,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        let rotary = rotaryDim ?? headDim
        precondition(rotary > 0 && rotary <= headDim && rotary % 2 == 0, "rotary \(rotary)")
        var dims = SIMD4<UInt32>(UInt32(heads), UInt32(headDim), UInt32(rotary), 0)
        try encodeLinear("rope_apply", in: commandBuffer, elements: heads * rotary / 2) {
            $0.setBuffer(vector, offset: vectorOffset, index: 0)
            $0.setBuffer(cos, offset: tableOffset, index: 1)
            $0.setBuffer(sin, offset: tableOffset, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
        }
    }

    public func writeKeyValue(
        key: MTLBuffer, keyOffset: Int, value: MTLBuffer, valueOffset: Int,
        keyCache: MTLBuffer, valueCache: MTLBuffer,
        kvHeads: Int, headDim: Int, position: Int, ringSize: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(kvHeads), UInt32(headDim))
        var slot = SIMD2<UInt32>(UInt32(position), UInt32(ringSize))
        try encodeLinear("kv_cache_write", in: commandBuffer, elements: kvHeads * headDim) {
            $0.setBuffer(key, offset: keyOffset, index: 0)
            $0.setBuffer(value, offset: valueOffset, index: 1)
            $0.setBuffer(keyCache, offset: 0, index: 2)
            $0.setBuffer(valueCache, offset: 0, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
            $0.setBytes(&slot, length: MemoryLayout<SIMD2<UInt32>>.size, index: 5)
        }
    }

    /// Off switch for the key split, so a measurement can alternate between the two paths in one
    /// process. M-063 lost two days to comparing runs that were minutes apart on a machine that
    /// was warming up; the arms have to interleave, and interleaving needs a runtime toggle.
    /// Production never writes it.
    public nonisolated(unsafe) static var splitAttentionEnabled =
        ProcessInfo.processInfo.environment["HYDRA_NO_SPLIT_ATTENTION"] == nil

    /// Forces a chunk count instead of computing one, for the sweep in `bench-attention`.
    /// Production never writes it, and the automatic rule below is what it ships with.
    public nonisolated(unsafe) static var attentionChunkOverride: Int?

    /// How many key chunks decode attention should split across, or `nil` to stay on the
    /// single-threadgroup kernel.
    ///
    /// `attention_decode` launches one threadgroup a query head, so Qwen fills sixteen of a
    /// ten-core GPU's threadgroup slots however long the conversation is. M-067 measured that
    /// kernel about twelve times off the rate the weight projections achieve, and found long
    /// context costing Qwen 48 % of its decode speed.
    ///
    /// **Eight, and it does not depend on the head count.** The first version of this rule aimed
    /// at a fixed number of threadgroups and therefore divided by `qHeads`, on the theory that a
    /// model with many heads already fills the machine. M-068 swept the chunk count against all
    /// three shipped attention shapes and that theory is wrong in the one place it makes a
    /// difference: GPT-OSS has 64 query heads, the theory gives it 4 chunks, and it is 17 %
    /// faster at 21k with 16. The measured surface is flat and its broad floor is at 8 for every
    /// shape, within 7 % of each one's own optimum. So the parameter the rule had is gone.
    ///
    /// The floor of 128 keys a chunk is what keeps a chunk's eight simdgroups fed, and the 512
    /// entry threshold is simply the shortest history measured: below it the kernel costs tens
    /// of microseconds and nothing is at stake either way.
    /// Whether a shape reaches the grouped kernel.
    ///
    /// The group must divide the head count and the grouped-query ratio, or a group would
    /// straddle two key/value heads and read the wrong row for half its queries. The width bound
    /// is registers: a lane carries `headDim / 32` accumulators a head.
    public static func groupsQueryHeads(qHeads: Int, kvHeads: Int, headDim: Int) -> Bool {
        groupedAttentionEnabled
            && headDim <= groupedAttentionMaxHeadDim
            && qHeads % attentionHeadGroup == 0
            && kvHeads > 0
            && (qHeads / kvHeads) % attentionHeadGroup == 0
    }

    public static func attentionChunks(
        keyCount: Int, qHeads: Int = 0, kvHeads: Int = 0, headDim: Int = 0
    ) -> Int? {
        guard splitAttentionEnabled else { return nil }
        if let forced = attentionChunkOverride {
            let perChunk = (keyCount + forced - 1) / forced
            // Never strand a chunk with no keys: that is the -infinity NaN in `noChunkIsEmpty`.
            guard forced > 1, forced <= maxAttentionChunks, (forced - 1) * perChunk < keyCount
            else { return nil }
            return forced
        }
        guard keyCount >= 512 else { return nil }
        // Grouping changed which parameter binds, so it changed this one too.
        //
        // M-068 swept the chunk count against the kernel that ran one query head a threadgroup
        // and found a broad floor at 8. Reading a key row once for four heads cuts the
        // threadgroups fourfold and the traffic with them, and the machine stops being short of
        // bandwidth and starts being short of work: at 21,504 keys the old kernel preferred 2
        // chunks and the grouped one prefers 32, which is 2,825 µs against 3,849 at the old
        // default. Shipping the new kernel with the old rule would have left a third of the win
        // on the floor and nothing would have said so.
        let preferred = groupsQueryHeads(qHeads: qHeads, kvHeads: kvHeads, headDim: headDim)
            ? preferredGroupedAttentionChunks : preferredAttentionChunks
        return min(preferred, keyCount / 128)
    }

    /// The broad optimum M-068 measured, on Qwen's, Gemma's and GPT-OSS's attention shapes.
    public static let preferredAttentionChunks = 8

    /// The optimum for the grouped kernel, which is the cap the partial buffers allow.
    ///
    /// The sweep is still rising at 32, so this is a floor on the right answer rather than the
    /// answer. Going higher means sizing `maxAttentionChunks` higher first.
    public static let preferredGroupedAttentionChunks = 32

    /// Query heads served by one threadgroup, so a key row is read once for all of them.
    ///
    /// Must divide both the head count and the grouped-query ratio, or a group would straddle
    /// two key/value heads and read the wrong row for half its queries.
    public static let attentionHeadGroup = 4
    /// Grouping is offered only up to this head width, to bound the accumulators a lane holds.
    public static let groupedAttentionMaxHeadDim = 256
    /// For paired measurement, the way `HYDRA_NO_SPLIT_ATTENTION` works for the split.
    public nonisolated(unsafe) static var groupedAttentionEnabled =
        ProcessInfo.processInfo.environment["HYDRA_NO_GROUPED_ATTENTION"] == nil

    /// The chunk count the partial buffers are sized for. Larger than the rule ever asks for,
    /// because `attentionChunkOverride` sweeps past it and the buffers must survive the sweep.
    public static let maxAttentionChunks = 32

    private struct AttentionPartials {
        let max: MTLBuffer
        let denominator: MTLBuffer
        let output: MTLBuffer
    }

    /// Runs the key-split half of decode attention, leaving per-chunk partials for the merge.
    private func splitAttention(
        query: MTLBuffer, queryOffset: Int,
        keyCache: MTLBuffer, valueCache: MTLBuffer,
        sinks: MTLBuffer, sinksOffset: Int,
        qHeads: Int, kvHeads: Int, headDim: Int, keyCount: Int,
        ringSize: Int, startPosition: Int, smScale: Float,
        chunks: Int, in commandBuffer: MTLCommandBuffer
    ) throws -> AttentionPartials? {
        let slots = qHeads * chunks
        guard let maxima = context.scratch("attention.max", bytes: slots * 4),
            let denominators = context.scratch("attention.den", bytes: slots * 4),
            let outputs = context.scratch("attention.out", bytes: slots * headDim * 4)
        else { return nil }

        var dims = SIMD4<UInt32>(
            UInt32(qHeads), UInt32(kvHeads), UInt32(headDim), UInt32(keyCount))
        var span = SIMD4<UInt32>(
            UInt32(ringSize), UInt32(startPosition), UInt32(chunks), 0)
        var scale = smScale

        // The grouped kernel when the shape allows it, which is a register budget rather than a
        // preference: it carries `kAttentionGroup` accumulators a lane, so a wide head or a
        // grouped-query ratio the group does not divide falls back to one head a threadgroup.
        let grouped = Self.groupsQueryHeads(qHeads: qHeads, kvHeads: kvHeads, headDim: headDim)
        let name = grouped ? "attention_decode_grouped" : "attention_decode_split"
        let launched = grouped ? (qHeads / Self.attentionHeadGroup) * chunks : slots

        let pipeline = try context.pipeline(name)
        Self.dispatchCounter.record(name, threadgroups: launched)
        let encoder = try context.encoder(for: commandBuffer, name: name)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(query, offset: queryOffset, index: 0)
        encoder.setBuffer(keyCache, offset: 0, index: 1)
        encoder.setBuffer(valueCache, offset: 0, index: 2)
        encoder.setBuffer(sinks, offset: sinksOffset, index: 3)
        encoder.setBuffer(maxima, offset: 0, index: 4)
        encoder.setBuffer(denominators, offset: 0, index: 5)
        encoder.setBuffer(outputs, offset: 0, index: 6)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 7)
        encoder.setBytes(&span, length: MemoryLayout<SIMD4<UInt32>>.size, index: 8)
        encoder.setBytes(&scale, length: 4, index: 9)
        encoder.dispatchThreadgroups(
            MTLSize(width: grouped ? qHeads / Self.attentionHeadGroup : qHeads,
                    height: chunks, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(Self.attentionThreads, pipeline.maxTotalThreadsPerThreadgroup),
                height: 1, depth: 1))

        return AttentionPartials(max: maxima, denominator: denominators, output: outputs)
    }

    public func attention(
        query: MTLBuffer, queryOffset: Int,
        keyCache: MTLBuffer, valueCache: MTLBuffer,
        sinks: MTLBuffer, sinksOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        qHeads: Int, kvHeads: Int, headDim: Int, keyCount: Int,
        ringSize: Int, startPosition: Int, smScale: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            headDim <= Self.maxAttentionHeadDim,
            "headDim \(headDim) exceeds attention_decode's accumulator")
        var dims = SIMD4<UInt32>(
            UInt32(qHeads), UInt32(kvHeads), UInt32(headDim), UInt32(keyCount))
        var ring = SIMD2<UInt32>(UInt32(ringSize), UInt32(startPosition))
        var scale = smScale

        // Long histories go through the split kernel, which fills the machine; short ones stay
        // on the single-threadgroup kernel, where the merge would cost more than the split
        // saves. See `attentionChunks`.
        if let chunks = Self.attentionChunks(
                keyCount: keyCount, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim),
            let partials = try? splitAttention(
                query: query, queryOffset: queryOffset,
                keyCache: keyCache, valueCache: valueCache,
                sinks: sinks, sinksOffset: sinksOffset,
                qHeads: qHeads, kvHeads: kvHeads, headDim: headDim, keyCount: keyCount,
                ringSize: ringSize, startPosition: startPosition, smScale: smScale,
                chunks: chunks, in: commandBuffer)
        {
            var merge = SIMD3<UInt32>(UInt32(qHeads), UInt32(headDim), UInt32(chunks))
            try encode(
                "attention_decode_merge", in: commandBuffer,
                threadgroups: qHeads, threadsPerThreadgroup: 64
            ) {
                $0.setBuffer(partials.max, offset: 0, index: 0)
                $0.setBuffer(partials.denominator, offset: 0, index: 1)
                $0.setBuffer(partials.output, offset: 0, index: 2)
                $0.setBuffer(output, offset: outputOffset, index: 3)
                $0.setBytes(&merge, length: MemoryLayout<SIMD3<UInt32>>.size, index: 4)
            }
            return
        }

        try encode(
            // Eight simdgroups split the key range. Clamped by `encode` if the pipeline
            // allows fewer; the kernel reads its own simdgroup count and adapts.
            "attention_decode", in: commandBuffer,
            threadgroups: qHeads, threadsPerThreadgroup: Self.attentionThreads
        ) {
            $0.setBuffer(query, offset: queryOffset, index: 0)
            $0.setBuffer(keyCache, offset: 0, index: 1)
            $0.setBuffer(valueCache, offset: 0, index: 2)
            $0.setBuffer(sinks, offset: sinksOffset, index: 3)
            $0.setBuffer(output, offset: outputOffset, index: 4)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
            $0.setBytes(&ring, length: MemoryLayout<SIMD2<UInt32>>.size, index: 6)
            $0.setBytes(&scale, length: 4, index: 7)
        }
    }

    public func swiglu(
        input: MTLBuffer, inputOffset: Int,
        output: MTLBuffer, outputOffset: Int,
        size: Int, alpha: Float, limit: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        var params = SIMD2<Float>(alpha, limit)
        try encodeLinear("swiglu", in: commandBuffer, elements: size) {
            $0.setBuffer(input, offset: inputOffset, index: 0)
            $0.setBuffer(output, offset: outputOffset, index: 1)
            $0.setBytes(&count, length: 4, index: 2)
            $0.setBytes(&params, length: MemoryLayout<SIMD2<Float>>.size, index: 3)
        }
    }

    public func routerTopK(
        logits: MTLBuffer, logitsOffset: Int,
        indices: MTLBuffer, indicesOffset: Int = 0,
        weights: MTLBuffer, weightsOffset: Int = 0,
        expertCount: Int, topK: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            topK <= Self.maxRouterTopK,
            "the router kernel selects at most \(Self.maxRouterTopK) experts, asked \(topK)")
        var dims = SIMD2<UInt32>(UInt32(expertCount), UInt32(topK))
        try encode("router_topk", in: commandBuffer, threadgroups: 1, threadsPerThreadgroup: 32) {
            $0.setBuffer(logits, offset: logitsOffset, index: 0)
            $0.setBuffer(indices, offset: indicesOffset, index: 1)
            $0.setBuffer(weights, offset: weightsOffset, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
        }
    }

    /// Hy-MT3's router for one token: chosen on `sigmoid + bias`, weighted by the sigmoid,
    /// normalized over the chosen and scaled (D-028).
    public func routerSigmoidTopK(
        logits: MTLBuffer, bias: MTLBuffer, biasOffset: Int,
        indices: MTLBuffer, weights: MTLBuffer,
        expertCount: Int, topK: Int, scale: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            topK <= Self.maxRouterTopK,
            "the router kernel selects at most \(Self.maxRouterTopK) experts, asked \(topK)")
        var dims = SIMD2<UInt32>(UInt32(expertCount), UInt32(topK))
        var factor = scale
        try encode(
            "router_sigmoid_topk", in: commandBuffer, threadgroups: 1, threadsPerThreadgroup: 32
        ) {
            $0.setBuffer(logits, offset: 0, index: 0)
            $0.setBuffer(bias, offset: biasOffset, index: 1)
            $0.setBuffer(indices, offset: 0, index: 2)
            $0.setBuffer(weights, offset: 0, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
            $0.setBytes(&factor, length: 4, index: 5)
        }
    }

    /// The same for a chunk, one threadgroup a token.
    public func routerSigmoidTopKBatched(
        logits: MTLBuffer, bias: MTLBuffer, biasOffset: Int,
        indices: MTLBuffer, weights: MTLBuffer,
        expertCount: Int, topK: Int, tokens: Int, scale: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            topK <= Self.maxRouterTopK,
            "the router kernel selects at most \(Self.maxRouterTopK) experts, asked \(topK)")
        var dims = SIMD4<UInt32>(UInt32(expertCount), UInt32(topK), UInt32(tokens), 0)
        var factor = scale
        try encode(
            "router_sigmoid_topk_batch", in: commandBuffer,
            threadgroups: tokens, threadsPerThreadgroup: 32
        ) {
            $0.setBuffer(logits, offset: 0, index: 0)
            $0.setBuffer(bias, offset: biasOffset, index: 1)
            $0.setBuffer(indices, offset: 0, index: 2)
            $0.setBuffer(weights, offset: 0, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
            $0.setBytes(&factor, length: 4, index: 5)
        }
    }

    /// The shared expert's gate over a chunk, each token scaled by its own logit.
    public func qwenScaleBySigmoidBatched(
        target: MTLBuffer, logit: MTLBuffer, size: Int, tokens: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(size), UInt32(tokens))
        try encodeLinear(
            "qwen_scale_by_sigmoid_batched", in: commandBuffer, elements: size * tokens
        ) {
            $0.setBuffer(target, offset: 0, index: 0)
            $0.setBuffer(logit, offset: 0, index: 1)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)
        }
    }

    /// Sums each token's expert slots over a chunk, in slot order.
    public func sumExpertSlicesBatched(
        into output: MTLBuffer, slices: MTLBuffer, size: Int, count: Int, tokens: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD3<UInt32>(UInt32(size), UInt32(count), UInt32(tokens))
        try encodeLinear(
            "sum_expert_slices_batched", in: commandBuffer, elements: size * tokens
        ) {
            $0.setBuffer(output, offset: 0, index: 0)
            $0.setBuffer(slices, offset: 0, index: 1)
            $0.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 2)
        }
    }

    /// Gathers `count` rows named by `indices`, one dispatch for the group.
    ///
    /// The indices go through `setBytes`, which copies them into the command buffer as it is
    /// encoded. A shared buffer would alias: several expert groups are encoded into one command
    /// buffer, and the CPU filling it for the next group would overwrite what the previous
    /// group's dispatch has not yet read. That is not a hypothetical, it is what the first
    /// version of this did, and both prefill equivalence tests caught it.
    public func gatherRows(
        into destination: MTLBuffer, from source: MTLBuffer, indices: [UInt32],
        cols: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        let count = indices.count
        precondition(
            count * 4 <= 4096,
            "setBytes takes at most 4 KiB, so at most 1024 rows a group, asked \(count)")
        var dims = SIMD2<UInt32>(UInt32(cols), UInt32(count))
        var rows = indices
        try encodeLinear("gather_rows", in: commandBuffer, elements: count * cols) {
            $0.setBuffer(destination, offset: 0, index: 0)
            $0.setBuffer(source, offset: 0, index: 1)
            $0.setBytes(&rows, length: count * 4, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
        }
    }

    /// Scatters `count` contributions into the slots named by `slots`, each scaled by that
    /// slot's routing weight. One dispatch for the group.
    /// Slots go through `setBytes` for the reason `gatherRows` gives.
    public func scatterExpertScaled(
        into destination: MTLBuffer, contribution: MTLBuffer, weights: MTLBuffer,
        slots: [UInt32], cols: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        let count = slots.count
        precondition(count * 4 <= 4096, "at most 1024 members a group, asked \(count)")
        var dims = SIMD2<UInt32>(UInt32(cols), UInt32(count))
        var destinations = slots
        try encodeLinear("scatter_expert_scaled", in: commandBuffer, elements: count * cols) {
            $0.setBuffer(destination, offset: 0, index: 0)
            $0.setBuffer(contribution, offset: 0, index: 1)
            $0.setBuffer(weights, offset: 0, index: 2)
            $0.setBytes(&destinations, length: count * 4, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
        }
    }

    /// Router top-k for a whole chunk, one threadgroup a token.
    ///
    /// The single-token form is one dispatch of **one threadgroup**, and prefill was issuing it
    /// once a token a layer: 62,400 of them over a 1560-token prompt, each a serialization point
    /// where the GPU has one threadgroup of work in flight (M-061). The batched kernel already
    /// existed for GPT-OSS and this path never used it.
    public func routerTopKBatched(
        logits: MTLBuffer, indices: MTLBuffer, weights: MTLBuffer,
        expertCount: Int, topK: Int, tokens: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            topK <= Self.maxRouterTopK,
            "the router kernel selects at most \(Self.maxRouterTopK) experts, asked \(topK)")
        var dims = SIMD4<UInt32>(UInt32(expertCount), UInt32(topK), UInt32(tokens), 0)
        try encode(
            "router_topk_batch", in: commandBuffer,
            threadgroups: tokens, threadsPerThreadgroup: 32
        ) {
            $0.setBuffer(logits, offset: 0, index: 0)
            $0.setBuffer(indices, offset: 0, index: 1)
            $0.setBuffer(weights, offset: 0, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
        }
    }

    /// Gemma's router top-k for a chunk, one threadgroup a token. See `routerTopKBatched`.
    public func gemmaRouterTopKBatched(
        logits: MTLBuffer, perExpertScale: MTLBuffer, perExpertScaleOffset: Int,
        indices: MTLBuffer, weights: MTLBuffer,
        expertCount: Int, topK: Int, tokens: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(
            topK <= Self.maxRouterTopK,
            "the router kernel selects at most \(Self.maxRouterTopK) experts, asked \(topK)")
        var dims = SIMD4<UInt32>(UInt32(expertCount), UInt32(topK), UInt32(tokens), 0)
        try encode(
            "gemma_router_topk_batch", in: commandBuffer,
            threadgroups: tokens, threadsPerThreadgroup: 32
        ) {
            $0.setBuffer(logits, offset: 0, index: 0)
            $0.setBuffer(perExpertScale, offset: perExpertScaleOffset, index: 1)
            $0.setBuffer(indices, offset: 0, index: 2)
            $0.setBuffer(weights, offset: 0, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
        }
    }

    /// Scales every expert slot by its routing weight in one dispatch.
    public func qwenScaleSlices(
        slices: MTLBuffer, weights: MTLBuffer, size: Int, count: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(size), UInt32(count))
        try encodeLinear("qwen_scale_slices", in: commandBuffer, elements: size * count) {
            $0.setBuffer(slices, offset: 0, index: 0)
            $0.setBuffer(weights, offset: 0, index: 1)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)
        }
    }

    public func addInPlace(
        target: MTLBuffer, targetOffset: Int,
        addend: MTLBuffer, addendOffset: Int, size: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        try encodeLinear("add_inplace", in: commandBuffer, elements: size) {
            $0.setBuffer(target, offset: targetOffset, index: 0)
            $0.setBuffer(addend, offset: addendOffset, index: 1)
            $0.setBytes(&count, length: 4, index: 2)
        }
    }

    public func copy(
        into destination: MTLBuffer, destinationOffset: Int,
        from source: MTLBuffer, sourceOffset: Int, size: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        try encodeLinear("copy_buffer", in: commandBuffer, elements: size) {
            $0.setBuffer(destination, offset: destinationOffset, index: 0)
            $0.setBuffer(source, offset: sourceOffset, index: 1)
            $0.setBytes(&count, length: 4, index: 2)
        }
    }

    public func fillZero(
        _ buffer: MTLBuffer, offset: Int, size: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        var count = UInt32(size)
        try encodeLinear("fill_zero", in: commandBuffer, elements: size) {
            $0.setBuffer(buffer, offset: offset, index: 0)
            $0.setBytes(&count, length: 4, index: 1)
        }
    }

    /// `out += weight[index] · contribution`. The weight is read from a GPU buffer: the
    /// expert identifiers come from the router, and bringing their weights back to the CPU
    /// would cost a synchronization round trip.
    public func writeExpertScaled(
        into output: MTLBuffer, outputOffset: Int,
        contribution: MTLBuffer, contributionOffset: Int,
        weights: MTLBuffer, weightIndex: Int, size: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(size), UInt32(weightIndex))
        try encodeLinear("write_expert_scaled", in: commandBuffer, elements: size) {
            $0.setBuffer(output, offset: outputOffset, index: 0)
            $0.setBuffer(contribution, offset: contributionOffset, index: 1)
            $0.setBuffer(weights, offset: 0, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
        }
    }

    public func sumExpertSlices(
        into output: MTLBuffer, slices: MTLBuffer, size: Int, count: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(size), UInt32(count))
        try encodeLinear("sum_expert_slices", in: commandBuffer, elements: size) {
            $0.setBuffer(output, offset: 0, index: 0)
            $0.setBuffer(slices, offset: 0, index: 1)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)
        }
    }

    public func accumulateExpert(
        into output: MTLBuffer, outputOffset: Int,
        contribution: MTLBuffer, contributionOffset: Int,
        weights: MTLBuffer, weightIndex: Int, size: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(size), UInt32(weightIndex))
        try encodeLinear("accumulate_expert", in: commandBuffer, elements: size) {
            $0.setBuffer(output, offset: outputOffset, index: 0)
            $0.setBuffer(contribution, offset: contributionOffset, index: 1)
            $0.setBuffer(weights, offset: 0, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
        }
    }
}

// MARK: - Fused routed experts (M-081)

extension ForwardEncoder {

    /// Where an expert's nine tensors sit, relative to its gate's words, and their widths.
    struct ExpertGeometry: Equatable {
        var offsets: [UInt32]  // gate w/s/b, up w/s/b, down w/s/b
        var gateBits: Int
        var downBits: Int
        var groupSize: Int
    }

    /// The geometry of an expert whose three projections are MLX affine and live in one buffer,
    /// or nil when the fused kernels cannot read it.
    static func expertGeometry(
        gate: ProjectionSource, up: ProjectionSource, down: ProjectionSource
    ) -> (buffer: MTLBuffer, base: Int, geometry: ExpertGeometry)? {
        guard case let .mlxAffine(gw, gwo, gs, gso, gb, gbo, gateBits, group) = gate,
            case let .mlxAffine(uw, uwo, us, uso, ub, ubo, upBits, upGroup) = up,
            case let .mlxAffine(dw, dwo, ds, dso, db, dbo, downBits, downGroup) = down,
            upBits == gateBits, upGroup == group, downGroup == group,
            [gs, gb, uw, us, ub, dw, ds, db].allSatisfy({ $0 === gw }),
            gateBits == 4 || gateBits == 8,
            downBits == 4 || downBits == 5 || downBits == 8
        else { return nil }
        let all = [gwo, gso, gbo, uwo, uso, ubo, dwo, dso, dbo]
        guard let base = all.min(), base % 4 == 0 else { return nil }
        return (gw, base, ExpertGeometry(
            offsets: all.map { UInt32($0 - base) }, gateBits: gateBits, downBits: downBits,
            groupSize: group))
    }

    /// Gate, up and SiLU of every expert in one launch: `activated[e][r]`.
    func qwenFusedGateUp(
        blobs: [(buffer: MTLBuffer, base: Int)], geometry: ExpertGeometry,
        input: MTLBuffer, activated: MTLBuffer, inner: Int, cols: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(!blobs.isEmpty && blobs.count <= 8)
        var dims = SIMD4<UInt32>(
            UInt32(inner), UInt32(cols), UInt32(geometry.groupSize), UInt32(blobs.count))
        var offsets = geometry.offsets
        let perExpert = (inner + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup
        try encode(
            "qwen_experts_gate_up_\(geometry.gateBits)", in: commandBuffer,
            threadgroups: perExpert * blobs.count,
            threadsPerThreadgroup: Self.rowsPerThreadgroup * 32
        ) {
            for slot in 0..<8 {
                let blob = blobs[min(slot, blobs.count - 1)]
                $0.setBuffer(blob.buffer, offset: blob.base, index: slot)
            }
            $0.setBuffer(input, offset: 0, index: 8)
            $0.setBuffer(activated, offset: 0, index: 9)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 10)
            $0.setBytes(&offsets, length: offsets.count * 4, index: 11)
        }
    }

    /// Every expert's down projection, weighted, summed in rank order, plus the shared
    /// expert: `output[r]`.
    func qwenFusedDown(
        blobs: [(buffer: MTLBuffer, base: Int)], geometry: ExpertGeometry,
        activated: MTLBuffer, weights: MTLBuffer, shared: MTLBuffer, output: MTLBuffer,
        hidden: Int, inner: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(!blobs.isEmpty && blobs.count <= 8)
        var dims = SIMD4<UInt32>(
            UInt32(hidden), UInt32(inner), UInt32(geometry.groupSize), UInt32(blobs.count))
        var offsets = geometry.offsets
        try encode(
            "qwen_experts_down_\(geometry.downBits)", in: commandBuffer,
            threadgroups: (hidden + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup,
            threadsPerThreadgroup: Self.rowsPerThreadgroup * 32
        ) {
            for slot in 0..<8 {
                let blob = blobs[min(slot, blobs.count - 1)]
                $0.setBuffer(blob.buffer, offset: blob.base, index: slot)
            }
            $0.setBuffer(activated, offset: 0, index: 8)
            $0.setBuffer(weights, offset: 0, index: 9)
            $0.setBuffer(shared, offset: 0, index: 10)
            $0.setBuffer(output, offset: 0, index: 11)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 12)
            $0.setBytes(&offsets, length: offsets.count * 4, index: 13)
        }
    }
}

extension ForwardEncoder {

    /// The batched forms of the two fused expert kernels, for a few tokens (M-081): every
    /// (token, rank) pair has its own expert, found through a table of GPU addresses, so a
    /// layer's experts, however many distinct, are two launches.
    func qwenFusedExpertsBatch(
        pairs: [(buffer: MTLBuffer, base: Int)], geometry: ExpertGeometry, ranks: Int,
        tokens: Int, input: MTLBuffer, activated: MTLBuffer, weights: MTLBuffer,
        shared: MTLBuffer, output: MTLBuffer, hidden: Int, inner: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition(pairs.count == tokens * ranks && pairs.count <= 64)
        var table = [UInt64](repeating: 0, count: 64)
        for (index, pair) in pairs.enumerated() {
            table[index] = pair.buffer.gpuAddress + UInt64(pair.base)
        }
        var distinct: [ObjectIdentifier: MTLBuffer] = [:]
        for pair in pairs { distinct[ObjectIdentifier(pair.buffer)] = pair.buffer }
        let resources = Array(distinct.values)
        var offsets = geometry.offsets
        var count = UInt32(ranks)

        var upDims = SIMD4<UInt32>(
            UInt32(inner), UInt32(hidden), UInt32(geometry.groupSize), UInt32(pairs.count))
        let perPair = (inner + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup
        try encode(
            "qwen_experts_gate_up_batch_\(geometry.gateBits)", in: commandBuffer,
            threadgroups: perPair * pairs.count,
            threadsPerThreadgroup: Self.rowsPerThreadgroup * 32
        ) {
            $0.useResources(resources, usage: .read)
            $0.setBytes(&table, length: table.count * 8, index: 0)
            $0.setBuffer(input, offset: 0, index: 1)
            $0.setBuffer(activated, offset: 0, index: 2)
            $0.setBytes(&upDims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
            $0.setBytes(&offsets, length: offsets.count * 4, index: 4)
            $0.setBytes(&count, length: 4, index: 5)
        }

        var downDims = SIMD4<UInt32>(
            UInt32(hidden), UInt32(inner), UInt32(geometry.groupSize), UInt32(tokens))
        let perToken = (hidden + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup
        try encode(
            "qwen_experts_down_batch_\(geometry.downBits)", in: commandBuffer,
            threadgroups: perToken * tokens,
            threadsPerThreadgroup: Self.rowsPerThreadgroup * 32
        ) {
            $0.useResources(resources, usage: .read)
            $0.setBytes(&table, length: table.count * 8, index: 0)
            $0.setBuffer(activated, offset: 0, index: 1)
            $0.setBuffer(weights, offset: 0, index: 2)
            $0.setBuffer(shared, offset: 0, index: 3)
            $0.setBuffer(output, offset: 0, index: 4)
            $0.setBytes(&downDims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
            $0.setBytes(&offsets, length: offsets.count * 4, index: 6)
            $0.setBytes(&count, length: 4, index: 7)
        }
    }
}
