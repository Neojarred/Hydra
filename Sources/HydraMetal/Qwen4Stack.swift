import Foundation
import HydraCore
import Metal

/// What Qwen 4 wraps around Qwen 3.6's blocks (D-030): the hyper-connection streams, the
/// engram, and the indexer that makes long-context attention sparse.
///
/// The blocks themselves are 3.6's. A layer runs
///
/// ```
/// h += engram(h, ids)                         layer 1 only
/// x, a = attn_hyper_connection(h)             mix four streams into one input
/// h += a ⊗ mixer(x)                           no input norm, no residual of its own
/// x, m = mlp_hyper_connection(h)
/// h += m ⊗ moe(x)
/// ```
///
/// with `h` four streams of the hidden size, `8192` floats a token, and the head reads the
/// final mixer's single stream. This type owns everything in that picture that is not a
/// 3.6 block: the weights, the state that rewinds with the recurrent layers, and the
/// encoding. Every function takes a token count, so prefill is decode with more rows.
public final class Qwen4Stack: @unchecked Sendable {

    public typealias Span = (buffer: MTLBuffer, offset: Int)

    /// `y = W · x` over `tokens` rows, however the caller stages a batched input. Decode and
    /// prefill differ only in this.
    public typealias Project = (
        _ source: ForwardEncoder.ProjectionSource, _ input: MTLBuffer, _ output: MTLBuffer,
        _ rows: Int, _ cols: Int, _ commandBuffer: MTLCommandBuffer
    ) throws -> Void

    // MARK: - Weights

    public struct Hyper {
        public let norm: Span
        public let down: ForwardEncoder.ProjectionSource
        public let up: ForwardEncoder.ProjectionSource
        /// False for the final mixer, whose `down` has only the rank's rows.
        public let injects: Bool
        public init(
            norm: Span, down: ForwardEncoder.ProjectionSource,
            up: ForwardEncoder.ProjectionSource, injects: Bool
        ) {
            self.norm = norm
            self.down = down
            self.up = up
            self.injects = injects
        }
    }

    public struct EngramWeights {
        public let keyProj: ForwardEncoder.ProjectionSource
        public let valueProj: ForwardEncoder.ProjectionSource
        public let normKey: Span
        public let normQuery: Span
        public let normConv: Span
        public let conv: Span
    }

    public struct IndexerWeights {
        public let qk: ForwardEncoder.ProjectionSource
        public let qNorm: Span
        public let kNorm: Span
    }

    public struct LayerWeights {
        public let attention: Hyper
        public let mlp: Hyper
        public let engram: EngramWeights?
        public let indexer: IndexerWeights?
    }

    // MARK: - Working buffers

    public final class Scratch {
        public let tokens: Int
        public let hyperNormed: MTLBuffer
        public let down: MTLBuffer
        public let squashed: MTLBuffer
        public let up: MTLBuffer
        public let attentionInject: MTLBuffer
        public let mlpInject: MTLBuffer
        /// The final mixer's single stream, which the head reads.
        public let mixed: MTLBuffer
        /// The n-gram rows the CPU read, one block of `tokens` rows per engram layer.
        public let engramRows: MTLBuffer
        public let engramRaw: MTLBuffer
        public let engramKey: MTLBuffer
        public let engramQuery: MTLBuffer
        public let engramValue: MTLBuffer
        public let engramGated: MTLBuffer
        public let engramNormed: MTLBuffer
        public let indexerQK: MTLBuffer
        public let indexerQuery: MTLBuffer
        public let scores: MTLBuffer
        public let positions: MTLBuffer
        public let counts: MTLBuffer

        init(config: Qwen35MoeConfig, extras: Qwen4Extras, tokens: Int, maxBlocks: Int,
             listWidth: Int, device: MTLDevice) throws {
            func make(_ floats: Int, _ name: String) throws -> MTLBuffer {
                guard let buffer = device.makeBuffer(
                    length: max(floats, 1) * 4, options: .storageModeShared)
                else { throw ModelRunner.RunnerError.allocationFailed(name) }
                return buffer
            }
            let wide = config.hyperDim
            self.tokens = tokens
            hyperNormed = try make(tokens * wide, "qwen4.hyperNormed")
            down = try make(tokens * extras.hyperDownRows, "qwen4.down")
            squashed = try make(tokens * extras.hyperRank, "qwen4.squashed")
            up = try make(tokens * wide, "qwen4.up")
            attentionInject = try make(tokens * extras.hyperStreams, "qwen4.attnInject")
            mlpInject = try make(tokens * extras.hyperStreams, "qwen4.mlpInject")
            mixed = try make(tokens * config.hiddenSize, "qwen4.mixed")
            engramRows = try make(
                max(extras.engramLayers.count, 1) * tokens * extras.engramEmbedDim,
                "qwen4.engramRows")
            engramRaw = try make(tokens * wide, "qwen4.engramRaw")
            engramKey = try make(tokens * wide, "qwen4.engramKey")
            engramQuery = try make(tokens * wide, "qwen4.engramQuery")
            engramValue = try make(tokens * config.hiddenSize, "qwen4.engramValue")
            engramGated = try make(tokens * wide, "qwen4.engramGated")
            engramNormed = try make(tokens * wide, "qwen4.engramNormed")
            indexerQK = try make(tokens * extras.indexerProjectionRows, "qwen4.indexerQK")
            indexerQuery = try make(
                tokens * extras.indexerHeads * extras.indexerHeadDim, "qwen4.indexerQuery")
            scores = try make(tokens * maxBlocks, "qwen4.scores")
            positions = try make(tokens * listWidth, "qwen4.positions")
            counts = try make(tokens, "qwen4.counts")
        }

        var byteCount: Int {
            [hyperNormed, down, squashed, up, attentionInject, mlpInject, mixed, engramRows,
             engramRaw, engramKey, engramQuery, engramValue, engramGated, engramNormed,
             indexerQK, indexerQuery, scores, positions, counts].reduce(0) { $0 + $1.length }
        }
    }

    /// An attending layer's indexer memory: the raw keys of the block still filling, and one
    /// compressed key for every block that has completed.
    public struct IndexerState {
        public let ring: MTLBuffer
        public let blocks: MTLBuffer
    }

    /// What the indexer chose, for the attention kernel that reads it.
    public struct Selection {
        public let positions: MTLBuffer
        public let counts: MTLBuffer
        public let listWidth: Int
    }

    // MARK: - State

    public let config: Qwen35MoeConfig
    public let extras: Qwen4Extras
    public let layers: [LayerWeights]
    public let finalMixer: Hyper
    public let decodeScratch: Scratch
    /// Blocks the context can hold, the width of a token's score row.
    public let maxBlocks: Int
    /// The longest position list a query can have: its picked blocks and its own.
    public let listWidth: Int

    private let encoder: ForwardEncoder
    private let device: MTLDevice
    /// Nil for the drafter, which has no engram.
    private let reader: Qwen4EngramReader?
    private var engramConvState: [Int: MTLBuffer] = [:]
    private var indexerState: [Int: IndexerState] = [:]
    /// Every token the model has been fed, by position: the n-gram hash reads the two before
    /// the current one. Truncated on rewind, which is all a rewind needs from it.
    public private(set) var tokens: [Int] = []
    /// Each position's rotary position, `(t, h, w, 0)`: a block key turns at its first
    /// token's, which for a picture's tokens is a point on the image's grid.
    public private(set) var axes: [SIMD4<UInt32>] = []

    public init(
        config: Qwen35MoeConfig, weights: Qwen35MoeWeights, engram url: URL,
        contextLength: Int, state: RecurrentStateCache, encoder: ForwardEncoder,
        device: MTLDevice
    ) throws {
        guard let extras = config.qwen4 else {
            preconditionFailure("a Qwen 4 stack for a model without Qwen 4's extras")
        }
        self.config = config
        self.extras = extras
        self.encoder = encoder
        self.device = device
        self.layers = try (0..<config.layerCount).map { try weights.qwen4Layer($0) }
        self.finalMixer = try weights.finalMixer()
        self.reader = extras.engramLayers.isEmpty
            ? nil : try Qwen4EngramReader(url: url, config: config)
        self.maxBlocks = contextLength / extras.indexerCompressRatio + 1
        self.listWidth = (extras.indexerBlockTopK + 1) * extras.indexerCompressRatio
        self.decodeScratch = try Scratch(
            config: config, extras: extras, tokens: 1, maxBlocks: maxBlocks,
            listWidth: listWidth, device: device)

        func make(_ floats: Int, _ name: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(
                length: max(floats, 1) * 4, options: .storageModeShared)
            else { throw ModelRunner.RunnerError.allocationFailed(name) }
            return buffer
        }
        // The running memories rewind with the recurrent layers: the same checkpoints, so
        // the two can never describe different prefixes. The block keys need no saving: a
        // completed block's key never changes, and one past a rewind is rewritten before any
        // query can see it.
        for layer in extras.engramLayers {
            let conv = try make(extras.engramConvHistory * config.hyperDim, "qwen4.engramConv")
            state.register(auxiliary: conv)
            engramConvState[layer] = conv
        }
        for layer in 0..<config.layerCount where config.attentionPattern(atLayer: layer) == .full {
            let ring = try make(
                extras.indexerCompressRatio * extras.indexerHeadDim, "qwen4.indexerRing")
            state.register(auxiliary: ring)
            indexerState[layer] = IndexerState(
                ring: ring, blocks: try make(maxBlocks * extras.indexerHeadDim, "qwen4.blocks"))
        }
    }

    public func makeScratch(tokens: Int) throws -> Scratch {
        try Scratch(
            config: config, extras: extras, tokens: tokens, maxBlocks: maxBlocks,
            listWidth: listWidth, device: device)
    }

    public var byteCount: Int {
        decodeScratch.byteCount
            + engramConvState.values.reduce(0) { $0 + $1.length }
            + indexerState.values.reduce(0) { $0 + $1.ring.length + $1.blocks.length }
    }

    // MARK: - Token history

    public func reset() {
        tokens.removeAll()
        axes.removeAll()
        speculation = nil
    }

    public func rewind(to count: Int) {
        if count < tokens.count { tokens.removeLast(tokens.count - count) }
        if count < axes.count { axes.removeLast(axes.count - count) }
    }

    // MARK: - Speculation

    /// What a verification overwrites that the recurrent cache's snapshots do not cover.
    ///
    /// The engram's convolution history is the last few rows of its normed input, so after a
    /// verification that keeps `accepted` tokens it is the saved history followed by those
    /// tokens' rows, which the pass leaves in the scratch. The indexer's ring holds a row per
    /// position modulo four, and a pass of at most four tokens writes each row once, so the
    /// rows of the rejected positions are put back from the saved copy.
    private var speculation: (origin: Int, tokens: Int, conv: [Int: [Float]], rings: [Int: [Float]])?

    public func beginSpeculation(tokens count: Int) {
        precondition(count <= extras.indexerCompressRatio, "a verification wider than a block")
        func copy(_ buffer: MTLBuffer) -> [Float] {
            Array(UnsafeBufferPointer(
                start: buffer.contents().bindMemory(to: Float.self, capacity: buffer.length / 4),
                count: buffer.length / 4))
        }
        speculation = (
            tokens.count, count,
            engramConvState.mapValues(copy), indexerState.mapValues { copy($0.ring) })
    }

    /// Ends the verification keeping its first `accepted` tokens. `scratch` is the one the
    /// pass ran with.
    public func settle(accepted: Int, scratch: Scratch) {
        guard let flight = speculation else { return }
        speculation = nil
        if accepted < flight.tokens {
            let wide = config.hyperDim
            let history = extras.engramConvHistory
            let normed = scratch.engramNormed.contents().bindMemory(
                to: Float.self, capacity: scratch.tokens * wide)
            for (layer, buffer) in engramConvState {
                guard let saved = flight.conv[layer] else { continue }
                var rows = saved
                rows += Array(UnsafeBufferPointer(start: normed, count: accepted * wide))
                let kept = rows.suffix(history * wide)
                let target = buffer.contents().bindMemory(to: Float.self, capacity: history * wide)
                for (i, v) in kept.enumerated() { target[i] = v }
            }
            let ratio = extras.indexerCompressRatio
            let dim = extras.indexerHeadDim
            for (layer, state) in indexerState {
                guard let saved = flight.rings[layer] else { continue }
                let ring = state.ring.contents().bindMemory(to: Float.self, capacity: ratio * dim)
                for position in (flight.origin + accepted)..<(flight.origin + flight.tokens) {
                    let row = position % ratio
                    for i in 0..<dim { ring[row * dim + i] = saved[row * dim + i] }
                }
            }
        }
        rewind(to: flight.origin + accepted)
    }

    /// The `ngramSize - 1` tokens before position `position`, oldest first, the end token
    /// standing in for the start of the sequence.
    private func history(before position: Int, pending: [Int]) -> [Int] {
        let span = extras.ngramSize - 1
        return (0..<span).map { k in
            let p = position - span + k
            if p < 0 { return extras.ngramEndToken }
            return p < tokens.count ? tokens[p] : pending[p - tokens.count]
        }
    }

    /// Reads the n-gram rows of `ids`, the tokens at positions `tokens.count ..<`, into the
    /// scratch, and records them with their rotary positions. The CPU's half of the engram;
    /// call before the command buffer that reads the rows is committed.
    public func feed(_ ids: [Int], axes rotary: [SIMD4<UInt32>], scratch: Scratch) {
        precondition(ids.count <= scratch.tokens && rotary.count == ids.count)
        axes += rotary
        let width = extras.engramEmbedDim
        let base = scratch.engramRows.contents().bindMemory(
            to: Float.self, capacity: scratch.engramRows.length / 4)
        let start = tokens.count
        for (slot, layer) in extras.engramLayers.enumerated() {
            for (t, id) in ids.enumerated() {
                let row = UnsafeMutableBufferPointer(
                    start: base.advanced(by: (slot * scratch.tokens + t) * width), count: width)
                reader?.read(
                    layer: layer, token: id,
                    history: history(before: start + t, pending: ids), into: row)
            }
        }
        tokens += ids
    }

    // MARK: - Encoding

    /// Copies each token's embedding, written into the first stream of its row, into the
    /// other three: the streams start equal.
    public func tile(hidden: MTLBuffer, rows: Int) {
        let size = config.hiddenSize
        let streams = extras.hyperStreams
        let base = hidden.contents().bindMemory(to: Float.self, capacity: rows * streams * size)
        for t in 0..<rows {
            let source = base.advanced(by: t * streams * size)
            for s in 1..<streams {
                source.advanced(by: s * size).update(from: source, count: size)
            }
        }
    }

    /// One hyper-connection: the four streams mixed into `mixed`, and, unless this is the
    /// final mixer, each stream's weight for what the sublayer returns into `inject`.
    public func encodeMix(
        _ hyper: Hyper, hidden: MTLBuffer, mixed: Span, inject: MTLBuffer,
        tokens: Int, scratch: Scratch, project: Project, in commandBuffer: MTLCommandBuffer
    ) throws {
        let streams = extras.hyperStreams
        let size = config.hiddenSize
        let rank = extras.hyperRank
        let downRows = hyper.injects ? extras.hyperDownRows : rank
        try encoder.qwen4GroupRMSNorm(
            input: (hidden, 0), weight: hyper.norm, output: (scratch.hyperNormed, 0),
            tokens: tokens, groups: streams, size: size, eps: config.rmsNormEps,
            in: commandBuffer)
        try project(hyper.down, scratch.hyperNormed, scratch.down, downRows, streams * size,
                    commandBuffer)
        try encoder.qwen4HyperSquash(
            down: scratch.down, output: scratch.squashed, tokens: tokens, downRows: downRows,
            rank: rank, streams: streams, in: commandBuffer)
        try project(hyper.up, scratch.squashed, scratch.up, streams * size, rank, commandBuffer)
        try encoder.qwen4HyperMix(
            up: scratch.up, normed: scratch.hyperNormed, down: scratch.down, mixed: mixed,
            inject: inject, tokens: tokens, size: size, streams: streams, rank: rank,
            downRows: downRows, in: commandBuffer)
    }

    /// `h += x ⊗ inject`: a sublayer's output returned to every stream at that stream's weight.
    public func encodeInject(
        hidden: MTLBuffer, x: Span, inject: MTLBuffer, tokens: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        try encoder.qwen4HyperInject(
            hidden: hidden, x: x, inject: inject, tokens: tokens, size: config.hiddenSize,
            streams: extras.hyperStreams, in: commandBuffer)
    }

    /// The engram's GPU half: `h += gated + silu(conv(norm(gated)))`, from the rows `feed`
    /// left in the scratch.
    public func encodeEngram(
        layer: Int, hidden: MTLBuffer, tokens: Int, scratch: Scratch, project: Project,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        guard let weights = layers[layer].engram,
            let slot = extras.engramLayers.firstIndex(of: layer),
            let conv = engramConvState[layer]
        else { return }
        let size = config.hiddenSize
        let streams = extras.hyperStreams
        let wide = config.hyperDim
        let embed = extras.engramEmbedDim

        // Each engram layer's rows are their own block of the buffer; a projection reads from
        // offset zero, so a second layer would need its rows staged first.
        precondition(slot == 0, "more than one engram layer is not wired yet")
        try project(weights.keyProj, scratch.engramRows, scratch.engramRaw, wide, embed,
                    commandBuffer)
        try encoder.qwen4GroupRMSNorm(
            input: (scratch.engramRaw, 0), weight: weights.normKey,
            output: (scratch.engramKey, 0), tokens: tokens, groups: streams, size: size,
            eps: config.rmsNormEps, in: commandBuffer)
        try project(weights.valueProj, scratch.engramRows, scratch.engramValue, size, embed,
                    commandBuffer)
        try encoder.qwen4GroupRMSNorm(
            input: (hidden, 0), weight: weights.normQuery, output: (scratch.engramQuery, 0),
            tokens: tokens, groups: streams, size: size, eps: config.rmsNormEps,
            in: commandBuffer)
        try encoder.qwen4EngramGate(
            key: scratch.engramKey, query: scratch.engramQuery, value: scratch.engramValue,
            gated: scratch.engramGated, tokens: tokens, streams: streams, size: size,
            in: commandBuffer)
        try encoder.qwen4GroupRMSNorm(
            input: (scratch.engramGated, 0), weight: weights.normConv,
            output: (scratch.engramNormed, 0), tokens: tokens, groups: streams, size: size,
            eps: config.rmsNormEps, in: commandBuffer)
        try encoder.qwen4EngramConv(
            hidden: hidden, gated: scratch.engramGated, normed: scratch.engramNormed,
            weight: weights.conv, state: conv, tokens: tokens, channels: wide,
            kernel: extras.engramConvKernel, dilation: extras.ngramSize, in: commandBuffer)
    }

    /// The indexer for `tokens` queries starting at `firstPosition`, reading the attention's
    /// input `x`. Keeps the block keys current whatever the context, and returns a selection
    /// only once some query can see more blocks than its budget: below that every query
    /// attends to its whole past, which is the dense kernel's job.
    ///
    /// - Parameter rope: rotates `tokens` rows of `heads × dim` queries at `rotaryDim`, each
    ///   at its own position, from the attention's own tables.
    public func encodeIndexer(
        layer: Int, x: MTLBuffer, tokens: Int, firstPosition: Int, scratch: Scratch,
        project: Project,
        rope: (_ vector: MTLBuffer, _ heads: Int, _ headDim: Int, _ rotaryDim: Int,
               _ commandBuffer: MTLCommandBuffer) throws -> Void,
        in commandBuffer: MTLCommandBuffer
    ) throws -> Selection? {
        guard let weights = layers[layer].indexer, let state = indexerState[layer] else {
            return nil
        }
        let heads = extras.indexerHeads
        let dim = extras.indexerHeadDim
        let ratio = extras.indexerCompressRatio
        let topK = extras.indexerBlockTopK
        // The attention's own rotary width, applied to a narrower head (`nn.RoPE(64)` on 128).
        let rotary = config.rotaryDim
        let end = firstPosition + tokens

        try project(weights.qk, x, scratch.indexerQK, extras.indexerProjectionRows,
                    config.hiddenSize, commandBuffer)

        // Blocks that complete inside this chunk, pooled before the ring is overwritten.
        let firstBlock = firstPosition / ratio
        let lastBlock = end / ratio
        precondition(lastBlock <= maxBlocks, "indexer past its block capacity")
        try encoder.qwen4IndexerBlockKeys(
            qk: scratch.indexerQK, ring: state.ring, norm: weights.kNorm, blocks: state.blocks,
            heads: heads, dim: dim, ratio: ratio, rotaryDim: rotary,
            firstPosition: firstPosition, firstBlock: firstBlock,
            count: lastBlock - firstBlock, theta: Float(config.ropeTheta),
            eps: config.rmsNormEps,
            axes: (firstBlock..<lastBlock).map { axes[$0 * ratio] }, in: commandBuffer)
        try encoder.qwen4IndexerSplit(
            qk: scratch.indexerQK, query: scratch.indexerQuery, ring: state.ring,
            tokens: tokens, heads: heads, dim: dim, ratio: ratio, firstPosition: firstPosition,
            in: commandBuffer)

        guard lastBlock > topK else { return nil }

        try encoder.rmsNormHeads(
            vector: scratch.indexerQuery, scale: weights.qNorm.buffer,
            scaleOffset: weights.qNorm.offset, heads: tokens * heads, headDim: dim,
            eps: config.rmsNormEps, in: commandBuffer)
        try rope(scratch.indexerQuery, heads, dim, rotary, commandBuffer)
        try encoder.qwen4IndexerScores(
            query: scratch.indexerQuery, blocks: state.blocks, scores: scratch.scores,
            tokens: tokens, heads: heads, dim: dim, blockCount: lastBlock, stride: maxBlocks,
            firstPosition: firstPosition, ratio: ratio, in: commandBuffer)
        try encoder.qwen4IndexerSelect(
            scores: scratch.scores, positions: scratch.positions, counts: scratch.counts,
            tokens: tokens, stride: maxBlocks, topK: topK, ratio: ratio,
            maxPositions: listWidth, firstPosition: firstPosition, in: commandBuffer)
        return Selection(positions: scratch.positions, counts: scratch.counts, listWidth: listWidth)
    }

    /// The final mixer's single stream, into `scratch.mixed`, for the head.
    public func encodeFinalMix(
        hidden: MTLBuffer, tokens: Int, scratch: Scratch, project: Project,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        try encodeMix(
            finalMixer, hidden: hidden, mixed: (scratch.mixed, 0),
            inject: scratch.attentionInject, tokens: tokens, scratch: scratch,
            project: project, in: commandBuffer)
    }
}
