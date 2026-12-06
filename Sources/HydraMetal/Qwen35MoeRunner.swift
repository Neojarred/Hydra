import Foundation
import HydraCore
import HydraFormat
import Metal

/// Runs Qwen 3.5/3.6 MoE, one token at a time.
///
/// The third sibling of `ModelRunner` and `Gemma4ModelRunner`, and the one that differs most:
/// three layers in four have no key/value cache at all, and carry a fixed recurrent state
/// instead. `RecurrentStateCache` holds that state, `KVCache` holds histories for the other ten
/// layers and nothing for the thirty, and both are indexed by the layer's own number so no
/// caller translates between two numbering schemes.
///
/// Prefill goes through `QwenPrefillRunner`, layer-major and chunked, so a layer's experts are
/// read once a chunk instead of once a token. Token by token a prompt moves 540 MiB from SSD
/// for each of its tokens; grouped, a chunk reads at most the whole 16.9 GiB pool once.
public final class Qwen35MoeRunner: @unchecked Sendable {

    public let config: Qwen35MoeConfig
    public let context: MetalContext
    public let mapping: ModelMapping
    public let expertCache: ExpertSlotCache
    public let kvCache: KVCache
    /// The linear layers' whole memory. Fixed size, and it does not grow with the context.
    public let state: RecurrentStateCache

    private let encoder: ForwardEncoder
    private let layerRunner: QwenLayerRunner
    /// Qwen 4's hyper-connections, engram and indexer; nil for every other model (D-030).
    public let qwen4: Qwen4Stack?
    private let weights: Qwen35MoeWeights
    /// Resolved once, when the runner is built. A decoding step never looks up a tensor name.
    private let layerWeights: [QwenLayerRunner.LayerWeights]
    private let scratch: QwenLayerRunner.Scratch
    /// Built once, because prompt processing is where a conversation spends its visible time.
    private let prefillRunner: QwenPrefillRunner
    /// The experts of a verification's few tokens, a layer at a time (see `verify`).
    private let staging: ExpertStagingPool

    private let hidden: MTLBuffer
    private let normed: MTLBuffer
    private let logits: MTLBuffer
    private let cosTable: MTLBuffer
    private let sinTable: MTLBuffer
    /// An unreachable sink a head, this project's way of saying "no learned sink".
    private let sinks: MTLBuffer
    /// `1 / theta^(2i/headDim)` for the rotating pairs, zero for the rest.
    private let inverseFrequencies: [Double]

    /// The prefill chunk this runner was built with.
    ///
    /// Exposed because a test asserting that a run crosses a chunk boundary has no other way to
    /// know that it did. The parameter was accepted and dropped on the floor for a day, and the
    /// boundary test passed throughout: a single chunk and three chunks agree by construction,
    /// so a run that never crossed one looks exactly like a run that did.
    public var prefillChunkTokens: Int { prefillRunner.chunkTokens }

    /// Whether decoding guesses the next layer's experts and starts reading them early
    /// (D-029). On unless `HYDRA_NOPREFETCH` is set, which exists for paired measurement.
    /// The output is the same either way: the guess only decides when reads start.
    public var prefetches = ProcessInfo.processInfo.environment["HYDRA_NOPREFETCH"] == nil

    /// How many of the guess's experts, best first, are read early.
    public var prefetchDepth = ProcessInfo.processInfo.environment["HYDRA_PREFETCH_DEPTH"]
        .flatMap(Int.init) ?? 8

    /// How well those guesses matched the experts each layer then chose.
    public private(set) var predictionStatistics = ExpertPredictionStatistics()

    public func resetPredictionStatistics() { predictionStatistics = .init() }

    public private(set) var position = 0
    public private(set) var lastTimings = ModelRunner.Timings()

    /// Where the rotary position parts from the cache position, and from which position on.
    ///
    /// An image's tokens share a small square of position space, so after one the rotary
    /// position runs behind the cache's by the image's tokens less its side: 736 for a
    /// 768-token picture. The prompt's own text after the image was always placed right, by
    /// `Qwen35MRoPE.positionIDs`; what followed it, every decoded token and every later turn,
    /// used the cache position and so sat 736 positions further from the image than the model
    /// was trained to see. This is the reference's `rope_deltas`. One entry an image prompt, so
    /// a rewind past one drops it.
    private var ropeDeltas: [(from: Int, delta: Int)] = []
    private var ropeDelta: Int { ropeDeltas.last?.delta ?? 0 }

    /// Seconds the GPU actually spent executing the last token's command buffers.
    ///
    /// Wall time minus this is the CPU's share: encoding, `pread`, and waiting. The one
    /// measurement that says whether a kernel is slow or the GPU is simply idle.
    public private(set) var lastGPUSeconds = 0.0

    public enum RunnerError: Error, CustomStringConvertible {
        case contextExhausted(position: Int, capacity: Int)

        public var description: String {
            switch self {
            case let .contextExhausted(position, capacity):
                return "context exhausted: position \(position) of \(capacity)"
            }
        }
    }

    public init(
        config: Qwen35MoeConfig, context: MetalContext, mapping: ModelMapping,
        expertCache: ExpertSlotCache, contextLength: Int,
        prefillChunk: Int = QwenPrefillRunner.chunk
    ) throws {
        self.config = config
        self.context = context
        self.mapping = mapping
        self.expertCache = expertCache
        self.encoder = ForwardEncoder(context: context)
        self.kvCache = try KVCache(
            model: config, contextLength: contextLength, device: context.device)
        self.state = try RecurrentStateCache(
            model: config,
            geometry: RecurrentGeometry(
                valueHeads: config.linearValueHeads, keyHeads: config.linearKeyHeads,
                keyDim: config.linearKeyHeadDim, valueDim: config.linearValueHeadDim,
                convDim: config.linearConvDim, convKernel: config.linearConvKernel),
            device: context.device)
        var layerRunner = QwenLayerRunner(
            config: config, encoder: ForwardEncoder(context: context), context: context)
        self.scratch = try QwenLayerRunner.Scratch(config: config, device: context.device)

        let source = Qwen35MoeWeights(config: config, mapping: mapping)
        self.weights = source
        if config.qwen4 != nil {
            let stack = try Qwen4Stack(
                config: config, weights: source,
                engram: mapping.root.appending(path: "engram.bin"),
                contextLength: contextLength, state: state,
                encoder: ForwardEncoder(context: context), device: context.device)
            layerRunner.qwen4 = stack
            self.qwen4 = stack
        } else {
            self.qwen4 = nil
        }
        self.layerRunner = layerRunner
        self.layerWeights = try (0..<config.layerCount).map {
            try source.layerWeights(layer: $0)
        }

        func make(_ floats: Int, _ name: String) throws -> MTLBuffer {
            guard let buffer = context.device.makeBuffer(
                length: max(floats, 1) * 4, options: .storageModeShared)
            else { throw ModelRunner.RunnerError.allocationFailed(name) }
            return buffer
        }
        self.prefillRunner = try QwenPrefillRunner(
            config: config, encoder: encoder, weights: source, layerWeights: layerWeights,
            device: context.device, chunkTokens: prefillChunk, qwen4: qwen4)
        self.staging = ExpertStagingPool(
            root: mapping.root, slotBytes: config.expertSlotBytes, device: context.device)
        // Four streams for Qwen 4, one for everything else.
        self.hidden = try make(config.hyperDim, "qwen.hidden")
        self.normed = try make(config.hiddenSize, "qwen.normed")
        self.logits = try make(config.vocabSize, "qwen.logits")
        self.cosTable = try make(config.headDim / 2, "qwen.cos")
        self.sinTable = try make(config.headDim / 2, "qwen.sin")

        // BF16, because the attention kernel reads its sinks as BF16. Unreachably low, so the
        // running maximum a sink seeds never wins and no probability mass lands on it.
        let sinkBits = [UInt16](
            repeating: BF16.fromFloat(-1e30), count: max(config.attentionHeadCount, 1))
        guard let sinks = sinkBits.withUnsafeBytes({
            context.device.makeBuffer(
                bytes: $0.baseAddress!, length: max($0.count, 4), options: .storageModeShared)
        }) else { throw ModelRunner.RunnerError.allocationFailed("qwen.sinks") }
        self.sinks = sinks

        // Partial rotary: only the first `rotaryDim` components of a head turn, paired `i`
        // with `i + rotaryDim / 2`, at frequencies spread over `rotaryDim` (D-030). The table
        // keeps `headDim / 2` entries so its stride is the same whatever the fraction; the
        // kernel reads the first `rotaryDim / 2`.
        let rotatingPairs = config.rotaryDim / 2
        self.inverseFrequencies = (0..<(config.headDim / 2)).map { index in
            index < rotatingPairs
                ? 1.0 / pow(config.ropeTheta, Double(2 * index) / Double(config.rotaryDim))
                : 0
        }
    }

    public var reservedBytes: Int {
        expertCache.reservedBytes + kvCache.byteCount + state.byteCount
            + logits.length + hidden.length + normed.length + prefillRunner.byteCount
            + (qwen4?.byteCount ?? 0) + staging.byteCount
    }

    // MARK: - State

    public func reset() {
        deferred = nil
        position = 0
        ropeDeltas.removeAll()
        kvCache.reset()
        state.reset()
        qwen4?.reset()
        drafter?.reset()
        expertCache.resetStatistics()
    }

    public var canRewind: Bool { kvCache.canRewind && state.canRewind(to: position) }

    /// Both memories have to agree, and the recurrent one is the stricter.
    ///
    /// A KV cache can be truncated to any position it still holds. A decayed running sum cannot
    /// be un-summed, so the recurrent state can only return to a position it checkpointed. The
    /// conjunction is not a conservative guess: rewinding one and not the other would answer
    /// from an attention history and a recurrent state describing different prefixes.
    public func canRewind(to tokens: Int) -> Bool {
        tokens <= position && kvCache.canRewind(to: tokens) && state.canRewind(to: tokens)
    }

    public func rewind(to tokens: Int) {
        deferred = nil
        guard canRewind(to: tokens) else { return }
        kvCache.rewind(to: tokens)
        // Not `try?`. `canRewind` has just said this position is reachable, so a throw here is
        // the two answers disagreeing, and swallowing it would leave the attention history and
        // the recurrent state describing different prefixes.
        do { try state.rewind(to: tokens) } catch {
            preconditionFailure("the recurrent state refused a position canRewind allowed: \(error)")
        }
        qwen4?.rewind(to: tokens)
        ropeDeltas.removeAll { $0.from > tokens }
        if tokens != position { drafter?.rewind(mainPosition: tokens) }
        position = tokens
    }

    /// The nearest checkpointed position at or below the candidate.
    ///
    /// This is where the conversation's turn boundaries pay for themselves. `prefill` takes a
    /// checkpoint when it finishes, so a follow-up question resumes from the end of the previous
    /// turn's prompt and reprocesses only that turn's answer, rather than the whole history
    /// because the common prefix fell two tokens past the checkpoint.
    public func reusablePrefix(atMost tokens: Int) -> Int {
        guard tokens > 0 else { return 0 }
        if canRewind(to: tokens) { return tokens }
        guard let restorable = state.restorablePosition(atOrBelow: tokens), restorable > 0,
            kvCache.canRewind(to: restorable)
        else { return 0 }
        return restorable
    }

    // MARK: - Forward

    private func commandBuffer() throws -> MTLCommandBuffer {
        guard let buffer = context.commandQueue.makeCommandBuffer() else {
            throw ModelRunner.RunnerError.allocationFailed("command buffer")
        }
        return buffer
    }

    /// The rotary tables at one position. One table for the whole model: unlike Gemma, every
    /// attending layer here shares a single theta and a single rotating fraction.
    private func writeRopeTables(position: Int) {
        writeRopeTables(t: position, h: position, w: position)
    }

    /// The rotary tables at one **three-axis** position.
    ///
    /// Qwen's rotary is multimodal: each frequency turns with the token's time, row or column
    /// according to `Qwen35MRoPE.axis`, and a text token simply has all three equal, which makes
    /// this identical to ordinary RoPE token for token. That equivalence is the reason this can
    /// replace the scalar version outright rather than sitting beside it behind a flag, and it
    /// is asserted rather than assumed: `textPositionsAreOrdinaryRoPE` below, and the whole Qwen
    /// suite, which would fail on any drift in the text path.
    ///
    /// The axis is chosen over every pair, including the three quarters that `partial_rotary_
    /// factor` leaves at zero frequency. Those give an angle of zero whichever position is
    /// selected, so the choice is free there and the loop needs no branch.
    private func writeRopeTables(t: Int, h: Int, w: Int) {
        let pairs = config.headDim / 2
        let cos = cosTable.contents().bindMemory(to: Float.self, capacity: pairs)
        let sin = sinTable.contents().bindMemory(to: Float.self, capacity: pairs)
        for i in 0..<pairs {
            let angle = Qwen35MRoPE.angle(
                frequency: i, inverseFrequency: inverseFrequencies[i], t: t, h: h, w: w)
            cos[i] = Float(Foundation.cos(angle))
            sin[i] = Float(Foundation.sin(angle))
        }
    }

    @discardableResult
    public func forward(
        token: Int, needsLogits: Bool = true
    ) throws -> UnsafeBufferPointer<Float> {
        // A token held back by `step` is dropped by anything else that moves the model on.
        deferred = nil
        let result = try advance(token: token, row: nil, needsLogits: needsLogits)
        drafter?.observe(token: token, hidden: hiddenState)
        return result
    }

    /// One token whose input row is given whole, Qwen 4's four streams: the drafter's way in.
    @discardableResult
    public func forward(
        row: UnsafeBufferPointer<Float>, token: Int, needsLogits: Bool = true
    ) throws -> UnsafeBufferPointer<Float> {
        precondition(row.count == config.hyperDim)
        return try advance(token: token, row: row, needsLogits: needsLogits)
    }

    /// The last position's final hidden state, before the head: all four streams for Qwen 4.
    public var hiddenState: UnsafeBufferPointer<Float> {
        UnsafeBufferPointer(
            start: hidden.contents().bindMemory(to: Float.self, capacity: config.hyperDim),
            count: config.hyperDim)
    }

    /// The head a drafter shares with its model, used in place of this runner's own.
    public var borrowedHead: ForwardEncoder.ProjectionSource?

    /// This model's head, for a drafter to borrow.
    public func headSource() throws -> ForwardEncoder.ProjectionSource { try weights.head() }

    /// One row of this model's embedding table, for a drafter, which has none of its own.
    public func readEmbedding(token: Int, into row: UnsafeMutableBufferPointer<Float>) {
        weights.readEmbedding(token: token, into: row)
    }

    /// The drafter's fusion weights, when this runner is one.
    public func fusionWeights() throws -> Qwen35MoeWeights.Fusion { try weights.fusion() }

    /// Processes whole input rows, `[count][hyperDim]`, a drafter's fused inputs. One row goes
    /// through `forward`; more go through the prefill's batched pass, a few at a time with
    /// their experts staged. Leaves the last row's state as the runner's hidden state, and
    /// returns its logits if asked.
    @discardableResult
    public func absorb(
        rows: UnsafeBufferPointer<Float>, tokens: [Int], needsLogits: Bool
    ) throws -> UnsafeBufferPointer<Float> {
        let wide = config.hyperDim
        precondition(rows.count == tokens.count * wide && !tokens.isEmpty)
        deferred = nil
        if tokens.count == 1 {
            return try forward(row: rows, token: tokens[0], needsLogits: needsLogits)
        }
        guard position + tokens.count <= kvCache.contextLength else {
            throw RunnerError.contextExhausted(
                position: position + tokens.count, capacity: kvCache.contextLength)
        }
        var timings = ModelRunner.Timings()
        var offset = 0
        var lastChunk = 0
        while offset < tokens.count {
            let end = min(offset + prefillRunner.chunkTokens, tokens.count)
            let slice = Array(tokens[offset..<end])
            let base = offset
            try prefillRunner.run(
                tokenCount: slice.count, firstPosition: position,
                embeddings: { index, row in
                    row.update(fromContentsOf: UnsafeBufferPointer(
                        rebasing: rows[((base + index) * wide)..<((base + index + 1) * wide)]))
                },
                kvCache: kvCache, state: state, expertCache: expertCache,
                inverseFrequencies: inverseFrequencies,
                ids: slice, staging: slice.count <= 8 ? staging : nil, wholeRows: true,
                commandBuffer: commandBuffer, timings: &timings)
            for _ in slice { try kvCache.advance() }
            state.advance(by: slice.count)
            position += slice.count
            lastChunk = slice.count
            offset = end
        }
        let head = try commandBuffer()
        try prefillRunner.copyLastRow(tokenCount: lastChunk, into: hidden, in: head)
        if needsLogits { try encodeHead(in: head) }
        context.commit(head)
        try context.wait(head)
        lastTimings = timings
        guard needsLogits else { return UnsafeBufferPointer(start: nil, count: 0) }
        return UnsafeBufferPointer(
            start: logits.contents().bindMemory(to: Float.self, capacity: config.vocabSize),
            count: config.vocabSize)
    }

    /// Starts `tokens` steps that `endDraft` takes back: a drafter's own guesses, which only
    /// the model's verification can make permanent. At most one indexer block.
    public func beginDraft(tokens: Int) {
        precondition(draftOrigin == nil && state.speculation == nil)
        draftOrigin = position
        qwen4?.beginSpeculation(tokens: tokens)
    }

    public func endDraft() {
        guard let origin = draftOrigin else { return }
        draftOrigin = nil
        if let qwen4 { qwen4.settle(accepted: 0, scratch: qwen4.decodeScratch) }
        kvCache.rewind(to: origin)
        state.retract(to: origin)
        position = origin
    }

    private var draftOrigin: Int?

    /// Qwen 4's multi-token prediction layer, which `step` asks for guesses (D-030).
    public var drafter: Qwen4Drafter?

    private func advance(
        token: Int, row input: UnsafeBufferPointer<Float>?, needsLogits: Bool
    ) throws -> UnsafeBufferPointer<Float> {
        guard position < kvCache.contextLength else {
            throw RunnerError.contextExhausted(
                position: position, capacity: kvCache.contextLength)
        }
        var timings = ModelRunner.Timings()

        // The embedding, read straight in. **No scale**: Gemma multiplies by `sqrt(hidden)`
        // and this model does not, and applying it here would inflate every activation by 45.
        let row = UnsafeMutableBufferPointer(
            start: hidden.contents().bindMemory(to: Float.self, capacity: config.hyperDim),
            count: config.hiddenSize)
        if let input {
            UnsafeMutableBufferPointer(start: row.baseAddress, count: config.hyperDim)
                .update(fromContentsOf: input)
        } else {
            weights.readEmbedding(token: token, into: row)
        }
        let rotary = position + ropeDelta
        if let qwen4 {
            // Four equal streams to start, and this token's n-gram rows for the engram.
            if input == nil { qwen4.tile(hidden: hidden, rows: 1) }
            let p = UInt32(rotary)
            qwen4.feed([token], axes: [SIMD4(p, p, p, 0)], scratch: qwen4.decodeScratch)
        }

        writeRopeTables(position: rotary)

        // One command buffer a layer instead of two.
        //
        // Only one of the two waits earns its place: the router picks the experts and the CPU
        // cannot `pread` them until it has read that choice back. The second was never
        // synchronizing anything the GPU needed. Layer N's experts and layer N+1's mixer are
        // sequentially dependent, but nothing between them requires the CPU, so they belong in
        // one buffer, where the shared serial encoder already orders them and makes the
        // mixture's writes visible to the mixer that reads them.
        //
        // Measured at 44 % GPU-busy before this, which is what says the round trips are the
        // cost rather than the kernels (M-053). Gemma took the same step for a measured +8 %
        // (M-042).
        var gpuSeconds = 0.0
        var pending: MTLCommandBuffer? = nil
        var pinnedLayer: Int? = nil
        // The guess made at the previous layer for this one, kept to be scored.
        var predicted: [Int]? = nil

        /// The weights of layer `index`'s router when the next layer routes and prefetching is
        /// on, which is what tells `encodeMixerAndRouter` to guess at its experts.
        func nextRouter(after index: Int) -> QwenMixtureBlock.Weights? {
            guard prefetches, index + 1 < config.layerCount,
                case .mixture(let next) = layerWeights[index + 1].feedForward
            else { return nil }
            return next
        }

        for layer in 0..<config.layerCount {
            var start = Date()
            let buffer: MTLCommandBuffer
            if let merged = pending {
                buffer = merged
                pending = nil
            } else {
                buffer = try commandBuffer()
                try layerRunner.encodeMixerAndRouter(
                    layer, hidden: hidden, weights: layerWeights[layer], scratch: scratch,
                    kvCache: kvCache, state: state, position: position,
                    cos: cosTable, sin: sinTable, sinks: sinks,
                    predicting: nextRouter(after: layer), in: buffer)
            }

            // A dense layer is complete once encoded: there is no choice for the CPU to read
            // and nothing to fetch, so the next layer joins the same buffer and no wait is paid.
            if !layerWeights[layer].routes {
                if layer + 1 < config.layerCount {
                    try layerRunner.encodeMixerAndRouter(
                        layer + 1, hidden: hidden, weights: layerWeights[layer + 1],
                        scratch: scratch, kvCache: kvCache, state: state, position: position,
                        cos: cosTable, sin: sinTable, sinks: sinks,
                        predicting: nextRouter(after: layer + 1), in: buffer)
                    pending = buffer
                } else {
                    context.commit(buffer)
                    try context.wait(buffer)
                    gpuSeconds += buffer.gpuEndTime - buffer.gpuStartTime
                }
                timings.attentionAndRouter += Date().timeIntervalSince(start)
                continue
            }
            context.commit(buffer)
            try context.wait(buffer)
            gpuSeconds += buffer.gpuEndTime - buffer.gpuStartTime
            timings.attentionAndRouter += Date().timeIntervalSince(start)

            // The previous layer's experts finished inside the buffer just waited on.
            if let pinned = pinnedLayer {
                expertCache.release(layer: pinned)
                pinnedLayer = nil
            }

            // The only unavoidable synchronization: the CPU must know which experts were
            // chosen before it can read them.
            let selected = layerRunner.selectedExperts(scratch)

            // The next layer's reads start now, beside this layer's, and carry on while the
            // GPU runs this layer's experts and the next layer's mixer (D-029).
            if let guess = predicted {
                predictionStatistics.score(predicted: guess, actual: selected)
            }
            predicted = nil
            if nextRouter(after: layer) != nil {
                let guess = layerRunner.predictedExperts(scratch)
                expertCache.prefetch(layer: layer + 1, experts: Array(guess.prefix(prefetchDepth)))
                predicted = guess
            }

            start = Date()
            try expertCache.load(layer: layer, experts: selected)
            timings.expertIO += Date().timeIntervalSince(start)

            start = Date()
            let next = try commandBuffer()
            let experts = try selected.map { expert -> QwenMixtureBlock.Expert in
                let (blob, offset) = try expertCache.expert(
                    layer: layer, expert: expert, pin: true)
                return weights.expert(blob: blob, offset: offset)
            }
            try layerRunner.encodeExperts(
                experts, hidden: hidden, scratch: scratch, in: next)
            pinnedLayer = layer

            if layer + 1 < config.layerCount {
                try layerRunner.encodeMixerAndRouter(
                    layer + 1, hidden: hidden, weights: layerWeights[layer + 1],
                    scratch: scratch, kvCache: kvCache, state: state, position: position,
                    cos: cosTable, sin: sinTable, sinks: sinks,
                    predicting: nextRouter(after: layer + 1), in: next)
                pending = next
            } else {
                context.commit(next)
                try context.wait(next)
                gpuSeconds += next.gpuEndTime - next.gpuStartTime
                expertCache.release(layer: layer)
                pinnedLayer = nil
            }
            timings.mixture += Date().timeIntervalSince(start)
        }

        // Both memories advance. `KVCache.advance` skips the recurrent layers itself, and the
        // recurrent cache carries only a position: its state was already advanced in place by
        // each layer's delta-rule step.
        try kvCache.advance()
        state.advance(by: 1)
        position += 1

        guard needsLogits else {
            lastTimings = timings
            return UnsafeBufferPointer(start: nil, count: 0)
        }

        let start = Date()
        let head = try commandBuffer()
        try encodeHead(in: head)
        context.commit(head)
        try context.wait(head)
        gpuSeconds += head.gpuEndTime - head.gpuStartTime
        timings.head = Date().timeIntervalSince(start)

        lastTimings = timings
        lastGPUSeconds = gpuSeconds
        return UnsafeBufferPointer(
            start: logits.contents().bindMemory(to: Float.self, capacity: config.vocabSize),
            count: config.vocabSize)
    }

    /// The final norm and the untied head. **No softcap**: Gemma caps its logits and this model
    /// does not, and a cap applied here would flatten the distribution at every position.
    private func encodeHead(in commandBuffer: MTLCommandBuffer) throws {
        // Qwen 4 has no final norm: the final mixer folds the four streams into one, and the
        // head reads that (D-030).
        if let qwen4 {
            try qwen4.encodeFinalMix(
                hidden: hidden, tokens: 1, scratch: qwen4.decodeScratch,
                project: { [encoder] source, input, output, rows, cols, buffer in
                    try encoder.encodeProjection(
                        source, input: input, inputOffset: 0, output: output, outputOffset: 0,
                        rows: rows, cols: cols, in: buffer)
                }, in: commandBuffer)
            try encoder.encodeProjection(
                try borrowedHead ?? weights.head(),
                input: qwen4.decodeScratch.mixed, inputOffset: 0, output: logits, outputOffset: 0,
                rows: config.vocabSize, cols: config.hiddenSize, in: commandBuffer)
            return
        }
        let finalNorm = try weights.finalNorm()
        try encoder.rmsNorm(
            input: hidden, scale: finalNorm.buffer, scaleOffset: finalNorm.offset,
            output: normed, size: config.hiddenSize, eps: config.rmsNormEps,
            in: commandBuffer)
        try encoder.encodeProjection(
            try weights.head(),
            input: normed, inputOffset: 0, output: logits, outputOffset: 0,
            rows: config.vocabSize, cols: config.hiddenSize, in: commandBuffer)
    }

    /// Processes a prompt, chunked and layer-major, and checkpoints the state at the end.
    ///
    /// The checkpoint is what makes the next turn reusable: without one the recurrent state can
    /// never go back, and a follow-up question reprocesses the whole conversation.
    ///
    /// A single token still goes through `forward`. There is nothing to group, and the chunk
    /// buffers would be staged for one row.
    @discardableResult
    public func prefill(tokens: [Int]) throws -> UnsafeBufferPointer<Float> {
        deferred = nil
        guard tokens.count > 1 else {
            if tokens.isEmpty { return UnsafeBufferPointer(start: nil, count: 0) }
            let result = try forward(token: tokens[0])
            state.checkpoint()
            drafter?.remember(position: position)
            return result
        }
        guard position + tokens.count <= kvCache.contextLength else {
            throw RunnerError.contextExhausted(
                position: position + tokens.count, capacity: kvCache.contextLength)
        }

        var timings = ModelRunner.Timings()
        var gpuSeconds = 0.0
        var offset = 0
        var lastChunk = 0
        while offset < tokens.count {
            let end = min(offset + prefillRunner.chunkTokens, tokens.count)
            let slice = Array(tokens[offset..<end])

            try prefillRunner.run(
                tokenCount: slice.count, firstPosition: position,
                embeddings: { [self] index, row in
                    weights.readEmbedding(token: slice[index], into: row)
                },
                kvCache: kvCache, state: state, expertCache: expertCache,
                inverseFrequencies: inverseFrequencies,
                axisPositions: ropeDelta == 0 ? nil : slice.indices.map {
                    let p = position + ropeDelta + $0
                    return (t: p, h: p, w: p)
                },
                ids: slice,
                commandBuffer: commandBuffer, timings: &timings)

            gpuSeconds += prefillRunner.lastGPUSeconds
            for _ in slice { try kvCache.advance() }
            state.advance(by: slice.count)
            position += slice.count
            lastChunk = slice.count
            offset = end
            try drafter?.observe(tokens: slice, rows: prefillRunner.hiddenRow)
        }

        // The head reads the last token's state, which the chunk left in the batch buffer.
        let start = Date()
        let head = try commandBuffer()
        try prefillRunner.copyLastRow(tokenCount: lastChunk, into: hidden, in: head)
        try encodeHead(in: head)
        context.commit(head)
        try context.wait(head)
        timings.head = Date().timeIntervalSince(start)

        state.checkpoint()
        drafter?.remember(position: position)
        lastTimings = timings
        lastGPUSeconds = gpuSeconds
        return UnsafeBufferPointer(
            start: logits.contents().bindMemory(to: Float.self, capacity: config.vocabSize),
            count: config.vocabSize)
    }

    // MARK: - Multimodal prefill

    /// A run of the prompt: tokens, or one image already through the vision tower.
    public enum PromptElement: Sendable {
        case text([Int])
        /// `embeddings` is `[tokenCount][hiddenSize]`, flattened, straight from
        /// `VisionTower.forward`. The grid is the **merged** one, so its product is the token
        /// count, and it is what decides the three rotary positions of each of those tokens.
        case image(embeddings: [Float], frames: Int, height: Int, width: Int)

        public var tokenCount: Int {
            switch self {
            case .text(let tokens): return tokens.count
            case let .image(_, frames, height, width): return frames * height * width
            }
        }
    }

    /// Prefills a prompt that may contain images.
    ///
    /// Two things differ from the text path and nothing else does.
    ///
    /// An image's tokens take their hidden state **from the tower** instead of from the
    /// embedding table. The chunked prefill already took an `embeddings` closure per token, so
    /// this is a different closure rather than a different pipeline; the whole of the mixture,
    /// the recurrence and the attention are untouched and cannot tell the difference.
    ///
    /// And the rotary reads three positions a token rather than one, from `Qwen35MRoPE`, where
    /// an image's tokens share a small square of position space. The cache slots and the causal
    /// mask stay linear, because those are about storage and order.
    ///
    /// A prompt of nothing but text produces exactly what `prefill(tokens:)` produces, which is
    /// asserted rather than assumed.
    @discardableResult
    public func prefill(elements: [PromptElement]) throws -> UnsafeBufferPointer<Float> {
        deferred = nil
        // Nothing to splice: take the path every existing test already covers.
        if elements.allSatisfy({ if case .text = $0 { return true } else { return false } }) {
            var tokens: [Int] = []
            for element in elements { if case .text(let ids) = element { tokens += ids } }
            return try prefill(tokens: tokens)
        }

        let total = elements.reduce(0) { $0 + $1.tokenCount }
        guard total > 0 else { return UnsafeBufferPointer(start: nil, count: 0) }
        guard position + total <= kvCache.contextLength else {
            throw RunnerError.contextExhausted(
                position: position + total, capacity: kvCache.contextLength)
        }

        // Flatten to a per-token source, so a chunk boundary can fall anywhere, including in
        // the middle of an image. That happens constantly: an image is a thousand tokens and a
        // chunk is 512.
        enum Source { case token(Int); case embedded(element: Int, row: Int) }
        var sources: [Source] = []
        var segments: [Qwen35MRoPE.Segment] = []
        sources.reserveCapacity(total)
        for (index, element) in elements.enumerated() {
            switch element {
            case .text(let ids):
                sources += ids.map { Source.token($0) }
                segments.append(.text(count: ids.count))
            case let .image(_, frames, height, width):
                sources += (0..<(frames * height * width)).map {
                    Source.embedded(element: index, row: $0)
                }
                segments.append(.image(frames: frames, height: height, width: width))
            }
        }

        // The three position axes, offset by whatever is already in the cache.
        let ids = Qwen35MRoPE.positionIDs(for: segments)
        let base = position + ropeDelta
        let axes = (0..<total).map {
            (t: base + ids.t[$0], h: base + ids.h[$0], w: base + ids.w[$0])
        }

        var timings = ModelRunner.Timings()
        var gpuSeconds = 0.0
        var offset = 0
        var lastChunk = 0
        let hiddenSize = config.hiddenSize

        while offset < total {
            let end = min(offset + prefillRunner.chunkTokens, total)
            let slice = Array(sources[offset..<end])

            try prefillRunner.run(
                tokenCount: slice.count, firstPosition: position,
                embeddings: { [self] index, row in
                    switch slice[index] {
                    case .token(let id):
                        weights.readEmbedding(token: id, into: row)
                    case let .embedded(element, source):
                        guard case let .image(values, _, _, _) = elements[element] else { return }
                        let base = source * hiddenSize
                        for i in 0..<hiddenSize { row[i] = values[base + i] }
                    }
                },
                kvCache: kvCache, state: state, expertCache: expertCache,
                inverseFrequencies: inverseFrequencies,
                axisPositions: Array(axes[offset..<end]),
                ids: slice.map { source -> Int in
                    switch source {
                    case .token(let id): return id
                    // The engram hashes an image's tokens as the placeholder they replaced.
                    case .embedded: return Qwen35VisionConfig.a3b.imageTokenID
                    }
                },
                commandBuffer: commandBuffer, timings: &timings)

            gpuSeconds += prefillRunner.lastGPUSeconds
            for _ in slice { try kvCache.advance() }
            state.advance(by: slice.count)
            position += slice.count
            lastChunk = slice.count
            offset = end
            try drafter?.observe(
                tokens: slice.map { source -> Int in
                    switch source {
                    case .token(let id): return id
                    case .embedded: return Qwen35VisionConfig.a3b.imageTokenID
                    }
                },
                rows: prefillRunner.hiddenRow)
        }

        // Text after this prompt continues from its furthest rotary position, not from the
        // cache position (see `ropeDeltas`).
        let furthest = axes.reduce(0) { max($0, max($1.t, max($1.h, $1.w))) }
        let delta = furthest + 1 - position
        if delta != ropeDelta { ropeDeltas.append((from: position, delta: delta)) }

        let start = Date()
        let head = try commandBuffer()
        try prefillRunner.copyLastRow(tokenCount: lastChunk, into: hidden, in: head)
        try encodeHead(in: head)
        context.commit(head)
        try context.wait(head)
        timings.head = Date().timeIntervalSince(start)

        state.checkpoint()
        drafter?.remember(position: position)
        lastTimings = timings
        lastGPUSeconds = gpuSeconds
        return UnsafeBufferPointer(
            start: logits.contents().bindMemory(to: Float.self, capacity: config.vocabSize),
            count: config.vocabSize)
    }

    // MARK: - Sampling

    private var sampler = TokenSampler()

    public func sample(
        from distribution: UnsafeBufferPointer<Float>, using sampling: ModelRunner.Sampling
    ) -> Int {
        sampler.sample(from: distribution, using: sampling)
    }

    public func resetSampling() { sampler.reset() }

    public func beginGeneration() { sampler.beginGeneration() }

    public func greedyToken(from distribution: UnsafeBufferPointer<Float>) -> Int {
        TokenSampler.greedyToken(from: distribution)
    }

    // MARK: - Verification

    private var batchLogits: MTLBuffer?

    /// Processes `tokens` in one batched pass and returns the logits of **every** position.
    ///
    /// Row `i` predicts the token that follows `tokens[i]`. The pass is the prefill's, so the
    /// resident weights and the head are read once for the batch and an expert chosen by
    /// several of its tokens is read once. The caller rewinds what it does not accept, which
    /// for the recurrent layers takes `beginSpeculation` first (see `step`).
    public func verify(tokens: [Int]) throws -> [UnsafeBufferPointer<Float>] {
        precondition(!tokens.isEmpty, "nothing to verify")
        precondition(tokens.count <= prefillRunner.chunkTokens, "batch too large")
        guard position + tokens.count <= kvCache.contextLength else {
            throw RunnerError.contextExhausted(
                position: position + tokens.count, capacity: kvCache.contextLength)
        }
        let count = tokens.count
        let bytes = count * config.vocabSize * MemoryLayout<Float>.size
        if batchLogits == nil || batchLogits!.length < bytes {
            guard let buffer = context.device.makeBuffer(
                length: bytes, options: .storageModeShared)
            else { throw ModelRunner.RunnerError.allocationFailed("batchLogits") }
            batchLogits = buffer
        }
        guard let output = batchLogits else {
            throw ModelRunner.RunnerError.allocationFailed("batchLogits")
        }

        var timings = ModelRunner.Timings()
        try prefillRunner.run(
            tokenCount: count, firstPosition: position,
            embeddings: { [self] index, row in
                weights.readEmbedding(token: tokens[index], into: row)
            },
            kvCache: kvCache, state: state, expertCache: expertCache,
            inverseFrequencies: inverseFrequencies,
            axisPositions: ropeDelta == 0 ? nil : tokens.indices.map {
                let p = position + ropeDelta + $0
                return (t: p, h: p, w: p)
            },
            ids: tokens, staging: staging,
            commandBuffer: commandBuffer, timings: &timings)
        var gpuSeconds = prefillRunner.lastGPUSeconds
        for _ in tokens { try kvCache.advance() }
        state.advance(by: count)
        position += count

        let start = Date()
        let head = try commandBuffer()
        try prefillRunner.encodeHead(
            tokenCount: count, head: try borrowedHead ?? weights.head(),
            finalNorm: qwen4 == nil ? try weights.finalNorm() : nil, into: output, in: head)
        // The last row stays the runner's hidden state, as after any other step.
        try prefillRunner.copyLastRow(tokenCount: count, into: hidden, in: head)
        context.commit(head)
        try context.wait(head)
        gpuSeconds += head.gpuEndTime - head.gpuStartTime
        timings.head = Date().timeIntervalSince(start)
        lastTimings = timings
        lastGPUSeconds = gpuSeconds

        let base = output.contents().bindMemory(to: Float.self, capacity: count * config.vocabSize)
        return (0..<count).map {
            UnsafeBufferPointer(
                start: base.advanced(by: $0 * config.vocabSize), count: config.vocabSize)
        }
    }

    /// The tokens a verification may cover and still be cut after any of them: one block of
    /// Qwen 4's indexer, whose ring a wider pass would overwrite twice.
    public static let speculationLimit = 4

    /// Verifies `tokens` so that the pass can then be cut after any of them with `settle`.
    public func verifySpeculatively(tokens: [Int]) throws -> [UnsafeBufferPointer<Float>] {
        precondition(tokens.count <= Self.speculationLimit)
        try state.beginSpeculation(tokens: tokens.count)
        qwen4?.beginSpeculation(tokens: tokens.count)
        speculationOrigin = position
        speculationTokens = tokens
        do {
            return try verify(tokens: tokens)
        } catch {
            // Half a pass leaves nothing to keep: the caller resets.
            state.abandonSpeculation()
            speculationOrigin = nil
            throw error
        }
    }

    /// Keeps the first `accepted` tokens of the verification in flight.
    ///
    /// The attention history is truncated, the recurrent layers are restored from the pass's
    /// own per-token snapshots, and Qwen 4's engram history and indexer ring are repaired.
    /// The result is the state ordinary decoding of those tokens would have left, which
    /// `QwenSpeculationTests` asserts.
    public func settle(accepted: Int) {
        guard let origin = speculationOrigin else { return }
        speculationOrigin = nil
        state.settle(accepted: accepted)
        prefillRunner.settleQwen4(accepted: accepted)
        kvCache.rewind(to: origin + accepted)
        position = origin + accepted
        try? drafter?.observe(
            tokens: Array(speculationTokens.prefix(accepted)), rows: prefillRunner.hiddenRow)
    }

    private var speculationOrigin: Int?
    private var speculationTokens: [Int] = []

    /// A token already drawn and not yet read by the model, and the one-hot distribution
    /// `step` returned in its place.
    ///
    /// When a verification rejects a guess, the token drawn at that position is correct, but
    /// the model has not read it, and reading it alone is a whole decoding step. Instead `step`
    /// returns it as a distribution that can only produce it, and the next `step` recognizes
    /// that buffer and puts the token at the head of its own verification. Each emitted token
    /// is still drawn exactly once, in order, which is what keeps the output identical to
    /// ordinary decoding.
    private var deferred: Int?
    private lazy var deferredLogits: MTLBuffer? = context.device.makeBuffer(
        length: config.vocabSize * MemoryLayout<Float>.size, options: .storageModeShared)

    private func oneHot(_ token: Int) -> UnsafeBufferPointer<Float> {
        guard let buffer = deferredLogits else { preconditionFailure("no one-hot buffer") }
        let values = buffer.contents().bindMemory(to: Float.self, capacity: config.vocabSize)
        for i in 0..<config.vocabSize { values[i] = -1e30 }
        values[token] = 0
        return UnsafeBufferPointer(start: values, count: config.vocabSize)
    }

    /// How speculation has gone since the last reset of the counters.
    public struct SpeculationStatistics: Sendable {
        public var steps = 0
        public var verifications = 0
        public var guessed = 0
        public var accepted = 0
        public var verifySeconds = 0.0
        public var draftSeconds = 0.0
        public var acceptance: Double { guessed == 0 ? 0 : Double(accepted) / Double(guessed) }
    }
    public private(set) var speculationStatistics = SpeculationStatistics()
    public func resetSpeculationStatistics() { speculationStatistics = .init() }

    /// Tokens verified a step, at most: the drawn token and the guesses after it.
    ///
    /// Three with the prediction layer, whose guesses are each less likely right than the one
    /// before (84 % for the first) while each verified token costs its experts' reads:
    /// measured on one prompt after M-081, 10.75 tok/s at three, 8.7 to 9.6 at four, 9.7
    /// without speculation (D-030). Four with n-gram guesses, which come in long runs of
    /// repeated text or not at all. `HYDRA_SPEC_WIDTH` overrides both.
    public var speculationWidth: Int {
        get {
            widthOverride ?? Self.environmentWidth
                ?? (drafter == nil ? Self.speculationLimit : 3)
        }
        set { widthOverride = max(1, min(newValue, Self.speculationLimit)) }
    }
    private var widthOverride: Int?
    private static let environmentWidth = ProcessInfo.processInfo.environment["HYDRA_SPEC_WIDTH"]
        .flatMap(Int.init).map { max(1, min($0, speculationLimit)) }

    /// One decoding step, accepting the longest correct prefix of a guess.
    ///
    /// `draft[0]` guesses the token `distribution` produces and the rest guess what follows
    /// it. The drawn token and the guesses after it are verified in one pass, then each row is
    /// sampled in order and compared: every token emitted is drawn from the distribution
    /// ordinary decoding would have drawn it from, once, so a wrong guess costs only time.
    public func step(
        from distribution: UnsafeBufferPointer<Float>, draft: [Int],
        sampling: ModelRunner.Sampling
    ) throws -> (tokens: [Int], next: UnsafeBufferPointer<Float>) {
        let first: Int
        if let pending = deferred, distribution.baseAddress != nil,
            distribution.baseAddress == deferredLogits.map({
                UnsafePointer($0.contents().bindMemory(to: Float.self, capacity: 1))
            })
        {
            first = pending
        } else {
            first = sample(from: distribution, using: sampling)
        }
        deferred = nil
        speculationStatistics.steps += 1

        var guesses: [Int] = draft.count > 1 && draft[0] == first
            ? Array(draft.dropFirst().prefix(speculationWidth - 1)) : []
        // The model's own prediction layer, when it has one, guesses from what it has read.
        if let drafter, !drafter.lost, speculationWidth > 1, state.speculation == nil,
            position + speculationWidth <= kvCache.contextLength
        {
            let started = Date()
            let drafted = (try? drafter.draft(first: first, count: speculationWidth - 1)) ?? []
            speculationStatistics.draftSeconds += Date().timeIntervalSince(started)
            if !drafted.isEmpty { guesses = drafted }
        }
        guard !guesses.isEmpty, position + 1 + guesses.count <= kvCache.contextLength,
            state.speculation == nil
        else {
            return ([first], try forward(token: first))
        }

        let batch = [first] + guesses
        let started = Date()
        let logits = try verifySpeculatively(tokens: batch)
        speculationStatistics.verifySeconds += Date().timeIntervalSince(started)
        speculationStatistics.verifications += 1
        speculationStatistics.guessed += guesses.count
        var accepted = [first]
        for (index, guess) in guesses.enumerated() {
            let token = sample(from: logits[index], using: sampling)
            if token != guess {
                speculationStatistics.accepted += accepted.count - 1
                settle(accepted: accepted.count)
                deferred = token
                return (accepted, oneHot(token))
            }
            accepted.append(token)
        }
        speculationStatistics.accepted += guesses.count
        settle(accepted: batch.count)
        return (accepted, logits[guesses.count])
    }
}

extension Qwen35MoeRunner: TextModelRunner {
    public var architecture: ModelArchitecture { config.architecture }
}
