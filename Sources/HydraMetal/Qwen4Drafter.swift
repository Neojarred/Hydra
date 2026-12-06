import Foundation
import HydraCore
import HydraFormat
import Metal

/// Qwen 4's multi-token prediction layer, used to guess the tokens after the next (D-030).
///
/// The layer is a one-layer model of the main model's own shape that reads two things at
/// position `i`: the main model's four streams after token `i`, and the embedding of token
/// `i + 1`. Each is normed and projected, the embedding's projection is added to every stream,
/// and the result goes through one attention and mixture layer with its own key/value cache,
/// its own final mixer, and the **main** model's head. Its logits guess token `i + 2`.
///
/// So the drafter follows the main model a token behind. Every token the main model reads
/// becomes a pair (the streams before it, the token), queued here and run through the layer
/// in batches. To guess, the queue is run together with the pair of the token about to be
/// read, whose logits give the first guess; each further guess feeds the layer its own output
/// streams and is taken back afterwards, since only the main model's streams are exact.
///
/// Guesses are greedy whatever the sampling: they only decide how much one verification can
/// keep, and the main model's own draw decides every token emitted.
public final class Qwen4Drafter {

    public let runner: Qwen35MoeRunner
    private let wide: Int
    private let width: Int
    private let fusion: Qwen35MoeWeights.Fusion
    private let encoder: ForwardEncoder
    private let context: MetalContext
    private unowned let model: Qwen35MoeRunner

    /// Pairs read by the main model and not yet by the layer.
    private var pending: [(hidden: [Float], token: Int)] = []
    /// The main model's streams after the last token it read.
    private var lastHidden: [Float]?
    /// Tokens the main model has read.
    private var consumed = 0
    /// A token whose pair `draft` already ran, ahead of the main model reading it.
    private var paired: Int?
    /// The main model's streams at each of its checkpoints, so a rewind can resume.
    private var saved: [Int: [Float]] = [:]
    /// Set when the drafter can no longer follow, until the next reset.
    public private(set) var lost = false

    /// Pairs run in one batch when the queue is flushed without guessing.
    public var flushThreshold = 32

    // Fuse buffers, grown to the largest batch seen.
    private var capacity = 0
    private var embeddings: MTLBuffer?
    private var streams: MTLBuffer?
    private var normedEmbeddings: MTLBuffer?
    private var normedStreams: MTLBuffer?
    private var projectedEmbeddings: MTLBuffer?
    private var projectedStreams: MTLBuffer?
    private var fused: [Float] = []

    public init(
        model: Qwen35MoeRunner, root: URL, config: Qwen35MoeConfig = .qwen4A3BMTP,
        slotsPerLayer: Int = 8, prefillChunk: Int = 64
    ) throws {
        precondition(config.qwen4?.drafter == true && config.hyperDim == model.config.hyperDim)
        let mapping = try ModelMapping(root: root, model: config, device: model.context.device)
        let cache = ExpertSlotCache(
            root: root, model: config, slotsPerLayer: slotsPerLayer,
            device: model.context.device)
        let runner = try Qwen35MoeRunner(
            config: config, context: model.context, mapping: mapping, expertCache: cache,
            contextLength: model.kvCache.contextLength, prefillChunk: prefillChunk)
        runner.borrowedHead = try model.headSource()
        runner.prefetches = false
        self.runner = runner
        self.model = model
        self.context = model.context
        self.encoder = ForwardEncoder(context: model.context)
        self.wide = config.hyperDim
        self.width = config.hiddenSize
        self.fusion = try runner.fusionWeights()
    }

    /// The drafter beside an installed model, when its `mtp` folder is there.
    public static func attach(to model: Qwen35MoeRunner) throws -> Qwen4Drafter? {
        guard model.config.qwen4 != nil, model.config.qwen4?.drafter == false,
            // `HYDRA_NOSPEC` is the paired measurement without speculation; the application
            // still decodes through `step` then, which would otherwise ask the drafter.
            ProcessInfo.processInfo.environment["HYDRA_NOMTP"] == nil,
            ProcessInfo.processInfo.environment["HYDRA_NOSPEC"] == nil
        else { return nil }
        let root = model.mapping.root.appending(path: "mtp")
        guard FileManager.default.fileExists(atPath: root.appending(path: "manifest.json").path)
        else { return nil }
        let drafter = try Qwen4Drafter(model: model, root: root)
        model.drafter = drafter
        return drafter
    }

    public var reservedBytes: Int { runner.reservedBytes }

    // MARK: - Following the model

    /// The main model read `token` and its streams are now `hidden`.
    public func observe(token: Int, hidden: UnsafeBufferPointer<Float>) {
        try? observe(tokens: [token], rows: { _ in hidden })
    }

    /// The main model read `tokens`, and `rows(i)` is its streams after `tokens[i]`.
    public func observe(tokens: [Int], rows: (Int) -> UnsafeBufferPointer<Float>) throws {
        guard !lost else { return }
        for (index, token) in tokens.enumerated() {
            if let ahead = paired {
                paired = nil
                // `draft` ran this pair already. Any other token means the main model read
                // something `step` did not draw, and the layer's history is no longer its.
                if ahead != token { return lose() }
            } else if let previous = lastHidden {
                pending.append((previous, token))
            }
            lastHidden = Array(rows(index))
            consumed += 1
        }
        if pending.count >= flushThreshold { try flush() }
    }

    /// The main model checkpointed at `position`: the layer catches up and checkpoints too.
    public func remember(position: Int) {
        guard !lost, position == consumed, paired == nil else { return }
        do { try flush() } catch { return lose() }
        runner.state.checkpoint()
        if let lastHidden { saved[position] = lastHidden }
        // As many as the model keeps, and never one past the present.
        saved = saved.filter { $0.key <= position }
        while saved.count > RecurrentStateCache.maximumCheckpoints,
            let oldest = saved.keys.min()
        { saved[oldest] = nil }
    }

    /// The main model went back to `mainPosition` tokens.
    public func rewind(mainPosition: Int) {
        if mainPosition == 0 { return reset() }
        guard !lost else { return }
        pending.removeAll()
        paired = nil
        // The layer holds pairs for tokens 1 ..< n, one fewer than the model has read.
        guard let hidden = saved[mainPosition], runner.canRewind(to: mainPosition - 1)
        else { return lose() }
        runner.rewind(to: mainPosition - 1)
        lastHidden = hidden
        consumed = mainPosition
        saved = saved.filter { $0.key <= mainPosition }
    }

    public func reset() {
        runner.reset()
        pending.removeAll()
        lastHidden = nil
        consumed = 0
        paired = nil
        saved.removeAll()
        lost = false
    }

    private func lose() {
        lost = true
        pending.removeAll()
        paired = nil
    }

    private func flush() throws {
        guard !pending.isEmpty else { return }
        let batch = pending
        pending.removeAll()
        let rows = try fuse(batch)
        try rows.withUnsafeBufferPointer {
            _ = try runner.absorb(rows: $0, tokens: batch.map(\.token), needsLogits: false)
        }
    }

    // MARK: - Guessing

    /// Guesses the `count` tokens after `first`, the token the model reads next.
    public func draft(first: Int, count: Int) throws -> [Int] {
        guard !lost, count > 0, paired == nil, let lastHidden else { return [] }
        let batch = pending + [(lastHidden, first)]
        guard runner.position + batch.count + count <= runner.kvCache.contextLength
        else { return [] }
        pending.removeAll()
        let rows: [Float]
        do { rows = try fuse(batch) } catch { lose(); throw error }
        var logits: UnsafeBufferPointer<Float>
        do {
            logits = try rows.withUnsafeBufferPointer {
                try runner.absorb(rows: $0, tokens: batch.map(\.token), needsLogits: true)
            }
        } catch { lose(); throw error }
        paired = first

        var guess = TokenSampler.greedyToken(from: logits)
        var guesses = [guess]
        guard count > 1 else { return guesses }
        runner.beginDraft(tokens: count - 1)
        defer { runner.endDraft() }
        var streams = Array(runner.hiddenState)
        for _ in 1..<count {
            let row = try fuse([(streams, guess)])
            logits = try row.withUnsafeBufferPointer {
                try runner.forward(row: $0, token: guess)
            }
            guess = TokenSampler.greedyToken(from: logits)
            guesses.append(guess)
            streams = Array(runner.hiddenState)
        }
        return guesses
    }

    // MARK: - Fusion

    /// `[pairs][hyperDim]`: each stream of the pair's hidden state, normed over all four and
    /// projected, plus the projection of the normed embedding of its token.
    private func fuse(_ pairs: [(hidden: [Float], token: Int)]) throws -> [Float] {
        let n = pairs.count
        try reserve(n)
        guard let embeddings, let streams, let normedEmbeddings, let normedStreams,
            let projectedEmbeddings, let projectedStreams
        else { throw ModelRunner.RunnerError.allocationFailed("drafter fuse") }

        let e = embeddings.contents().bindMemory(to: Float.self, capacity: n * width)
        let h = streams.contents().bindMemory(to: Float.self, capacity: n * wide)
        for (r, pair) in pairs.enumerated() {
            model.readEmbedding(
                token: pair.token,
                into: UnsafeMutableBufferPointer(start: e.advanced(by: r * width), count: width))
            pair.hidden.withUnsafeBufferPointer {
                h.advanced(by: r * wide).update(from: $0.baseAddress!, count: wide)
            }
        }

        guard let buffer = context.commandQueue.makeCommandBuffer() else {
            throw ModelRunner.RunnerError.allocationFailed("command buffer")
        }
        let eps = runner.config.rmsNormEps
        try encoder.rmsNormBatched(
            input: embeddings, inputOffset: 0,
            scale: fusion.embeddingNorm.buffer, scaleOffset: fusion.embeddingNorm.offset,
            output: normedEmbeddings, outputOffset: 0,
            tokens: n, size: width, eps: eps, in: buffer)
        try encoder.rmsNormBatched(
            input: streams, inputOffset: 0,
            scale: fusion.hiddenNorm.buffer, scaleOffset: fusion.hiddenNorm.offset,
            output: normedStreams, outputOffset: 0,
            tokens: n, size: wide, eps: eps, in: buffer)
        let float = MemoryLayout<Float>.size
        for r in 0..<n {
            try encoder.encodeProjection(
                fusion.embedding, input: normedEmbeddings, inputOffset: r * width * float,
                output: projectedEmbeddings, outputOffset: r * width * float,
                rows: width, cols: width, in: buffer)
        }
        let streamCount = wide / width
        for s in 0..<(n * streamCount) {
            try encoder.encodeProjection(
                fusion.hidden, input: normedStreams, inputOffset: s * width * float,
                output: projectedStreams, outputOffset: s * width * float,
                rows: width, cols: width, in: buffer)
        }
        context.commit(buffer)
        try context.wait(buffer)

        let pe = projectedEmbeddings.contents().bindMemory(to: Float.self, capacity: n * width)
        let ps = projectedStreams.contents().bindMemory(to: Float.self, capacity: n * wide)
        var out = [Float](repeating: 0, count: n * wide)
        for r in 0..<n {
            for s in 0..<streamCount {
                let at = r * wide + s * width
                for i in 0..<width { out[at + i] = ps[at + i] + pe[r * width + i] }
            }
        }
        return out
    }

    private func reserve(_ rows: Int) throws {
        guard rows > capacity else { return }
        let device = context.device
        func make(_ floats: Int) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: floats * 4, options: .storageModeShared)
            else { throw ModelRunner.RunnerError.allocationFailed("drafter fuse") }
            return buffer
        }
        let n = max(rows, flushThreshold)
        embeddings = try make(n * width)
        streams = try make(n * wide)
        normedEmbeddings = try make(n * width)
        normedStreams = try make(n * wide)
        projectedEmbeddings = try make(n * width)
        projectedStreams = try make(n * wide)
        capacity = n
    }
}
