import Foundation
import HydraCore
import Metal

/// Qwen's forty layers, in order.
///
/// Three recurrent to one attending, each followed by the mixture, all pre-norm with the
/// residual carried through (D-027):
///
/// ```
/// for each layer:
///     hidden += token_mixer(input_layernorm(hidden))     linear or attention
///     hidden += mixture(post_attention_layernorm(hidden))
/// ```
///
/// Both blocks add their own residual, so this adds none: the sequencing is the whole job, and
/// the one thing it can get wrong that no block can catch is which block a layer gets.
///
/// Experts arrive through a closure rather than a cache reference. In production that closure
/// reads the slot cache; in a test it reads an array. The seam exists because the router has to
/// run before anything knows which experts to fetch, and because a layer runner that owned an
/// installer could not be tested before one existed.
public struct QwenLayerRunner {

    /// What one layer needs, whichever kind it is.
    public enum TokenMixer {
        case linear(QwenLinearBlock.Weights)
        case attention(QwenAttentionBlock.Weights)
    }

    /// The feed-forward half of a layer: routed, or a single dense MLP.
    public enum FeedForward {
        case mixture(QwenMixtureBlock.Weights)
        case dense(QwenMixtureBlock.Dense)
    }

    public struct LayerWeights {
        public let mixer: TokenMixer
        public let feedForward: FeedForward
        /// Qwen 4's hyper-connections, engram and indexer for this layer (D-030).
        public var qwen4: Qwen4Stack.LayerWeights? = nil
        public init(mixer: TokenMixer, mixture: QwenMixtureBlock.Weights) {
            self.mixer = mixer
            self.feedForward = .mixture(mixture)
        }
        public init(mixer: TokenMixer, dense: QwenMixtureBlock.Dense) {
            self.mixer = mixer
            self.feedForward = .dense(dense)
        }

        /// Whether the layer routes, which is whether the CPU has to wait on it.
        public var routes: Bool {
            if case .mixture = feedForward { return true }
            return false
        }
    }

    public final class Scratch {
        public let linear: QwenLinearBlock.Scratch
        public let attention: QwenAttentionBlock.Scratch
        public let mixture: QwenMixtureBlock.Scratch

        public init(config: Qwen35MoeConfig, device: MTLDevice) throws {
            linear = try QwenLinearBlock.Scratch(config: config, device: device)
            attention = try QwenAttentionBlock.Scratch(config: config, device: device)
            mixture = try QwenMixtureBlock.Scratch(config: config, device: device)
        }
    }

    private let config: Qwen35MoeConfig
    private let linearBlock: QwenLinearBlock
    private let attentionBlock: QwenAttentionBlock
    private let mixtureBlock: QwenMixtureBlock
    private let context: MetalContext
    private let encoder: ForwardEncoder
    /// Set for Qwen 4, whose layers run inside hyper-connections.
    public var qwen4: Qwen4Stack? = nil

    public init(config: Qwen35MoeConfig, encoder: ForwardEncoder, context: MetalContext) {
        self.config = config
        self.context = context
        self.encoder = encoder
        linearBlock = QwenLinearBlock(config: config, encoder: encoder)
        attentionBlock = QwenAttentionBlock(config: config, encoder: encoder)
        mixtureBlock = QwenMixtureBlock(config: config, encoder: encoder)
    }

    /// A layer's token mixer, its router and its shared branch, into a caller's buffer.
    ///
    /// **The caller owns the command buffers**, which is the whole point of the split. There is
    /// exactly one unavoidable synchronization in a layer: the router picks the experts and the
    /// CPU cannot read them from SSD until that choice has come back. Everything else can share
    /// a buffer with its neighbour, and a runner that commits twice a layer pays eighty round
    /// trips a token for one that is needed forty times (M-042).
    public func encodeMixerAndRouter(
        _ layer: Int, hidden: MTLBuffer, weights: LayerWeights, scratch: Scratch,
        kvCache: KVCache, state: RecurrentStateCache, position: Int,
        cos: MTLBuffer, sin: MTLBuffer, sinks: MTLBuffer,
        predicting next: QwenMixtureBlock.Weights? = nil,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        // Qwen 4: the engram feeds the streams first, then the attention's hyper-connection
        // mixes them into the block's input (D-030).
        let stack = weights.qwen4 != nil ? qwen4 : nil
        let project: Qwen4Stack.Project = { [encoder] source, input, output, rows, cols, buffer in
            try encoder.encodeProjection(
                source, input: input, inputOffset: 0, output: output, outputOffset: 0,
                rows: rows, cols: cols, in: buffer)
        }
        if let stack, let q4 = weights.qwen4 {
            try stack.encodeEngram(
                layer: layer, hidden: hidden, tokens: 1, scratch: stack.decodeScratch,
                project: project, in: commandBuffer)
            let input: MTLBuffer
            switch weights.mixer {
            case .linear: input = scratch.linear.normed
            case .attention: input = scratch.attention.normed
            }
            try stack.encodeMix(
                q4.attention, hidden: hidden, mixed: (input, 0),
                inject: stack.decodeScratch.attentionInject, tokens: 1,
                scratch: stack.decodeScratch, project: project, in: commandBuffer)
        }

        switch weights.mixer {
        case .linear(let linearWeights):
            // The recurrent layers are stored in their own order; find this layer's slot.
            guard let entry = state.layers.first(where: { $0.index == layer }) else {
                throw ModelRunner.RunnerError.allocationFailed(
                    "no recurrent state for layer \(layer)")
            }
            try linearBlock.encode(
                hidden: hidden, weights: linearWeights, scratch: scratch.linear,
                state: entry.layer.state, stateOffset: 0,
                window: entry.layer.window, windowOffset: 0, in: commandBuffer)

        case .attention(let attentionWeights):
            let visible = kvCache.visibleRange(layer: layer, position: position)
            try attentionBlock.encode(
                hidden: hidden, weights: attentionWeights, scratch: scratch.attention,
                keyCache: kvCache.layers[layer].keys,
                valueCache: kvCache.layers[layer].values, sinks: sinks,
                position: position, visibleStart: visible.start, visibleCount: visible.count,
                ringSize: kvCache.layers[layer].ringSize,
                cos: cos, sin: sin,
                indexer: stack.map { stack in
                    { [encoder, scratch] buffer in
                        try stack.encodeIndexer(
                            layer: layer, x: scratch.attention.normed, tokens: 1,
                            firstPosition: position, scratch: stack.decodeScratch,
                            project: project,
                            rope: { vector, heads, headDim, rotaryDim, buffer in
                                try encoder.applyRoPE(
                                    vector: vector, vectorOffset: 0, cos: cos, sin: sin,
                                    tableOffset: 0, heads: heads, headDim: headDim,
                                    rotaryDim: rotaryDim, in: buffer)
                            }, in: buffer)
                    }
                },
                in: commandBuffer)
        }

        if let stack, let q4 = weights.qwen4 {
            let output: MTLBuffer
            switch weights.mixer {
            case .linear: output = scratch.linear.projected
            case .attention: output = scratch.attention.projected
            }
            try stack.encodeInject(
                hidden: hidden, x: (output, 0), inject: stack.decodeScratch.attentionInject,
                tokens: 1, in: commandBuffer)
            try stack.encodeMix(
                q4.mlp, hidden: hidden, mixed: (scratch.mixture.normed, 0),
                inject: stack.decodeScratch.mlpInject, tokens: 1,
                scratch: stack.decodeScratch, project: project, in: commandBuffer)
        }

        switch weights.feedForward {
        case .mixture(let mixture):
            // The router and the shared branch go in the same buffer: neither needs the SSD,
            // and the shared branch is work the GPU can do while the CPU reads the chosen
            // experts.
            try mixtureBlock.encodeRouterAndShared(
                hidden: hidden, weights: mixture, scratch: scratch.mixture, in: commandBuffer)
            if let next {
                try mixtureBlock.encodePrediction(
                    hidden: hidden, next: next, scratch: scratch.mixture, in: commandBuffer)
            }
        case .dense(let dense):
            // The whole feed-forward: a dense layer is complete once this is encoded.
            try mixtureBlock.encodeDense(
                hidden: hidden, weights: dense, scratch: scratch.mixture, in: commandBuffer)
        }
    }

    /// The experts the router chose, read back from the GPU.
    public func selectedExperts(_ scratch: Scratch) -> [Int] {
        mixtureBlock.selectedExperts(scratch.mixture)
    }

    public func predictedExperts(_ scratch: Scratch) -> [Int] {
        mixtureBlock.predictedExperts(scratch.mixture)
    }

    /// The routed experts and the sum that folds them back into the residual.
    public func encodeExperts(
        _ experts: [QwenMixtureBlock.Expert], hidden: MTLBuffer, scratch: Scratch,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        try mixtureBlock.encodeExpertsAndCombine(
            experts, scratch: scratch.mixture, in: commandBuffer)
        try mixtureBlock.encodeResidual(
            hidden: hidden, scratch: scratch.mixture, in: commandBuffer)
        if let stack = qwen4 {
            try stack.encodeInject(
                hidden: hidden, x: (scratch.mixture.combined, 0),
                inject: stack.decodeScratch.mlpInject, tokens: 1, in: commandBuffer)
        }
    }

    /// Which block a layer gets, from the descriptor rather than from an index calculation
    /// written twice.
    public func mixerKind(atLayer layer: Int) -> AttentionPattern {
        config.attentionPattern(atLayer: layer)
    }
}
