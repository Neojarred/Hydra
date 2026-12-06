import Foundation
import HydraCore
import Metal

/// Qwen's mixture of experts, encoded onto the GPU.
///
/// A shared expert that always runs and is scaled by a sigmoid of its own single-row
/// projection, plus the routed ones, summed:
///
/// ```
/// routed = Σ  weight_e · down_e(silu(gate_e(h)) · up_e(h))
/// shared = sigmoid(shared_expert_gate(h)) · down(silu(gate(h)) · up(h))
/// out    = routed + shared
/// ```
///
/// Each routed contribution is written into **its own slot** and the slots are summed at the
/// end, so the order of the sum is fixed by the expert's rank in the router's output and not by
/// which expert's weights happened to arrive from the SSD first. Without that, the same prompt
/// gives different logits depending on the state of the slot cache, which is a bug this project
/// has already met once.
public struct QwenMixtureBlock {

    public final class Scratch {
        public let normed: MTLBuffer
        public let routerLogits: MTLBuffer
        public let routerIndices: MTLBuffer
        public let routerWeights: MTLBuffer
        /// One slot per selected expert, summed at the end in slot order.
        public let slices: MTLBuffer
        public let expertGate: MTLBuffer
        public let expertUp: MTLBuffer
        public let expertActivated: MTLBuffer
        public let expertOut: MTLBuffer
        public let sharedGate: MTLBuffer
        public let sharedUp: MTLBuffer
        public let sharedActivated: MTLBuffer
        public let sharedOut: MTLBuffer
        public let sharedGateLogit: MTLBuffer
        public let combined: MTLBuffer
        /// A dense layer's MLP, as wide as its intermediate. One float when the model has none.
        public let denseGate: MTLBuffer
        public let denseUp: MTLBuffer
        public let denseActivated: MTLBuffer
        // The next layer's router, run early on this layer's residual (`encodePrediction`).
        // Its own buffers, because `normed` is still read by this layer's experts.
        public let predictedNormed: MTLBuffer
        public let predictedLogits: MTLBuffer
        public let predictedIndices: MTLBuffer
        public let predictedWeights: MTLBuffer

        public init(config: Qwen35MoeConfig, device: MTLDevice) throws {
            func make(_ floats: Int, _ name: String) throws -> MTLBuffer {
                guard let buffer = device.makeBuffer(
                    length: max(floats, 1) * 4, options: .storageModeShared)
                else { throw ModelRunner.RunnerError.allocationFailed(name) }
                return buffer
            }
            normed = try make(config.hiddenSize, "qwen.moe.normed")
            routerLogits = try make(config.expertCount, "qwen.moe.logits")
            guard let indices = device.makeBuffer(
                length: config.expertsPerToken * 4, options: .storageModeShared)
            else { throw ModelRunner.RunnerError.allocationFailed("qwen.moe.indices") }
            routerIndices = indices
            routerWeights = try make(config.expertsPerToken, "qwen.moe.weights")
            slices = try make(config.expertsPerToken * config.hiddenSize, "qwen.moe.slices")
            // One slot an expert, not one shared by all of them, so the activation and the
            // scaling can be a single dispatch over the whole set rather than one an expert
            // (M-065). The cost is `expertsPerToken` times the intermediate width, which is
            // 8 x 512 floats here: 16 KiB.
            let experts = config.expertsPerToken
            expertGate = try make(experts * config.moeIntermediateSize, "qwen.moe.expertGate")
            expertUp = try make(experts * config.moeIntermediateSize, "qwen.moe.expertUp")
            expertActivated = try make(
                experts * config.moeIntermediateSize, "qwen.moe.expertAct")
            expertOut = try make(config.hiddenSize, "qwen.moe.expertOut")
            sharedGate = try make(config.sharedExpertIntermediateSize, "qwen.moe.sharedGate")
            sharedUp = try make(config.sharedExpertIntermediateSize, "qwen.moe.sharedUp")
            sharedActivated = try make(
                config.sharedExpertIntermediateSize, "qwen.moe.sharedAct")
            sharedOut = try make(config.hiddenSize, "qwen.moe.sharedOut")
            sharedGateLogit = try make(1, "qwen.moe.sharedGateLogit")
            combined = try make(config.hiddenSize, "qwen.moe.combined")
            denseGate = try make(config.denseIntermediateSize, "qwen.dense.gate")
            denseUp = try make(config.denseIntermediateSize, "qwen.dense.up")
            denseActivated = try make(config.denseIntermediateSize, "qwen.dense.act")
            predictedNormed = try make(config.hiddenSize, "qwen.moe.predictedNormed")
            predictedLogits = try make(config.expertCount, "qwen.moe.predictedLogits")
            predictedIndices = try make(config.expertsPerToken, "qwen.moe.predictedIndices")
            predictedWeights = try make(config.expertsPerToken, "qwen.moe.predictedWeights")
        }
    }

    /// One expert's three matrices, however they are encoded.
    public struct Expert {
        public let gate: ForwardEncoder.ProjectionSource
        public let up: ForwardEncoder.ProjectionSource
        public let down: ForwardEncoder.ProjectionSource
        public init(
            gate: ForwardEncoder.ProjectionSource, up: ForwardEncoder.ProjectionSource,
            down: ForwardEncoder.ProjectionSource
        ) {
            self.gate = gate
            self.up = up
            self.down = down
        }
    }

    public struct Weights {
        public let postAttentionNorm: (buffer: MTLBuffer, offset: Int)
        public let router: ForwardEncoder.ProjectionSource
        /// `nil` when the shared expert is added ungated, as Hy-MT3's is.
        public let sharedGate: ForwardEncoder.ProjectionSource?
        public let shared: Expert
        /// The per-expert selection bias, F32, for a sigmoid router. `nil` for softmax.
        public let routerBias: (buffer: MTLBuffer, offset: Int)?
        public init(
            postAttentionNorm: (buffer: MTLBuffer, offset: Int),
            router: ForwardEncoder.ProjectionSource,
            sharedGate: ForwardEncoder.ProjectionSource?, shared: Expert,
            routerBias: (buffer: MTLBuffer, offset: Int)? = nil
        ) {
            self.postAttentionNorm = postAttentionNorm
            self.router = router
            self.sharedGate = sharedGate
            self.shared = shared
            self.routerBias = routerBias
        }
    }

    /// A dense layer's feed-forward: the norm and one MLP, no router and no experts. Hy-MT3's
    /// first layer.
    public struct Dense {
        public let postAttentionNorm: (buffer: MTLBuffer, offset: Int)
        public let mlp: Expert
        public init(postAttentionNorm: (buffer: MTLBuffer, offset: Int), mlp: Expert) {
            self.postAttentionNorm = postAttentionNorm
            self.mlp = mlp
        }
    }

    private let config: Qwen35MoeConfig
    private let encoder: ForwardEncoder

    public init(config: Qwen35MoeConfig, encoder: ForwardEncoder) {
        self.config = config
        self.encoder = encoder
    }

    /// Encodes the router and the shared branch, up to the point where the CPU must read which
    /// experts were selected.
    ///
    /// Split here for the same reason `Gemma4ModelRunner` splits: the router picks the experts
    /// and nothing can `pread` them until that choice has come back. Everything that does not
    /// depend on the choice runs on this side of the wait.
    public func encodeRouterAndShared(
        hidden: MTLBuffer, weights: Weights, scratch: Scratch,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        let hiddenSize = config.hiddenSize

        // Qwen 4's hyper-connection has already written the mixed input (D-030).
        if config.qwen4 == nil {
            try encoder.rmsNorm(
                input: hidden, inputOffset: 0,
                scale: weights.postAttentionNorm.buffer,
                scaleOffset: weights.postAttentionNorm.offset,
                output: scratch.normed, outputOffset: 0,
                size: hiddenSize, eps: config.rmsNormEps, in: commandBuffer)
        }

        try encodeSelection(
            weights, normed: scratch.normed, logits: scratch.routerLogits,
            indices: scratch.routerIndices, routerWeights: scratch.routerWeights,
            in: commandBuffer)

        // The shared branch, which needs nothing from the SSD.
        try encoder.encodeProjection(
            weights.shared.gate, input: scratch.normed, inputOffset: 0,
            output: scratch.sharedGate, outputOffset: 0,
            rows: config.sharedExpertIntermediateSize, cols: hiddenSize, in: commandBuffer)
        try encoder.encodeProjection(
            weights.shared.up, input: scratch.normed, inputOffset: 0,
            output: scratch.sharedUp, outputOffset: 0,
            rows: config.sharedExpertIntermediateSize, cols: hiddenSize, in: commandBuffer)
        try encoder.qwenSiluMultiply(
            gate: scratch.sharedGate, up: scratch.sharedUp, output: scratch.sharedActivated,
            size: config.sharedExpertIntermediateSize, in: commandBuffer)
        try encoder.encodeProjection(
            weights.shared.down, input: scratch.sharedActivated, inputOffset: 0,
            output: scratch.sharedOut, outputOffset: 0,
            rows: hiddenSize, cols: config.sharedExpertIntermediateSize, in: commandBuffer)

        // Its gate is one row, so one logit, and the sigmoid scales the branch's **output**.
        // Hy-MT3 has no gate and adds the branch as it is.
        if let sharedGate = weights.sharedGate {
            try encoder.encodeProjection(
                sharedGate, input: scratch.normed, inputOffset: 0,
                output: scratch.sharedGateLogit, outputOffset: 0,
                rows: 1, cols: hiddenSize, in: commandBuffer)
            try encoder.qwenScaleBySigmoid(
                target: scratch.sharedOut, logit: scratch.sharedGateLogit,
                size: hiddenSize, in: commandBuffer)
        }
    }

    /// A dense layer's whole feed-forward, residual included: nothing waits on the SSD, so
    /// nothing has to come back to the CPU.
    /// The router proper: logits, then the top-k under the model's own scoring.
    private func encodeSelection(
        _ weights: Weights, normed: MTLBuffer, logits: MTLBuffer,
        indices: MTLBuffer, routerWeights: MTLBuffer, in commandBuffer: MTLCommandBuffer
    ) throws {
        try encoder.encodeProjection(
            weights.router, input: normed, inputOffset: 0,
            output: logits, outputOffset: 0,
            rows: config.expertCount, cols: config.hiddenSize, in: commandBuffer)
        switch config.routerScoring {
        case .softmax:
            // GPT-OSS's kernel, not Gemma's, for two reasons.
            //
            // The weights are the same either way: a softmax over the top-k alone equals a
            // softmax over everything followed by a renormalization, because the full
            // denominator cancels (D-027). So Qwen's `norm_topk_prob: true` is satisfied by
            // this kernel.
            //
            // What is *not* the same is that Gemma's applies a per-expert scale from a tensor
            // Qwen does not have. That is the reason to pick this one, and it is a different
            // reason from the normalization.
            try encoder.routerTopK(
                logits: logits, logitsOffset: 0,
                indices: indices, weights: routerWeights,
                expertCount: config.expertCount, topK: config.expertsPerToken,
                in: commandBuffer)
        case .sigmoidWithBias(let scale):
            guard let bias = weights.routerBias else {
                throw ModelRunner.RunnerError.allocationFailed("the router's selection bias")
            }
            try encoder.routerSigmoidTopK(
                logits: logits, bias: bias.buffer, biasOffset: bias.offset,
                indices: indices, weights: routerWeights,
                expertCount: config.expertCount, topK: config.expertsPerToken, scale: scale,
                in: commandBuffer)
        }
    }

    /// A guess at the **next** layer's experts, from this layer's residual (D-029).
    ///
    /// The next layer will route on `norm(hidden)` after this layer's experts and its own
    /// mixer have been added. Neither exists yet, but the residual stream changes slowly from
    /// one layer to the next, so the next router applied to the stream as it stands now picks
    /// most of the same experts. The guess only decides which reads start early: the next
    /// layer still routes on its real input, so a wrong guess costs a read and nothing else.
    public func encodePrediction(
        hidden: MTLBuffer, next: Weights, scratch: Scratch, in commandBuffer: MTLCommandBuffer
    ) throws {
        // Qwen 4 routes on a mix the next layer's hyper-connection has not made yet; this
        // layer's own mix is the nearest thing to it there is (D-030).
        if config.qwen4 != nil {
            try encodeSelection(
                next, normed: scratch.normed, logits: scratch.predictedLogits,
                indices: scratch.predictedIndices, routerWeights: scratch.predictedWeights,
                in: commandBuffer)
            return
        }
        try encoder.rmsNorm(
            input: hidden, inputOffset: 0,
            scale: next.postAttentionNorm.buffer, scaleOffset: next.postAttentionNorm.offset,
            output: scratch.predictedNormed, outputOffset: 0,
            size: config.hiddenSize, eps: config.rmsNormEps, in: commandBuffer)
        try encodeSelection(
            next, normed: scratch.predictedNormed, logits: scratch.predictedLogits,
            indices: scratch.predictedIndices, routerWeights: scratch.predictedWeights,
            in: commandBuffer)
    }

    public func predictedExperts(_ scratch: Scratch) -> [Int] {
        let pointer = scratch.predictedIndices.contents().bindMemory(
            to: UInt32.self, capacity: config.expertsPerToken)
        return (0..<config.expertsPerToken).map { Int(pointer[$0]) }
    }

    public func encodeDense(
        hidden: MTLBuffer, weights: Dense, scratch: Scratch, in commandBuffer: MTLCommandBuffer
    ) throws {
        let hiddenSize = config.hiddenSize
        let inner = config.denseIntermediateSize
        try encoder.rmsNorm(
            input: hidden, inputOffset: 0,
            scale: weights.postAttentionNorm.buffer,
            scaleOffset: weights.postAttentionNorm.offset,
            output: scratch.normed, outputOffset: 0,
            size: hiddenSize, eps: config.rmsNormEps, in: commandBuffer)
        try encoder.encodeProjection(
            weights.mlp.gate, input: scratch.normed, inputOffset: 0,
            output: scratch.denseGate, outputOffset: 0,
            rows: inner, cols: hiddenSize, in: commandBuffer)
        try encoder.encodeProjection(
            weights.mlp.up, input: scratch.normed, inputOffset: 0,
            output: scratch.denseUp, outputOffset: 0,
            rows: inner, cols: hiddenSize, in: commandBuffer)
        try encoder.qwenSiluMultiply(
            gate: scratch.denseGate, up: scratch.denseUp, output: scratch.denseActivated,
            size: inner, in: commandBuffer)
        try encoder.encodeProjection(
            weights.mlp.down, input: scratch.denseActivated, inputOffset: 0,
            output: scratch.combined, outputOffset: 0,
            rows: hiddenSize, cols: inner, in: commandBuffer)
        try encoder.addInPlace(
            target: hidden, targetOffset: 0, addend: scratch.combined, addendOffset: 0,
            size: hiddenSize, in: commandBuffer)
    }

    /// The experts the router selected, read back from the GPU.
    public func selectedExperts(_ scratch: Scratch) -> [Int] {
        let pointer = scratch.routerIndices.contents().bindMemory(
            to: UInt32.self, capacity: config.expertsPerToken)
        return (0..<config.expertsPerToken).map { Int(pointer[$0]) }
    }

    /// Every routed expert, phase by phase rather than expert by expert.
    ///
    /// The old shape ran one expert to completion before starting the next: gate, up, silu,
    /// down, write, times eight, times forty layers. The two elementwise steps in that list are
    /// **one threadgroup each**, and there were 350 silu launches and 311 writes a token at a
    /// width that cannot fill a 10-core GPU (M-065). Apple's own guidance is to batch small work
    /// into one kernel, because a launch stalls for as much as 10 microseconds whatever it does.
    ///
    /// The experts are independent, so the order is free. Running all eight gates, then all
    /// eight ups, then **one** activation over the whole set, then all eight downs, then **one**
    /// scaling, turns 40 dispatches a layer into 26 and moves the two narrow ones to a width of
    /// eight times what they had.
    ///
    /// The projections stay per expert: each reads a different weight matrix from a different
    /// slot buffer, and at 187 threadgroups they are already wide enough to fill the machine.
    /// Whether decoding runs the experts through the two fused kernels; `HYDRA_NOFUSE` keeps the
    /// per-expert dispatches, for paired measurement.
    static let fusesExperts = ProcessInfo.processInfo.environment["HYDRA_NOFUSE"] == nil

    /// The routed experts and the combine with the shared branch, into `scratch.combined`.
    ///
    /// Two launches when the experts' layout allows (M-081), the per-expert dispatches and the
    /// slice sum otherwise. Either way `combined` ends as the weighted sum of the ranks, in rank
    /// order, plus the shared expert's output.
    public func encodeExpertsAndCombine(
        _ experts: [Expert], scratch: Scratch, in commandBuffer: MTLCommandBuffer
    ) throws {
        if Self.fusesExperts, !experts.isEmpty, experts.count <= 8,
            experts.count == config.expertsPerToken
        {
            let placed = experts.map {
                ForwardEncoder.expertGeometry(gate: $0.gate, up: $0.up, down: $0.down)
            }
            if let first = placed.first, let geometry = first?.geometry,
                placed.allSatisfy({ $0?.geometry == geometry })
            {
                let blobs = placed.map { ($0!.buffer, $0!.base) }
                try encoder.qwenFusedGateUp(
                    blobs: blobs, geometry: geometry, input: scratch.normed,
                    activated: scratch.expertActivated, inner: config.moeIntermediateSize,
                    cols: config.hiddenSize, in: commandBuffer)
                try encoder.qwenFusedDown(
                    blobs: blobs, geometry: geometry, activated: scratch.expertActivated,
                    weights: scratch.routerWeights, shared: scratch.sharedOut,
                    output: scratch.combined, hidden: config.hiddenSize,
                    inner: config.moeIntermediateSize, in: commandBuffer)
                return
            }
        }
        // The slots start at zero: a rank whose expert somehow never runs contributes nothing
        // rather than whatever the last token left there. Only this path reads them.
        try encoder.fillZero(
            scratch.slices, offset: 0,
            size: config.expertsPerToken * config.hiddenSize, in: commandBuffer)
        try encodeExperts(experts, scratch: scratch, in: commandBuffer)
        try sumIntoCombined(scratch: scratch, in: commandBuffer)
    }

    public func encodeExperts(
        _ experts: [Expert], scratch: Scratch, in commandBuffer: MTLCommandBuffer
    ) throws {
        guard !experts.isEmpty else { return }
        let hiddenSize = config.hiddenSize
        let inner = config.moeIntermediateSize
        let float = MemoryLayout<Float>.size

        for (rank, expert) in experts.enumerated() {
            try encoder.encodeProjection(
                expert.gate, input: scratch.normed, inputOffset: 0,
                output: scratch.expertGate, outputOffset: rank * inner * float,
                rows: inner, cols: hiddenSize, in: commandBuffer)
        }
        for (rank, expert) in experts.enumerated() {
            try encoder.encodeProjection(
                expert.up, input: scratch.normed, inputOffset: 0,
                output: scratch.expertUp, outputOffset: rank * inner * float,
                rows: inner, cols: hiddenSize, in: commandBuffer)
        }

        // One dispatch for all of them.
        try encoder.qwenSiluMultiply(
            gate: scratch.expertGate, up: scratch.expertUp, output: scratch.expertActivated,
            size: experts.count * inner, in: commandBuffer)

        // Straight into the slot the rank names, unscaled; the scaling is the next dispatch.
        // Writing by slot rather than by arrival is what fixes the order of the final sum.
        for (rank, expert) in experts.enumerated() {
            try encoder.encodeProjection(
                expert.down, input: scratch.expertActivated,
                inputOffset: rank * inner * float,
                output: scratch.slices, outputOffset: rank * hiddenSize * float,
                rows: hiddenSize, cols: inner, in: commandBuffer)
        }
        try encoder.qwenScaleSlices(
            slices: scratch.slices, weights: scratch.routerWeights,
            size: hiddenSize, count: experts.count, in: commandBuffer)
    }

    /// Sums the slots and adds the shared branch, into `combined`.
    private func sumIntoCombined(scratch: Scratch, in commandBuffer: MTLCommandBuffer) throws {
        let hiddenSize = config.hiddenSize
        // In slot order, which is rank order, which is fixed.
        try encoder.sumExpertSlices(
            into: scratch.combined, slices: scratch.slices,
            size: hiddenSize, count: config.expertsPerToken, in: commandBuffer)
        try encoder.addInPlace(
            target: scratch.combined, targetOffset: 0,
            addend: scratch.sharedOut, addendOffset: 0, size: hiddenSize, in: commandBuffer)
    }

    /// Adds `combined` to the residual. Qwen 4 returns it to its streams through the
    /// hyper-connection instead.
    public func encodeResidual(
        hidden: MTLBuffer, scratch: Scratch, in commandBuffer: MTLCommandBuffer
    ) throws {
        if config.qwen4 != nil { return }
        try encoder.addInPlace(
            target: hidden, targetOffset: 0,
            addend: scratch.combined, addendOffset: 0, size: config.hiddenSize,
            in: commandBuffer)
    }
}
