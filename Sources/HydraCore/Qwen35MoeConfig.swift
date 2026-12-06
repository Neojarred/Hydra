import Foundation

/// Qwen3.5/3.6 MoE, transcribed from the real `config.json` of `Qwen/Qwen3.6-35B-A3B` and the
/// tensor inventory of `lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit`.
///
/// The release is named 3.6 and its `model_type` is `qwen3_5_moe`: it reuses the 3.5
/// architecture class, so the reference implementation to read is `modeling_qwen3_5.py`, which
/// is where D-027 comes from.
///
/// Both published MLX builds are affine, group 64, with per-tensor overrides carried in the
/// config, which is the format `MLXAffineLayout` already decodes. The quantization work is
/// therefore nil; the cost of this model is its attention (D-026).
public struct Qwen35MoeConfig: Sendable {

    public let name: String

    // MARK: - Text model

    public let layerCount: Int
    public let hiddenSize: Int
    public let vocabSize: Int
    public let rmsNormEps: Float
    public let maxPositionEmbeddings: Int

    /// Every fourth layer is full attention and the rest are recurrent, `full_attention_interval`
    /// being 4. Ten of forty, which is why long context is cheap here: the other thirty keep a
    /// fixed state instead of a growing cache (D-027).
    public let fullAttentionInterval: Int

    // MARK: - Full-attention layers

    public let attentionHeadCount: Int
    public let keyValueHeadCount: Int
    public let headDim: Int
    public let partialRotaryFactor: Double
    public let ropeTheta: Double

    /// `attn_output_gate`, which changes the shape of `q_proj`.
    ///
    /// When set, the query projection emits a gate alongside the query, so its row count is
    /// **twice** `attentionHeadCount · headDim`. This is the one shape here inferred from the
    /// flag rather than read from a tensor, and the installer checks it against the
    /// checkpoint's own header rather than trusting it (see `queryProjectionRows`).
    public let attentionOutputGate: Bool

    // MARK: - Linear attention layers

    public let linearKeyHeads: Int
    public let linearValueHeads: Int
    public let linearKeyHeadDim: Int
    public let linearValueHeadDim: Int
    public let linearConvKernel: Int

    // MARK: - Mixture of experts

    public let expertCount: Int
    public let expertsPerToken: Int
    public let moeIntermediateSize: Int
    /// A shared expert, always active, alongside the routed ones. The same role Gemma's dense
    /// MLP plays: a branch that does not wait on the SSD.
    public let sharedExpertIntermediateSize: Int

    // MARK: - Quantization

    public let quantBits: Int
    /// The width of the router and the shared expert's gate, which both MLX builds keep at 8
    /// whatever the base width. Read per tensor rather than assumed, as for Gemma (D-024).
    public let gateBits: Int
    public let groupSize: Int

    // MARK: - The Hy-MT3 variant (D-028)

    /// Whose checkpoint this describes. The blocks are shared; the names, the router and the
    /// first layer are not.
    ///
    /// Tencent's Hy-MT3-30B-A3B (`hy_v3`) is GLM4-MoE in shape, and GLM4-MoE is this model's
    /// attention layer without its gate, run at every layer instead of one in four, with a
    /// DeepSeek-style router. So it is expressed as a value of this configuration rather than as
    /// a fourth runner: a fourth copy of the prefill pipeline would run, return finite numbers,
    /// and disagree with this one by a little wherever one of them was fixed and the other not.
    public enum Family: String, Sendable, Equatable {
        case qwen35
        case hyV3
        /// Qwen 4 (D-030): the Qwen 3.6 blocks without their norms or residuals, wrapped in a
        /// four-stream hyper-connection, plus the engram and the attention indexer, which
        /// `qwen4` describes.
        case qwen4
    }

    /// How the router turns logits into a selection and its weights.
    public enum RouterScoring: Sendable, Equatable {
        /// Qwen: softmax over the top-k logits, which equals a full softmax renormalized.
        case softmax
        /// Hy-MT3 (and GLM4-MoE, DeepSeek-V3): `s = sigmoid(logit)`. The experts are **chosen**
        /// on `s + bias`, a learned per-expert correction, but **weighted** by `s` alone,
        /// normalized over the chosen eight and multiplied by `scale`. The bias balances load
        /// during training and is not meant to reach the output.
        case sigmoidWithBias(scale: Float)
    }

    public let family: Family
    public let routerScoring: RouterScoring
    /// Whether the shared expert is scaled by `sigmoid(shared_expert_gate · h)`. Qwen's is;
    /// Hy-MT3's is added as it is.
    public let sharedExpertGated: Bool
    /// Leading layers whose feed-forward is one dense MLP with no router and no experts.
    /// `first_k_dense_replace` in the Hy-MT3 config: layer 0 only.
    public let denseLayerCount: Int
    public let denseIntermediateSize: Int
    /// The router's width, or `nil` when the checkpoint keeps it unquantized (BF16). The Hy-MT3
    /// conversion never quantizes the router, by its own `quant_predicate`.
    public let routerBits: Int?

    /// The width of every resident projection: `quantBits` in Qwen 3.6's builds, where one
    /// width serves experts and attention alike, and 8 in Qwen 4's, which keeps everything
    /// but the experts at 8 bits.
    public let residentBits: Int
    /// The experts' `down_proj` width: 5 in Qwen 4's build, `quantBits` elsewhere.
    public let expertDownBits: Int
    /// What only Qwen 4 has. `nil` for every other family.
    public let qwen4: Qwen4Extras?

    /// Qwen 3.6 wants the minimum (M-079). Qwen 4 wants 32: with speculation, a verification
    /// borrows what the cache holds and copies only the rest, so a larger cache means fewer
    /// copies, and past 32 the hit rate barely rises while the page cache loses room (M-083).
    public var preferredSlotsPerLayer: Int { qwen4 != nil ? 32 : expertsPerToken }

    public init(
        name: String = "Qwen3.6 35B-A3B",
        layerCount: Int = 40,
        hiddenSize: Int = 2048,
        vocabSize: Int = 248_320,
        rmsNormEps: Float = 1e-6,
        maxPositionEmbeddings: Int = 262_144,
        fullAttentionInterval: Int = 4,
        attentionHeadCount: Int = 16,
        keyValueHeadCount: Int = 2,
        headDim: Int = 256,
        partialRotaryFactor: Double = 0.25,
        ropeTheta: Double = 10_000_000,
        attentionOutputGate: Bool = true,
        linearKeyHeads: Int = 16,
        linearValueHeads: Int = 32,
        linearKeyHeadDim: Int = 128,
        linearValueHeadDim: Int = 128,
        linearConvKernel: Int = 4,
        expertCount: Int = 256,
        expertsPerToken: Int = 8,
        moeIntermediateSize: Int = 512,
        sharedExpertIntermediateSize: Int = 512,
        quantBits: Int = 4,
        gateBits: Int = 8,
        groupSize: Int = 64,
        family: Family = .qwen35,
        routerScoring: RouterScoring = .softmax,
        sharedExpertGated: Bool = true,
        denseLayerCount: Int = 0,
        denseIntermediateSize: Int = 0,
        routerIsBF16: Bool = false,
        residentBits: Int? = nil,
        expertDownBits: Int? = nil,
        qwen4: Qwen4Extras? = nil
    ) {
        self.name = name
        self.layerCount = layerCount
        self.hiddenSize = hiddenSize
        self.vocabSize = vocabSize
        self.rmsNormEps = rmsNormEps
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.fullAttentionInterval = fullAttentionInterval
        self.attentionHeadCount = attentionHeadCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDim = headDim
        self.partialRotaryFactor = partialRotaryFactor
        self.ropeTheta = ropeTheta
        self.attentionOutputGate = attentionOutputGate
        self.linearKeyHeads = linearKeyHeads
        self.linearValueHeads = linearValueHeads
        self.linearKeyHeadDim = linearKeyHeadDim
        self.linearValueHeadDim = linearValueHeadDim
        self.linearConvKernel = linearConvKernel
        self.expertCount = expertCount
        self.expertsPerToken = expertsPerToken
        self.moeIntermediateSize = moeIntermediateSize
        self.sharedExpertIntermediateSize = sharedExpertIntermediateSize
        self.quantBits = quantBits
        self.gateBits = gateBits
        self.groupSize = groupSize
        self.family = family
        self.routerScoring = routerScoring
        self.sharedExpertGated = sharedExpertGated
        self.denseLayerCount = denseLayerCount
        self.denseIntermediateSize = denseIntermediateSize
        self.routerBits = routerIsBF16 ? nil : gateBits
        self.residentBits = residentBits ?? quantBits
        self.expertDownBits = expertDownBits ?? quantBits
        self.qwen4 = qwen4
        precondition((family == .qwen4) == (qwen4 != nil), "Qwen 4 extras without the family")
    }

    /// The published 4-bit MLX build.
    public static let a3bQ4 = Qwen35MoeConfig()
    /// The published 8-bit MLX build. Larger and slower, not smaller: it buys accuracy (D-026).
    public static let a3bQ8 = Qwen35MoeConfig(name: "Qwen3.6 35B-A3B (8-bit)", quantBits: 8)

    /// Tencent's Hy-MT3-30B-A3B translation model, in the 6-bit MLX build published as
    /// `netprojects/Hy-MT3-30B-A3B-MLX-6bit`. Transcribed from its `config.json` and checked
    /// against the shard headers: every projection is 6-bit at group 64, the router is BF16 and
    /// its correction bias F32.
    ///
    /// The linear-attention fields are zero because there are no linear layers: an interval of
    /// one makes every layer full attention.
    public static let hyMT3Q6 = Qwen35MoeConfig(
        name: "Hy-MT3 30B-A3B (6-bit)", layerCount: 48, hiddenSize: 2048,
        vocabSize: 120_832, rmsNormEps: 1e-5, maxPositionEmbeddings: 262_144,
        fullAttentionInterval: 1, attentionHeadCount: 32, keyValueHeadCount: 4, headDim: 128,
        partialRotaryFactor: 1.0, ropeTheta: 11_158_840, attentionOutputGate: false,
        linearKeyHeads: 0, linearValueHeads: 0, linearKeyHeadDim: 0, linearValueHeadDim: 0,
        linearConvKernel: 0, expertCount: 128, expertsPerToken: 8, moeIntermediateSize: 768,
        sharedExpertIntermediateSize: 768, quantBits: 6, gateBits: 6, groupSize: 64,
        family: .hyV3, routerScoring: .sigmoidWithBias(scale: 2.826),
        sharedExpertGated: false, denseLayerCount: 1, denseIntermediateSize: 6912,
        routerIsBF16: true)

    /// A miniature of the Hy-MT3 shape for tests: every layer attends, one dense layer, a
    /// sigmoid router with a bias, no shared gate, 6-bit throughout.
    public static let hyTiny = Qwen35MoeConfig(
        name: "Hy tiny", layerCount: 3, hiddenSize: 64, vocabSize: 256,
        rmsNormEps: 1e-5, maxPositionEmbeddings: 512, fullAttentionInterval: 1,
        attentionHeadCount: 4, keyValueHeadCount: 2, headDim: 16, partialRotaryFactor: 1.0,
        ropeTheta: 10_000, attentionOutputGate: false,
        linearKeyHeads: 0, linearValueHeads: 0, linearKeyHeadDim: 0, linearValueHeadDim: 0,
        linearConvKernel: 0, expertCount: 8, expertsPerToken: 2, moeIntermediateSize: 32,
        sharedExpertIntermediateSize: 32, quantBits: 6, gateBits: 6, groupSize: 32,
        family: .hyV3, routerScoring: .sigmoidWithBias(scale: 2.5),
        sharedExpertGated: false, denseLayerCount: 1, denseIntermediateSize: 64,
        routerIsBF16: true)

    /// A miniature for tests, the same shape at a size that fits in a fixture.
    public static let tiny = Qwen35MoeConfig(
        name: "Qwen tiny", layerCount: 8, hiddenSize: 64, vocabSize: 256,
        maxPositionEmbeddings: 512, attentionHeadCount: 4, keyValueHeadCount: 2, headDim: 16,
        linearKeyHeads: 2, linearValueHeads: 4, linearKeyHeadDim: 16, linearValueHeadDim: 16,
        expertCount: 8, expertsPerToken: 2, moeIntermediateSize: 16,
        sharedExpertIntermediateSize: 16, groupSize: 16)

    // MARK: - Derived shapes

    public var queryDim: Int { attentionHeadCount * headDim }

    /// The leading components of a head the rotary turns: 64 of 256 at `partial_rotary_factor
    /// 0.25`, paired `i` with `i + 32` at frequencies `θ^(-2i/64)`. This is HF's and MLX's
    /// `default` partial rotary, which is **not** Gemma's proportional one (pairs `i` with
    /// `i + 128`, frequencies over 256, zeros past the fraction). D-030 records how Qwen 3.6
    /// ran on the Gemma convention until Qwen 4 exposed it.
    public var rotaryDim: Int { Int(Double(headDim) * partialRotaryFactor) }
    public var keyValueDim: Int { keyValueHeadCount * headDim }

    /// The rows `q_proj` emits, doubled when the layer gates its own output.
    public var queryProjectionRows: Int { attentionOutputGate ? queryDim * 2 : queryDim }

    /// The channels the depthwise convolution runs over: q, k and v concatenated, before the
    /// split. 8192 at the published shape.
    public var linearConvDim: Int {
        2 * linearKeyHeads * linearKeyHeadDim + linearValueHeads * linearValueHeadDim
    }

    public var linearLayerCount: Int { layerCount - fullAttentionLayerCount }
    public var fullAttentionLayerCount: Int { layerCount / fullAttentionInterval }

    public static let prefix = "language_model.model"

    /// The text model's namespace. Qwen's checkpoint is multimodal and nests it; Hy-MT3's is
    /// text alone and does not.
    public var tensorPrefix: String {
        if qwen4?.drafter == true { return "mtp" }
        return family == .qwen35 ? Self.prefix : "model"
    }

    /// Whether the gated norm after the delta rule gates with a sigmoid (Qwen 4's
    /// `output_gate_type: sigmoid`) rather than Qwen 3.6's SiLU.
    public var gatedNormUsesSigmoid: Bool { family == .qwen4 }

    public func layerTensor(_ suffix: String, layer: Int) -> String {
        "\(tensorPrefix).layers.\(layer).\(suffix)"
    }

    public var finalNormTensor: String { "\(tensorPrefix).norm.weight" }
    public var embeddingTensor: String { "\(tensorPrefix).embed_tokens.weight" }
    /// **Not tied.** `tie_word_embeddings` is false, so the head is its own tensor and both it
    /// and the embedding stay resident. Gemma ties them and reads the same table twice.
    public var headTensor: String { "\(headStem).weight" }

    /// `mlp.shared_expert` in Qwen, `mlp.shared_experts` in the GLM4-MoE naming Hy-MT3's
    /// conversion uses. One letter, and a missing tensor at install if it is wrong.
    public var sharedExpertStem: String {
        family == .hyV3 ? "mlp.shared_experts" : "mlp.shared_expert"
    }

    /// Whether a layer is one of the leading dense ones, with no router and no experts.
    public func isDenseLayer(_ layer: Int) -> Bool { layer < denseLayerCount }

    /// The layers that route, in order. Only these have an expert file.
    public var expertLayers: Range<Int> { denseLayerCount..<layerCount }

    /// The stems, without a part suffix.
    ///
    /// Quantized, so each of these is three tensors, `.weight`, `.scales` and `.biases`, and
    /// the name that resolves them is the stem. Both forms are needed and neither is derivable
    /// from the other by string surgery a reader should have to verify.
    public var embeddingStem: String { "\(tensorPrefix).embed_tokens" }
    public var headStem: String {
        family == .qwen35 ? "language_model.lm_head" : "lm_head"
    }
}

// MARK: - ModelDescriptor

extension Qwen35MoeConfig: ModelDescriptor {

    public var architecture: ModelArchitecture {
        switch family {
        case .qwen35: return .qwen35Moe
        case .hyV3: return .hyMT3
        case .qwen4: return .qwen4
        }
    }

    public var expertLayerCount: Int { layerCount - denseLayerCount }

    /// Every fourth layer attends; the rest recur.
    ///
    /// Taken from `layer_types` in the config, which lists three `linear_attention` to one
    /// `full_attention` and repeats. Written as arithmetic on the interval rather than as a
    /// literal list so a differently sized sibling of this model stays correct.
    public var layerTypes: [AttentionPattern] {
        (0..<layerCount).map {
            ($0 + 1) % fullAttentionInterval == 0 ? .full : .linear
        }
    }

    /// The geometry of the **attention** layers.
    ///
    /// Every full layer here has the same shape, so the index changes nothing. It is not
    /// meaningful for a `linear` layer, whose shape is `recurrentGeometry`, and a caller that
    /// reaches this without checking the pattern first is asking the wrong question: that is
    /// what `AttentionPattern.keepsKeyValueHistory` is for.
    public func attentionGeometry(atLayer index: Int) -> AttentionGeometry {
        AttentionGeometry(
            headDim: headDim, attentionHeadCount: attentionHeadCount,
            keyValueHeadCount: keyValueHeadCount)
    }

    /// The shape of one recurrent layer.
    public var recurrentGeometry: RecurrentGeometryDescription {
        RecurrentGeometryDescription(
            valueHeads: linearValueHeads, keyHeads: linearKeyHeads,
            keyDim: linearKeyHeadDim, valueDim: linearValueHeadDim,
            convDim: linearConvDim, convKernel: linearConvKernel)
    }

    /// Fixed, and independent of the context: 62.8 MiB at the published shape.
    ///
    /// The state is float32 whatever the checkpoint stores (D-027), so this does not shrink
    /// with the quantization. The convolution's window is counted with it because it is state
    /// in the same sense and forgotten just as silently.
    public var recurrentStateBytes: Int {
        let state = linearValueHeads * linearKeyHeadDim * linearValueHeadDim * 4
        let window = (linearConvKernel - 1) * linearConvDim * 4
        return linearLayerCount * (state + window)
    }

    /// **Zero: this model has no sliding-window layer.**
    ///
    /// Its attention layers see the whole context and its other layers see everything through a
    /// recurrence. Reporting a window would size a ring for layers that never use one.
    public var slidingWindow: Int { 0 }

    /// The nine sub-tensors of one expert, as a concrete layout.
    ///
    /// Named as well as returned through `expertBlob` because the install plan needs the slots
    /// and their byte counts, and an existential hides both.
    /// From Qwen's own model card, thinking mode, which is the mode Qwen3.6 runs in by default:
    /// `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5`.
    ///
    /// The presence penalty is not decoration. Without it this model walks into a repetition
    /// attractor on about a quarter of long generations, measured (M-069).
    /// The published recipe, plus one term the card does not specify (M-077).
    ///
    /// `temperature`, `topP`, `topK` and `presencePenalty` are Qwen's own, and the rule that
    /// a published recipe beats reasoning about what ought to be better still holds for them.
    ///
    /// The frequency penalty is a deliberate departure, and the reason is that the card's
    /// recipe was validated in a regime the product has left. M-072 measured 700-token answers
    /// and found no verbatim loop at these settings. Web search made a turn 1,200 to 2,900
    /// tokens, and at 1,200 the same settings produce a 448-token single-word loop: `new new
    /// new …` in the middle of a sentence. The recipe is not wrong, it is out of range.
    ///
    /// A flat presence penalty cannot close that gap by construction — it is paid once, so a
    /// token emitted four hundred times still owes the 1.5 it owed after the first. The
    /// count-proportional term escalates, and the window keeps it from charging words the
    /// answer legitimately needs again: at 0.2 over the whole generation every seed degrades
    /// mildly, and at 0.2 over 256 tokens half of them are clean. Neither term works without
    /// the other, which is why they arrive together.
    public var samplingDefaults: SamplingDefaults {
        // Tencent's recipe for Hy-MT3: temperature 0.7, top-p 1.0, top-k off, repetition
        // penalty 1.0. No penalty is the point for a translator: a name or a term the source
        // repeats has to be repeated in the target, and a presence penalty charges it for that.
        if family == .hyV3 {
            return SamplingDefaults(temperature: 0.7, topP: 1.0)
        }
        // Qwen 4's card, thinking mode: temperature 1.0, top-p 0.95, top-k 20, and **no**
        // presence penalty, where Qwen 3.6's asked for 1.5. Its thinking is shorter by design,
        // so the long-answer loops M-077 answered are not assumed: measure before adding them.
        if family == .qwen4 {
            return SamplingDefaults(temperature: 1.0, topP: 0.95, topK: 20)
        }
        return SamplingDefaults(
            temperature: 1.0, topP: 0.95, topK: 20, presencePenalty: 1.5,
            frequencyPenalty: 0.2, repeatWindow: 256)
    }

    public var expertBlobLayout: MLXExpertBlobLayout {
        MLXExpertBlobLayout(
            hiddenSize: hiddenSize, moeIntermediateSize: moeIntermediateSize,
            bits: quantBits, downBits: expertDownBits, groupSize: groupSize)
    }

    public var expertBlob: any ExpertBlob { expertBlobLayout }

    public var expertFormat: String { "mlx-affine" }

    /// **Zero: there is no `embed.bin`.**
    ///
    /// This is the size of a *separate embedding file*, not of the embedding. The table is in
    /// `residentTensors` and lives in `resident.bin`, so a non-zero value here made
    /// `ModelMapping` open a file the installer never writes, and counted the table twice in
    /// `installedBytes`, which is what the catalogue shows before a download.
    public var embeddingFileBytes: Int { 0 }

    /// Qwen 4's n-gram tables, which `engram.bin` holds and the CPU reads a row at a time.
    public var auxiliaryFileBytes: Int { engramLayout?.byteCount ?? 0 }

    public var residentEmbeddingTensor: String? {
        qwen4?.drafter == true ? nil : embeddingTensor
    }

    /// Everything that stays in memory, in placement order.
    ///
    /// The two layer kinds have entirely different inventories, which is the clearest statement
    /// of what this architecture is: a recurrent layer has no `q_proj`, no `k_proj` and no
    /// cache, and carries a convolution, two per-head parameter vectors and a gated norm that
    /// an attention layer does not.
    public var residentTensors: [(name: String, byteCount: Int)] {
        if let qwen4 { return qwen4ResidentTensors(qwen4) }
        var out: [(name: String, byteCount: Int)] = []

        func plain(_ name: String, _ elements: Int) { out.append((name, elements * 2)) }
        func quant(_ stem: String, rows: Int, cols: Int, bits: Int) {
            let layout = MLXAffineLayout(
                bits: bits, groupSize: groupSize, rows: rows, cols: cols)
            out.append(("\(stem).weight", layout.weightBytes))
            out.append(("\(stem).scales", layout.scaleBytes))
            out.append(("\(stem).biases", layout.biasBytes))
        }

        for layer in 0..<layerCount {
            func name(_ suffix: String) -> String { layerTensor(suffix, layer: layer) }
            plain(name("input_layernorm.weight"), hiddenSize)

            if attentionPattern(atLayer: layer) == .full {
                quant(name("self_attn.q_proj"), rows: queryProjectionRows, cols: hiddenSize,
                      bits: quantBits)
                quant(name("self_attn.k_proj"), rows: keyValueDim, cols: hiddenSize,
                      bits: quantBits)
                quant(name("self_attn.v_proj"), rows: keyValueDim, cols: hiddenSize,
                      bits: quantBits)
                quant(name("self_attn.o_proj"), rows: hiddenSize, cols: queryDim,
                      bits: quantBits)
                plain(name("self_attn.q_norm.weight"), headDim)
                plain(name("self_attn.k_norm.weight"), headDim)
            } else {
                quant(name("linear_attn.in_proj_qkv"), rows: linearConvDim, cols: hiddenSize,
                      bits: quantBits)
                quant(name("linear_attn.in_proj_z"),
                      rows: linearValueHeads * linearValueHeadDim, cols: hiddenSize,
                      bits: quantBits)
                quant(name("linear_attn.in_proj_b"), rows: linearValueHeads, cols: hiddenSize,
                      bits: quantBits)
                quant(name("linear_attn.in_proj_a"), rows: linearValueHeads, cols: hiddenSize,
                      bits: quantBits)
                quant(name("linear_attn.out_proj"), rows: hiddenSize,
                      cols: linearValueHeads * linearValueHeadDim, bits: quantBits)
                // Depthwise: one kernel a channel, and no channel mixing.
                plain(name("linear_attn.conv1d.weight"), linearConvDim * linearConvKernel)
                plain(name("linear_attn.A_log"), linearValueHeads)
                plain(name("linear_attn.dt_bias"), linearValueHeads)
                plain(name("linear_attn.norm.weight"), linearValueHeadDim)
            }

            plain(name("post_attention_layernorm.weight"), hiddenSize)

            if isDenseLayer(layer) {
                // One dense MLP and nothing else: no router, no shared branch, no experts.
                for part in ["gate_proj", "up_proj"] {
                    quant(name("mlp.\(part)"), rows: denseIntermediateSize, cols: hiddenSize,
                          bits: quantBits)
                }
                quant(name("mlp.down_proj"), rows: hiddenSize, cols: denseIntermediateSize,
                      bits: quantBits)
                continue
            }

            // The router: 8-bit in both Qwen builds, BF16 in Hy-MT3's.
            if let routerBits {
                quant(name("mlp.gate"), rows: expertCount, cols: hiddenSize, bits: routerBits)
            } else {
                plain(name("mlp.gate.weight"), expertCount * hiddenSize)
            }
            if case .sigmoidWithBias = routerScoring {
                // F32, four bytes an expert, not the two `plain` assumes.
                out.append((name("mlp.gate.e_score_correction_bias"), expertCount * 4))
            }
            if sharedExpertGated {
                quant(name("mlp.shared_expert_gate"), rows: 1, cols: hiddenSize, bits: gateBits)
            }
            for part in ["gate_proj", "up_proj"] {
                quant(name("\(sharedExpertStem).\(part)"), rows: sharedExpertIntermediateSize,
                      cols: hiddenSize, bits: quantBits)
            }
            quant(name("\(sharedExpertStem).down_proj"), rows: hiddenSize,
                  cols: sharedExpertIntermediateSize, bits: quantBits)
        }

        plain(finalNormTensor, hiddenSize)
        // Both, because the embeddings are not tied.
        quant(embeddingStem, rows: vocabSize, cols: hiddenSize, bits: quantBits)
        quant(headStem, rows: vocabSize, cols: hiddenSize, bits: quantBits)
        return out
    }

    /// The checkpoint's names for one layer's experts, in blob order.
    ///
    /// `switch_mlp` rather than Gemma's `switch_glu`, and the same three matrices.
    public func expertTensors(layer: Int) -> [(stem: String, rows: Int, cols: Int)] {
        let stem = layerTensor("mlp.switch_mlp", layer: layer)
        return [
            ("\(stem).gate_proj", moeIntermediateSize, hiddenSize),
            ("\(stem).up_proj", moeIntermediateSize, hiddenSize),
            ("\(stem).down_proj", hiddenSize, moeIntermediateSize),
        ]
    }
}

/// The shape of a recurrent layer, as the descriptor reports it.
///
/// Deliberately a plain description in `HydraCore` rather than the `RecurrentGeometry` the
/// Metal side builds its buffers from: the core module knows shapes and the runtime knows
/// buffers, and this is the seam between them (D-023).
public struct RecurrentGeometryDescription: Sendable, Equatable {
    public let valueHeads: Int
    public let keyHeads: Int
    public let keyDim: Int
    public let valueDim: Int
    public let convDim: Int
    public let convKernel: Int

    public init(
        valueHeads: Int, keyHeads: Int, keyDim: Int, valueDim: Int,
        convDim: Int, convKernel: Int
    ) {
        self.valueHeads = valueHeads
        self.keyHeads = keyHeads
        self.keyDim = keyDim
        self.valueDim = valueDim
        self.convDim = convDim
        self.convKernel = convKernel
    }
}
