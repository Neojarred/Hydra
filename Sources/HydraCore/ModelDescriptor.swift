import Foundation

/// Which family a model belongs to. The one place dispatch happens (D-023).
public enum ModelArchitecture: String, Sendable, Codable, CaseIterable {
    case gptOss = "gpt-oss"
    case gemma4 = "gemma-4"
    case qwen35Moe = "qwen-3.5-moe"
    /// Tencent's Hy-MT3 translation models, `hy_v3`. Run by the Qwen family's blocks with
    /// different knobs (D-028), and its own case because the tokenizer, the prompt and the
    /// product around it are its own.
    case hyMT3 = "hy-mt3"
    /// Qwen 4 (`qwen4_moe`): Qwen 3.6's blocks inside a four-stream hyper-connection, with an
    /// n-gram engram at one layer and block-sparse attention (D-030). Its own case because the
    /// prompt format, the reasoning control and the install are its own.
    case qwen4 = "qwen-4"

    public var label: String {
        switch self {
        case .gptOss: return "GPT-OSS"
        case .gemma4: return "Gemma 4"
        case .qwen35Moe: return "Qwen 3.5/3.6 MoE"
        case .hyMT3: return "Hy-MT3"
        case .qwen4: return "Qwen 4"
        }
    }

    /// A model that translates and does nothing else. It has no system prompt, no tools and
    /// no reasoning, and every request to it is one text and one target language.
    public var isTranslator: Bool { self == .hyMT3 }
}

/// The attention geometry of one layer.
///
/// Uniform across layers in GPT-OSS and **not** in Gemma 4, whose full-attention layers carry a
/// different head dimension and key/value head count from its sliding ones, so `q_proj` has a
/// different shape depending on the layer. Anything derived from this must be asked for per
/// layer, never taken once and reused.
public struct AttentionGeometry: Sendable, Equatable {
    public let headDim: Int
    public let attentionHeadCount: Int
    public let keyValueHeadCount: Int

    public init(headDim: Int, attentionHeadCount: Int, keyValueHeadCount: Int) {
        self.headDim = headDim
        self.attentionHeadCount = attentionHeadCount
        self.keyValueHeadCount = keyValueHeadCount
    }

    /// The GQA group: how many query heads share one key/value head.
    public var groupedQueryFactor: Int { attentionHeadCount / keyValueHeadCount }
    public var queryDim: Int { attentionHeadCount * headDim }
    public var keyValueDim: Int { keyValueHeadCount * headDim }
}

/// What every consumer that **sizes** things needs to know about a model, whatever it is.
///
/// The dividing line, from D-023: this contract holds what is shared in *kind*, a layer count
/// is a layer count, and never what is shared only in *shape*. It deliberately says nothing
/// about what is inside an expert blob, how a layer computes, or how a prompt is written. Those
/// differ in ways that would make one model declare another's fields, which is how a BF16
/// checkpoint ends up with an imaginary scales tensor.
///
/// `HydraLayout`, `MemoryBudget` and the slot cache consume this. The kernels do not.
public protocol ModelDescriptor: Sendable {

    var architecture: ModelArchitecture { get }
    var name: String { get }

    /// The sampling settings this model's publisher recommends. Declared **in the protocol**,
    /// not only in the extension below: a default that lives solely in an extension is
    /// statically dispatched, so every call through `any ModelDescriptor` would silently take
    /// the fallback and no model's own answer would ever be read.
    var samplingDefaults: SamplingDefaults { get }

    var layerCount: Int { get }
    var hiddenSize: Int { get }
    var vocabSize: Int { get }
    var rmsNormEps: Float { get }
    var maxPositionEmbeddings: Int { get }

    /// Routed experts per layer, and how many are active per token.
    var expertCount: Int { get }
    /// Layers that have experts at all. Every layer, except in a model whose first layers are
    /// dense (Hy-MT3's first is). Declared in the protocol so the override is dispatched.
    var expertLayerCount: Int { get }
    var expertsPerToken: Int { get }

    /// The expert slots per layer this model should be loaded with when nobody chooses.
    ///
    /// Measured per model, because the two models measured disagree in sign (M-079): Gemma 4
    /// decodes 25 % faster at 32 slots than at 8, and Qwen 3.6 is no faster at any count and
    /// slower above 32. Declared in the protocol for the reason `samplingDefaults` is: a value
    /// living only in an extension would be statically dispatched and never read.
    var preferredSlotsPerLayer: Int { get }

    /// The reach of a sliding-attention layer.
    var slidingWindow: Int { get }
    /// Each layer's attention pattern, in order. Read, never derived from the index: GPT-OSS
    /// alternates and Gemma runs five sliding to one full.
    var recurrentStateBytes: Int { get }
    var layerTypes: [AttentionPattern] { get }
    func attentionGeometry(atLayer index: Int) -> AttentionGeometry

    /// One expert's on-disk shape. Three numbers, never its contents.
    var expertBlob: any ExpertBlob { get }

    /// How the experts are stored, as the **source checkpoint** publishes them.
    ///
    /// Recorded, not chosen. GPT-OSS ships MXFP4 because OpenAI trained it that way; Gemma 4
    /// ships BF16, and its QAT sibling will ship `q4_0`. A manifest that hardcoded one value
    /// would make every new format a new branch rather than a new value.
    var expertFormat: String { get }

    /// Every tensor that must be resident, in placement order, with its size.
    var residentTensors: [(name: String, byteCount: Int)] { get }

    /// The size of a separate embedding file, or **zero when the embedding is resident**
    /// because it is tied to the output head.
    var embeddingFileBytes: Int { get }

    /// Other files the install writes and nothing maps whole: Qwen 4's `engram.bin`. Zero by
    /// default. Counted in `installedBytes`, which is what the catalogue checks disk space by.
    var auxiliaryFileBytes: Int { get }

    /// The resident tensor holding the embedding, when there is no separate file.
    ///
    /// `nil` for a model that keeps its embedding out of the working set, which is what
    /// GPT-OSS does deliberately: one row is read per token, so wiring down 1.08 GiB would be
    /// waste. Gemma ties it to the output head, so the whole matrix is read every token and
    /// belongs with the resident weights, and the runtime has to be told where.
    var residentEmbeddingTensor: String? { get }
}

extension ModelDescriptor {
    public func attentionPattern(atLayer index: Int) -> AttentionPattern { layerTypes[index] }

    public var fullAttentionLayerCount: Int { layerTypes.count { $0 == .full } }
    public var slidingAttentionLayerCount: Int { layerTypes.count { $0 == .sliding } }

    public var expertSlotBytes: Int { expertBlob.strideBytes }
    public var expertPoolBytes: Int { expertLayerCount * expertCount * expertBlob.sourceBytes }
    public var residentBytes: Int { residentTensors.reduce(0) { $0 + $1.byteCount } }

    /// What lands on disk: the experts, the resident weights, and a separate embedding file
    /// where one exists.
    public var installedBytes: Int {
        expertPoolBytes + residentBytes + embeddingFileBytes + auxiliaryFileBytes
    }

    public var auxiliaryFileBytes: Int { 0 }

    // MARK: - KV cache

    /// The physical rows of a sliding layer's ring: the window, plus one prefill chunk of
    /// margin so a chunk can be written before the oldest rows are needed.
    public var slidingRingRows: Int { slidingWindow + 128 }

    /// KV bytes per token for one layer, keys and values, in FP16.
    ///
    /// **Per layer, and that is the whole point.** GPT-OSS has one attention geometry, so a
    /// single number sufficed and the old formula multiplied it by a layer count. Gemma's
    /// sliding layers carry 8 key/value heads of 256 and its full layers 2 of 512, 8 KiB
    /// against 4 KiB per token, so a model-wide constant would misbudget every layer.
    public func kvBytesPerToken(atLayer index: Int) -> Int {
        // A recurrent layer stores a fixed state and nothing per token, so it contributes
        // nothing here. Answering with the key/value geometry instead would charge every one
        // of Qwen's thirty linear layers for a cache it does not keep, and the budget would
        // grow with the context on layers whose whole point is that it does not (D-027).
        guard attentionPattern(atLayer: index).keepsKeyValueHistory else { return 0 }
        return 2 * attentionGeometry(atLayer: index).keyValueDim * 2
    }

    /// The FP16 KV cache for a given context.
    ///
    /// Full layers hold the whole context; sliding layers hold a fixed ring however long the
    /// conversation runs, which is what keeps a long context affordable. Recurrent layers hold
    /// no history at all and are counted by `recurrentStateBytes`.
    public func kvCacheBytes(contextLength: Int) -> Int {
        (0..<layerCount).reduce(0) { total, layer in
            let rows = layerTypes[layer] == .full ? contextLength : slidingRingRows
            return total + kvBytesPerToken(atLayer: layer) * rows
        }
    }

    /// The fixed state a recurrent layer carries, in bytes, independent of the context.
    ///
    /// Zero for a model with no linear attention. Separate from `kvCacheBytes` because it does
    /// not scale with anything: the reason Qwen's long context is cheap is that thirty of its
    /// forty layers pay this once instead of growing.
    ///
    /// Defaulted to zero rather than left to each conformer, so an architecture that gains
    /// recurrent layers has to override it deliberately.
    public var recurrentStateBytes: Int { 0 }

    public var expertLayerCount: Int { layerCount }

    /// The minimum unless a model has been measured to want more: one slot per selected expert.
    public var preferredSlotsPerLayer: Int { expertsPerToken }

    // MARK: - Per-token volumes

    /// The bytes the GPU must move to decode one token, a perfect expert cache included: the
    /// selected experts' weights are read whatever happens.
    public var gpuBytesPerDecodedToken: Int {
        residentBytes + expertLayerCount * expertsPerToken * expertBlob.sourceBytes
    }

    /// The bytes to read from SSD for one token, as a function of the cache hit rate.
    public func diskBytesPerDecodedToken(cacheHitRate: Double) -> Int {
        let all = expertLayerCount * expertsPerToken * expertBlob.sourceBytes
        return Int(Double(all) * min(max(1.0 - cacheHitRate, 0), 1))
    }
}

// MARK: - Conformances

extension GptOssConfig: ModelDescriptor {
    public var architecture: ModelArchitecture { .gptOss }
    public var expertBlob: any ExpertBlob { expertBlobLayout }
    public var expertFormat: String { "mxfp4" }
    public var embeddingFileBytes: Int { embeddingBytes }
    public var residentEmbeddingTensor: String? { nil }

    /// GPT-OSS's resident tensors: the layers in execution order, the final norm, then the LM
    /// head, the largest block, and read once per token.
    public var residentTensors: [(name: String, byteCount: Int)] {
        var out: [(name: String, byteCount: Int)] = []
        for layer in 0..<layerCount {
            for entry in Self.residentTensorNames(layer: layer) {
                out.append((entry.name, entry.bytes(self)))
            }
        }
        out.append(("model.norm.weight", 2 * hiddenSize))
        out.append(("lm_head.weight", lmHeadBytes))
        return out
    }
}

extension Gemma4MLXConfig: ModelDescriptor {
    /// The same architecture as the BF16 build, it is the *encoding* that differs, and
    /// `expertFormat` is what carries that (D-023: recorded, not chosen).
    public var architecture: ModelArchitecture { .gemma4 }
    public var expertFormat: String { "mlx-affine-\(quantBits)bit-g\(groupSize)" }

    public var name: String { base.name + " (MLX 4-bit)" }
    /// Quantizing changes the encoding, not what the model asks to be sampled with.
    public var samplingDefaults: SamplingDefaults { base.samplingDefaults }
    public var layerCount: Int { base.layerCount }
    public var hiddenSize: Int { base.hiddenSize }
    public var vocabSize: Int { base.vocabSize }
    public var rmsNormEps: Float { base.rmsNormEps }
    public var maxPositionEmbeddings: Int { base.maxPositionEmbeddings }
    public var expertCount: Int { base.expertCount }
    public var expertsPerToken: Int { base.expertsPerToken }
    public var preferredSlotsPerLayer: Int { base.preferredSlotsPerLayer }
    public var slidingWindow: Int { base.slidingWindow }
    public var layerTypes: [AttentionPattern] { base.layerTypes }
    public func attentionGeometry(atLayer index: Int) -> AttentionGeometry {
        base.attentionGeometry(atLayer: index)
    }

    public var expertBlob: any ExpertBlob { expertBlobLayout }
    /// Tied to the output head, so no separate file, as in the BF16 build.
    public var embeddingFileBytes: Int { 0 }
    public var residentEmbeddingTensor: String? { embeddingTensor }
}

extension Gemma4Config: ModelDescriptor {
    public var architecture: ModelArchitecture { .gemma4 }
    public var expertBlob: any ExpertBlob { expertBlobLayout }
    /// As published. The QAT sibling will report `q4_0` here and change nothing else.
    public var expertFormat: String { "bf16" }
    /// Tied to the output head, so the embedding is a resident tensor and no separate file
    /// exists.
    public var embeddingFileBytes: Int { 0 }
    public var residentEmbeddingTensor: String? { "model.language_model.embed_tokens.weight" }
}

/// The sampling settings a model's own publisher recommends.
///
/// **Recorded, not chosen**, in the same sense as `expertQuantization`. Every checkpoint ships a
/// `generation_config.json`, and the two that have a model card asking for more say so there.
/// Hydra ran one set of numbers for all three models, GPT-OSS's, and then the app layered a
/// second set on top of that; neither matched what any model asked for, and for Qwen the
/// mismatch produced visible repetition (M-069).
///
/// This lives in `HydraCore` and holds no Metal types, so the runtime can read a model's
/// recommendation without `HydraCore` learning what a sampler is (D-002).
public struct SamplingDefaults: Sendable, Equatable {
    public var temperature: Float
    public var topP: Float
    /// Zero disables the top-k truncation entirely.
    public var topK: Int
    /// Subtracted from the logit of any token already emitted. Zero disables it.
    public var presencePenalty: Float
    /// Subtracted once **per prior emission**, where `presencePenalty` is subtracted once
    /// however many there have been.
    ///
    /// The only field here that no model card specifies, and therefore the only one that needs
    /// a reason. A flat penalty is paid once: a model that has emitted the same token four
    /// hundred times still owes the 1.5 it owed after the first, so if the logit gap driving a
    /// loop was ever wider than that, nothing in the sampler closes it. A count-proportional
    /// term escalates and the loop breaks itself.
    public var frequencyPenalty: Float
    /// How far back both penalties look. Zero is the whole generation, which is what the model
    /// cards mean.
    public var repeatWindow: Int

    public init(
        temperature: Float = 1.0, topP: Float = 1.0, topK: Int = 0, presencePenalty: Float = 0,
        frequencyPenalty: Float = 0, repeatWindow: Int = 0
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.presencePenalty = presencePenalty
        self.frequencyPenalty = frequencyPenalty
        self.repeatWindow = repeatWindow
    }

    /// The untruncated distribution: no top-k, no top-p, no penalty.
    ///
    /// GPT-OSS's `generation_config.json` carries no sampling fields at all, which is a
    /// statement rather than an omission: OpenAI recommends the raw distribution. So this is
    /// both the fallback and GPT-OSS's actual answer.
    public static let untruncated = SamplingDefaults()
}

extension ModelDescriptor {
    /// Defaults to the untruncated distribution, which is right for GPT-OSS and wrong for the
    /// models that publish something tighter. Those override it.
    public var samplingDefaults: SamplingDefaults { .untruncated }
}
