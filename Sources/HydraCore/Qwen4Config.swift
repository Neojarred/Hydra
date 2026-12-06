import Foundation

/// What Qwen 4 adds to the Qwen 3.6 shape (D-030).
///
/// Transcribed from `text_config` in `unsloth/Qwen4-35B-A3B-MLX-4bit` and from mlx-lm's
/// `qwen4_exp` model, whose tensor layout that build uses. Three mechanisms, each with its own
/// group of fields:
///
/// - **The hyper-connection.** The residual is four streams of the hidden size, 8192 floats,
///   and every sublayer reads a learned mix of them and writes back into each with its own
///   weight. There is no input norm, no post-attention norm and no final norm: the mix
///   normalizes.
/// - **The engram** at one layer: sixteen hash tables of about ten million rows, indexed by
///   the last two and three tokens, gated into the streams. 11.5 GB at 4 bits, read sixteen
///   rows a token, so it lives on disk.
/// - **The indexer**, which past 2048 tokens of context picks 512 blocks of four keys for
///   each attention layer to read instead of all of them.
public struct Qwen4Extras: Sendable, Equatable {

    /// `hc_count` and `hc_lowrank`.
    public let hyperStreams: Int
    public let hyperRank: Int

    /// The layers with an engram, **zero-based**. The config's `ple_layer_ids` counts from one,
    /// so its `[2]` is layer 1 here.
    public let engramLayers: [Int]
    public let ngramSize: Int
    public let headsPerNgram: Int
    public let ngramVocabularyBase: Int
    /// Not in `config.json`; the reference's default.
    public let ngramSeed: UInt64
    /// The token the hash treats as "no earlier token": `text_config.eos_token_id`.
    public let ngramEndToken: Int
    public let engramEmbedDim: Int
    public let engramConvKernel: Int
    /// The engram tables' quantization in the published build.
    public let engramBits: Int

    public let indexerHeads: Int
    public let indexerHeadDim: Int
    /// Tokens of context below which every key is read: the indexer only selects past it.
    public let indexerBudget: Int
    /// Keys a block: the indexer scores blocks, not tokens.
    public let indexerCompressRatio: Int

    /// The multi-token prediction layer rather than the model (D-030): one attention layer
    /// under `mtp.`, no engram, no embedding and no head of its own, and the two projections
    /// that fuse the model's hidden state with the next token's embedding.
    public let drafter: Bool

    public init(
        hyperStreams: Int = 4, hyperRank: Int = 256,
        engramLayers: [Int] = [1], ngramSize: Int = 3, headsPerNgram: Int = 8,
        ngramVocabularyBase: Int = 10_000_000, ngramSeed: UInt64 = 1234,
        ngramEndToken: Int = 248_044, engramEmbedDim: Int = 2048, engramConvKernel: Int = 4,
        engramBits: Int = 4,
        indexerHeads: Int = 4, indexerHeadDim: Int = 128, indexerBudget: Int = 2048,
        indexerCompressRatio: Int = 4, drafter: Bool = false
    ) {
        self.hyperStreams = hyperStreams
        self.hyperRank = hyperRank
        self.engramLayers = engramLayers
        self.ngramSize = ngramSize
        self.headsPerNgram = headsPerNgram
        self.ngramVocabularyBase = ngramVocabularyBase
        self.ngramSeed = ngramSeed
        self.ngramEndToken = ngramEndToken
        self.engramEmbedDim = engramEmbedDim
        self.engramConvKernel = engramConvKernel
        self.engramBits = engramBits
        self.indexerHeads = indexerHeads
        self.indexerHeadDim = indexerHeadDim
        self.indexerBudget = indexerBudget
        self.indexerCompressRatio = indexerCompressRatio
        self.drafter = drafter
    }

    // MARK: - Derived

    /// Rows `input_mix_weight_down` emits: the low-rank mix, then one inject logit a stream.
    public var hyperDownRows: Int { hyperRank + hyperStreams }

    /// Sixteen at the published shape: eight heads for the bigram, eight for the trigram.
    public var ngramHeads: Int { (ngramSize - 1) * headsPerNgram }
    public var ngramHeadDim: Int { engramEmbedDim / ngramHeads }

    /// The engram's short convolution reaches back `(kernel - 1) · dilation` tokens, the
    /// dilation being the n-gram size: nine at the published shape.
    public var engramConvHistory: Int { (engramConvKernel - 1) * ngramSize }

    /// Blocks the indexer keeps: 512 at the published shape.
    public var indexerBlockTopK: Int { indexerBudget / indexerCompressRatio }

    /// `index_qk_proj`'s rows: the query heads and the one key head.
    public var indexerProjectionRows: Int { (indexerHeads + 1) * indexerHeadDim }

    /// The `index`-th engram layer, counted among engram layers.
    public func engramIndex(ofLayer layer: Int) -> Int? { engramLayers.firstIndex(of: layer) }

    /// Each head's table size: the `g + 1`-th prime at or above the base, `g` counting heads
    /// across every engram layer. Ten million and nineteen first, at the published shape.
    public func tableSizes(engramIndex: Int) -> [Int] {
        var sizes: [Int] = []
        var p = ngramVocabularyBase - 1
        let first = engramIndex * ngramHeads
        for g in 0..<(first + ngramHeads) {
            p += 1
            while !Self.isPrime(p) { p += 1 }
            if g >= first { sizes.append(p) }
        }
        return sizes
    }

    /// The hash's odd multipliers, one per n-gram position, small enough that a token times
    /// one fits in 63 bits. `_ngram_multipliers` in the reference.
    public func multipliers(engramIndex: Int, vocabSize: Int) -> [UInt64] {
        let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
        let half = max(1, UInt64(Int64.max) / UInt64(max(vocabSize, 1)) / 2)
        let seed = ngramSeed &+ 10_007 &* UInt64(engramIndex)
        return (0..<ngramSize).map { i in
            2 * (Self.splitmix64(seed &+ gamma &* UInt64(i + 1)) % half) + 1
        }
    }

    /// The row each head reads for one token, from the token and the two before it.
    ///
    /// `history` holds the previous `ngramSize - 1` tokens, oldest first, the end token where
    /// there are none. An older token past an end token reads as the end token: a document
    /// boundary cuts the n-gram (`_shift_right_ignore_eos`).
    public func rows(
        token: Int, history: [Int], sizes: [Int], multipliers: [UInt64]
    ) -> [Int] {
        precondition(history.count == ngramSize - 1 && sizes.count == ngramHeads)
        var tokens = [UInt64(token), UInt64(history[history.count - 1])]
        for s in 2..<ngramSize {
            let older = history[history.count - s]
            tokens.append(tokens[s - 1] == UInt64(ngramEndToken) ? UInt64(ngramEndToken) : UInt64(older))
        }
        var mixed = tokens[0] &* multipliers[0]
        var out: [Int] = []
        out.reserveCapacity(ngramHeads)
        for s in 1..<ngramSize {
            mixed ^= tokens[s] &* multipliers[s]
            for h in 0..<headsPerNgram {
                let size = UInt64(sizes[(s - 1) * headsPerNgram + h])
                out.append(Int(mixed % size))
            }
        }
        return out
    }

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var v = value &+ 0x9E37_79B9_7F4A_7C15
        v = (v ^ (v >> 30)) &* 0xBF58_476D_1CE4_E5B9
        v = (v ^ (v >> 27)) &* 0x94D0_49BB_1331_11EB
        return v ^ (v >> 31)
    }

    static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }
}

// MARK: - The engram file

/// Where each engram table lives in `engram.bin`.
///
/// One table after another, each as the checkpoint stores it: the packed rows, then the
/// scales, then the biases, every part page-aligned. Not interleaved by row, because a row is
/// read sixteen at a time from sixteen different tables, so locality inside a table buys
/// nothing and a contiguous copy installs with one write a part.
public struct Qwen4EngramLayout: Sendable, Equatable {

    public struct Table: Sendable, Equatable {
        public let layer: Int
        public let head: Int
        public let rows: Int
        public let quantization: MLXAffineLayout
        public let weightsOffset: Int
        public let scalesOffset: Int
        public let biasesOffset: Int
    }

    public let tables: [Table]
    public let byteCount: Int

    public init(config: Qwen35MoeConfig, extras: Qwen4Extras) {
        var cursor = 0
        var tables: [Table] = []
        func place(_ bytes: Int) -> Int {
            cursor = alignUp(cursor, to: ExpertBlobLayout.pageAlignment)
            defer { cursor += bytes }
            return cursor
        }
        for (index, layer) in extras.engramLayers.enumerated() {
            for (head, rows) in extras.tableSizes(engramIndex: index).enumerated() {
                let q = MLXAffineLayout(
                    bits: extras.engramBits, groupSize: config.groupSize,
                    rows: rows, cols: extras.ngramHeadDim)
                let w = place(q.weightBytes)
                let s = place(q.scaleBytes)
                let b = place(q.biasBytes)
                tables.append(Table(
                    layer: layer, head: head, rows: rows, quantization: q,
                    weightsOffset: w, scalesOffset: s, biasesOffset: b))
            }
        }
        self.tables = tables
        self.byteCount = alignUp(cursor, to: ExpertBlobLayout.pageAlignment)
    }

    /// The tables of one engram layer, head order.
    public func tables(layer: Int) -> [Table] { tables.filter { $0.layer == layer } }
}

// MARK: - Presets and inventory

extension Qwen35MoeConfig {

    /// `unsloth/Qwen4-35B-A3B-MLX-4bit`: experts' gate and up at 4 bits and down at 5, every
    /// other projection at 8, the router and every norm BF16, the engram at 4. Checked against
    /// the shard headers, not inferred from the config's `bits: 4`.
    public static let qwen4A3BQ4 = Qwen35MoeConfig(
        name: "Qwen4 35B-A3B", layerCount: 40, hiddenSize: 2048, vocabSize: 248_320,
        rmsNormEps: 1e-6, maxPositionEmbeddings: 1_048_576, fullAttentionInterval: 4,
        attentionHeadCount: 16, keyValueHeadCount: 2, headDim: 256, partialRotaryFactor: 0.25,
        ropeTheta: 10_000_000, attentionOutputGate: true,
        linearKeyHeads: 16, linearValueHeads: 32, linearKeyHeadDim: 128, linearValueHeadDim: 128,
        linearConvKernel: 4, expertCount: 256, expertsPerToken: 8, moeIntermediateSize: 512,
        sharedExpertIntermediateSize: 512, quantBits: 4, gateBits: 8, groupSize: 64,
        family: .qwen4, routerScoring: .softmax, sharedExpertGated: true,
        routerIsBF16: true, residentBits: 8, expertDownBits: 5, qwen4: Qwen4Extras())

    /// A miniature of Qwen 4 for tests: two streams of 64, an engram at layer 1 with small
    /// tables, an indexer whose budget a short test can exceed.
    /// Qwen 4's multi-token prediction layer, as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` ships
    /// it: one attention layer of the model's own shape, its experts 4-bit throughout, the rest
    /// 8-bit (D-030). Installed beside the model, in its `mtp` folder.
    public static let qwen4A3BMTP = Qwen35MoeConfig(
        name: "Qwen4 35B-A3B MTP", layerCount: 1, hiddenSize: 2048, vocabSize: 248_320,
        rmsNormEps: 1e-6, maxPositionEmbeddings: 1_048_576, fullAttentionInterval: 1,
        attentionHeadCount: 16, keyValueHeadCount: 2, headDim: 256, partialRotaryFactor: 0.25,
        ropeTheta: 10_000_000, attentionOutputGate: true,
        linearKeyHeads: 16, linearValueHeads: 32, linearKeyHeadDim: 128, linearValueHeadDim: 128,
        linearConvKernel: 4, expertCount: 256, expertsPerToken: 8, moeIntermediateSize: 512,
        sharedExpertIntermediateSize: 512, quantBits: 4, gateBits: 8, groupSize: 64,
        family: .qwen4, routerScoring: .softmax, sharedExpertGated: true,
        routerIsBF16: true, residentBits: 8, expertDownBits: 4,
        qwen4: Qwen4Extras(engramLayers: [], drafter: true))

    public static let qwen4Tiny = Qwen35MoeConfig(
        name: "Qwen4 tiny", layerCount: 4, hiddenSize: 64, vocabSize: 256,
        maxPositionEmbeddings: 512, attentionHeadCount: 4, keyValueHeadCount: 2, headDim: 32,
        linearKeyHeads: 2, linearValueHeads: 4, linearKeyHeadDim: 16, linearValueHeadDim: 16,
        expertCount: 8, expertsPerToken: 2, moeIntermediateSize: 32,
        sharedExpertIntermediateSize: 32, quantBits: 4, gateBits: 8, groupSize: 32,
        family: .qwen4, routerIsBF16: true, residentBits: 8, expertDownBits: 5,
        qwen4: Qwen4Extras(
            hyperStreams: 4, hyperRank: 32, engramLayers: [1], ngramSize: 3, headsPerNgram: 2,
            ngramVocabularyBase: 101, ngramEndToken: 255, engramEmbedDim: 128,
            engramConvKernel: 4, engramBits: 4, indexerHeads: 2, indexerHeadDim: 32,
            indexerBudget: 16, indexerCompressRatio: 4))

    /// The streams' width, 8192 at the published shape.
    public var hyperDim: Int { (qwen4?.hyperStreams ?? 1) * hiddenSize }

    public var engramLayout: Qwen4EngramLayout? {
        guard let qwen4, !qwen4.engramLayers.isEmpty else { return nil }
        return Qwen4EngramLayout(config: self, extras: qwen4)
    }

    /// The final mixer's stem: the only hyper-connection with no inject rows.
    public var hyperMixerStem: String { "\(tensorPrefix).hyper_connection_mixer" }

    func qwen4ResidentTensors(_ extras: Qwen4Extras) -> [(name: String, byteCount: Int)] {
        var out: [(name: String, byteCount: Int)] = []
        let bits = residentBits

        func plain(_ name: String, _ elements: Int) { out.append((name, elements * 2)) }
        func quant(_ stem: String, rows: Int, cols: Int) {
            let layout = MLXAffineLayout(bits: bits, groupSize: groupSize, rows: rows, cols: cols)
            out.append(("\(stem).weight", layout.weightBytes))
            out.append(("\(stem).scales", layout.scaleBytes))
            out.append(("\(stem).biases", layout.biasBytes))
        }
        func hyper(_ stem: String, injects: Bool) {
            plain("\(stem).hc_norm.weight", hyperDim)
            quant("\(stem).input_mix_weight_down",
                  rows: injects ? extras.hyperDownRows : extras.hyperRank, cols: hyperDim)
            quant("\(stem).input_mix_weight_up", rows: hyperDim, cols: extras.hyperRank)
        }

        for layer in 0..<layerCount {
            func name(_ suffix: String) -> String { layerTensor(suffix, layer: layer) }
            hyper(name("attn_hyper_connection"), injects: true)
            hyper(name("mlp_hyper_connection"), injects: true)

            if extras.engramLayers.contains(layer) {
                // The engram's own projections and norms; its tables go to `engram.bin`.
                quant(name("ple.key_proj"), rows: hyperDim, cols: extras.engramEmbedDim)
                quant(name("ple.value_proj"), rows: hiddenSize, cols: extras.engramEmbedDim)
                plain(name("ple.norm_key.weight"), hyperDim)
                plain(name("ple.norm_query.weight"), hyperDim)
                plain(name("ple.norm_conv.weight"), hyperDim)
                plain(name("ple.conv1d.weight"), hyperDim * extras.engramConvKernel)
            }

            if attentionPattern(atLayer: layer) == .full {
                quant(name("self_attn.q_proj"), rows: queryProjectionRows, cols: hiddenSize)
                quant(name("self_attn.k_proj"), rows: keyValueDim, cols: hiddenSize)
                quant(name("self_attn.v_proj"), rows: keyValueDim, cols: hiddenSize)
                quant(name("self_attn.o_proj"), rows: hiddenSize, cols: queryDim)
                plain(name("self_attn.q_norm.weight"), headDim)
                plain(name("self_attn.k_norm.weight"), headDim)
                quant(name("self_attn.indexer.index_qk_proj"),
                      rows: extras.indexerProjectionRows, cols: hiddenSize)
                plain(name("self_attn.indexer.q_layernorm.weight"), extras.indexerHeadDim)
                plain(name("self_attn.indexer.k_layernorm.weight"), extras.indexerHeadDim)
            } else {
                let zDim = linearValueHeads * linearValueHeadDim
                quant(name("linear_attn.in_proj_qkv"), rows: linearConvDim, cols: hiddenSize)
                quant(name("linear_attn.in_proj_z"), rows: zDim, cols: hiddenSize)
                quant(name("linear_attn.in_proj_b"), rows: linearValueHeads, cols: hiddenSize)
                quant(name("linear_attn.in_proj_a"), rows: linearValueHeads, cols: hiddenSize)
                quant(name("linear_attn.out_proj"), rows: hiddenSize, cols: zDim)
                plain(name("linear_attn.conv1d.weight"), linearConvDim * linearConvKernel)
                plain(name("linear_attn.A_log"), linearValueHeads)
                plain(name("linear_attn.dt_bias"), linearValueHeads)
                plain(name("linear_attn.norm.weight"), linearValueHeadDim)
            }

            plain(name("mlp.gate.weight"), expertCount * hiddenSize)
            quant(name("mlp.shared_expert_gate"), rows: 1, cols: hiddenSize)
            quant(name("mlp.shared_expert.gate_proj"), rows: sharedExpertIntermediateSize,
                  cols: hiddenSize)
            quant(name("mlp.shared_expert.up_proj"), rows: sharedExpertIntermediateSize,
                  cols: hiddenSize)
            quant(name("mlp.shared_expert.down_proj"), rows: hiddenSize,
                  cols: sharedExpertIntermediateSize)
        }

        hyper(hyperMixerStem, injects: false)
        if extras.drafter {
            // The model's embedding and head serve the drafter as well; its own are the norms
            // and projections that fuse the two inputs.
            plain("\(tensorPrefix).pre_fc_norm_embedding.weight", hiddenSize)
            plain("\(tensorPrefix).pre_fc_norm_hidden.weight", hyperDim)
            quant("\(tensorPrefix).fc_embedding", rows: hiddenSize, cols: hiddenSize)
            quant("\(tensorPrefix).fc_hidden", rows: hiddenSize, cols: hiddenSize)
            return out
        }
        quant(embeddingStem, rows: vocabSize, cols: hiddenSize)
        quant(headStem, rows: vocabSize, cols: hiddenSize)
        return out
    }

    /// The engram tables' tensor names, in `engram.bin` order.
    public func engramTensorStem(layer: Int, head: Int) -> String {
        layerTensor("ple.ple_embedding.ngram_embedding.\(head)", layer: layer)
    }
}
