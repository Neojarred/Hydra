import Foundation
import HydraCore
import HydraFormat
import HydraInstall
import Metal
import Testing

@testable import HydraMetal

/// Qwen 4 end to end, from a synthetic checkpoint through the real install plan to logits.
///
/// The kernels are checked one by one against the reference in `Qwen4KernelTests`. These check
/// the wiring around them, where a mistake still produces finite numbers: the engram's rows
/// read for the wrong history, a hyper-connection's inject applied to the wrong sublayer, the
/// indexer's ring overwritten before a block is pooled, state that does not rewind with the
/// recurrent layers. Prefill and decoding take different routes through all of it, so their
/// agreement is the test.
@Suite("Qwen 4 model on GPU")
struct Qwen4ModelTests {

    private let config = Qwen35MoeConfig.qwen4Tiny
    private let fixture = QwenFixture()

    private func runner(
        _ installed: URL, context: MetalContext, chunk: Int = 4, contextLength: Int = 64
    ) throws -> Qwen35MoeRunner {
        let mapping = try ModelMapping(root: installed, model: config, device: context.device)
        let cache = ExpertSlotCache(
            root: installed, model: config, slotsPerLayer: config.expertsPerToken,
            device: context.device)
        return try Qwen35MoeRunner(
            config: config, context: context, mapping: mapping, expertCache: cache,
            contextLength: contextLength, prefillChunk: chunk)
    }

    private func worst(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).reduce(0) { max($0, abs($1.0 - $1.1)) }
    }

    @Test("A synthetic Qwen 4 installs and produces a finite, non-flat distribution")
    func producesADistribution() async throws {
        let root = try fixture.temporary()
        defer { try? FileManager.default.removeItem(at: root) }
        let installed = try await fixture.install(at: root, config: config)
        #expect(FileManager.default.fileExists(
            atPath: installed.appending(path: "engram.bin").path))

        let context = try MetalContext()
        let model = try runner(installed, context: context)
        let logits = Array(try model.prefill(tokens: [3, 17, 42, 9]))
        #expect(logits.count == config.vocabSize)
        #expect(logits.allSatisfy { $0.isFinite })
        #expect((logits.max() ?? 0) - (logits.min() ?? 0) > 1e-3, "a flat distribution")
    }

    /// Chunks of four over ten tokens cross two boundaries, which is where the engram's
    /// convolution history, the n-gram history and the indexer's ring are carried.
    @Test("Chunked prefill matches token-by-token decoding")
    func prefillMatchesDecoding() async throws {
        let root = try fixture.temporary()
        defer { try? FileManager.default.removeItem(at: root) }
        let installed = try await fixture.install(at: root, config: config)
        // 255 is the tiny config's end token, which resets the n-gram's older history.
        let tokens = [4, 9, 2, 255, 7, 21, 3, 18, 5, 11]

        let context = try MetalContext()
        let batched = try runner(installed, context: context)
        let fromPrefill = Array(try batched.prefill(tokens: tokens))

        let stepped = try runner(installed, context: context)
        var last: [Float] = []
        for token in tokens { last = Array(try stepped.forward(token: token)) }

        #expect(worst(fromPrefill, last) < 2e-3)
        #expect(batched.position == stepped.position)
    }

    /// The tiny indexer's budget is sixteen positions, four blocks, so past position twenty a
    /// query reads a selection rather than its whole past. Prefill selects through the batched
    /// path and decoding through the single-token one.
    @Test("Sparse attention agrees between prefill and decoding past the budget")
    func sparseAttentionAgrees() async throws {
        let root = try fixture.temporary()
        defer { try? FileManager.default.removeItem(at: root) }
        let installed = try await fixture.install(at: root, config: config)
        let tokens = (0..<37).map { ($0 * 37 + 11) % 250 }

        let context = try MetalContext()
        let batched = try runner(installed, context: context, chunk: 8)
        let fromPrefill = Array(try batched.prefill(tokens: tokens))

        let stepped = try runner(installed, context: context, chunk: 8)
        var last: [Float] = []
        for token in tokens { last = Array(try stepped.forward(token: token)) }

        #expect(worst(fromPrefill, last) < 2e-3)

        // And the selection is real: the same weights with a budget past the context attend
        // densely, and answer differently. Without this, a selection that silently fell back
        // to dense attention on both paths would pass the comparison above.
        let dense = Qwen35MoeConfig(
            name: "Qwen4 tiny", layerCount: 4, hiddenSize: 64, vocabSize: 256,
            maxPositionEmbeddings: 512, attentionHeadCount: 4, keyValueHeadCount: 2,
            headDim: 32, linearKeyHeads: 2, linearValueHeads: 4, linearKeyHeadDim: 16,
            linearValueHeadDim: 16, expertCount: 8, expertsPerToken: 2,
            moeIntermediateSize: 32, sharedExpertIntermediateSize: 32, quantBits: 4,
            gateBits: 8, groupSize: 32, family: .qwen4, routerIsBF16: true, residentBits: 8,
            expertDownBits: 5,
            qwen4: Qwen4Extras(
                hyperStreams: 4, hyperRank: 32, engramLayers: [1], ngramSize: 3,
                headsPerNgram: 2, ngramVocabularyBase: 101, ngramEndToken: 255,
                engramEmbedDim: 128, engramConvKernel: 4, engramBits: 4, indexerHeads: 2,
                indexerHeadDim: 32, indexerBudget: 1024, indexerCompressRatio: 4))
        let mapping = try ModelMapping(root: installed, model: dense, device: context.device)
        let cache = ExpertSlotCache(
            root: installed, model: dense, slotsPerLayer: dense.expertsPerToken,
            device: context.device)
        let unbudgeted = try Qwen35MoeRunner(
            config: dense, context: context, mapping: mapping, expertCache: cache,
            contextLength: 64, prefillChunk: 8)
        let fromDense = Array(try unbudgeted.prefill(tokens: tokens))
        #expect(worst(fromPrefill, fromDense) > 1e-3, "the budget changed nothing")
    }

    /// A rewind to a checkpoint restores the engram's history, the indexer's partial block and
    /// the n-gram tokens along with the recurrent layers, so the same continuation gives the
    /// same logits as the first time.
    @Test("Rewinding to a checkpoint reproduces the continuation")
    func rewindReproduces() async throws {
        let root = try fixture.temporary()
        defer { try? FileManager.default.removeItem(at: root) }
        let installed = try await fixture.install(at: root, config: config)

        let context = try MetalContext()
        let model = try runner(installed, context: context)
        let prompt = [5, 8, 13, 21, 34, 55]
        try model.prefill(tokens: prompt)
        let continuation = [89, 144, 233, 7, 6]
        var first: [Float] = []
        for token in continuation { first = Array(try model.forward(token: token)) }

        // A different future, then back.
        for token in [1, 2, 3] { try model.forward(token: token, needsLogits: false) }
        #expect(model.canRewind(to: prompt.count))
        model.rewind(to: prompt.count)
        var second: [Float] = []
        for token in continuation { second = Array(try model.forward(token: token)) }

        #expect(worst(first, second) == 0, "the rewound run is not the same computation")
    }
}
