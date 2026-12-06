import Foundation
import HydraCore
import HydraFormat
import HydraInstall
import Metal
import Testing

@testable import HydraMetal

/// Speculative decoding on the Qwen runners: verify a batch, keep a prefix, carry on.
///
/// What can go wrong is quiet. A recurrent state restored from the wrong token's snapshot, a
/// convolution window left one token ahead, Qwen 4's engram history or indexer ring holding a
/// rejected token's rows: each gives a model that runs and answers, slightly differently from
/// the one that never guessed. So the test is the comparison with that model, for every prefix
/// a four-token verification can keep, on both architectures.
@Suite("Qwen speculative decoding on GPU")
struct QwenSpeculationTests {

    private let fixture = QwenFixture()

    private func runner(
        _ installed: URL, config: Qwen35MoeConfig, context: MetalContext
    ) throws -> Qwen35MoeRunner {
        let mapping = try ModelMapping(root: installed, model: config, device: context.device)
        let cache = ExpertSlotCache(
            root: installed, model: config, slotsPerLayer: config.expertsPerToken,
            device: context.device)
        return try Qwen35MoeRunner(
            config: config, context: context, mapping: mapping, expertCache: cache,
            contextLength: 64, prefillChunk: 8)
    }

    private func worst(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).reduce(0) { max($0, abs($1.0 - $1.1)) }
    }

    /// Keeps `accepted` of four verified tokens, then decodes two more, against a runner that
    /// decoded the kept tokens one at a time. The verification's rows are compared too, since
    /// they are what the sampler reads.
    private func settlesLikeDecoding(config: Qwen35MoeConfig, prompt: [Int]) async throws {
        let root = try fixture.temporary()
        defer { try? FileManager.default.removeItem(at: root) }
        let installed = try await fixture.install(at: root, config: config)
        let context = try MetalContext()
        let batch = [17, 42, 9, 133]
        let after = [61, 7]

        for accepted in 1...batch.count {
            let speculative = try runner(installed, config: config, context: context)
            try speculative.prefill(tokens: prompt)
            let rows = try speculative.verifySpeculatively(tokens: batch).map { Array($0) }
            speculative.settle(accepted: accepted)
            #expect(speculative.position == prompt.count + accepted)

            let plain = try runner(installed, config: config, context: context)
            try plain.prefill(tokens: prompt)
            for (index, token) in batch.prefix(accepted).enumerated() {
                let row = Array(try plain.forward(token: token))
                #expect(worst(row, rows[index]) < 2e-3, "row \(index), accepted \(accepted)")
            }

            for token in after {
                let a = Array(try speculative.forward(token: token))
                let b = Array(try plain.forward(token: token))
                #expect(
                    worst(a, b) < 2e-3,
                    "\(config.name): accepted \(accepted), then \(token): \(worst(a, b))")
            }
        }
    }

    @Test("Qwen 3.6: settling after any prefix leaves the state decoding would")
    func qwen36Settles() async throws {
        try await settlesLikeDecoding(config: .tiny, prompt: [5, 8, 13, 21, 34])
    }

    /// Thirteen tokens, so the verification straddles an indexer block (positions 13 to 16)
    /// and the ring holds rows of the block before it that a rejected token would overwrite.
    @Test("Qwen 4: settling after any prefix leaves the state decoding would")
    func qwen4Settles() async throws {
        try await settlesLikeDecoding(
            config: .qwen4Tiny, prompt: [5, 8, 13, 21, 34, 55, 89, 144, 233, 3, 77, 255, 10])
    }

    /// Greedy generation through `step`, with guesses that are sometimes right and sometimes
    /// wrong, emits the same tokens as plain greedy decoding.
    @Test("Greedy generation with guesses matches plain greedy decoding")
    func stepMatchesPlainDecoding() async throws {
        let config = Qwen35MoeConfig.qwen4Tiny
        let root = try fixture.temporary()
        defer { try? FileManager.default.removeItem(at: root) }
        let installed = try await fixture.install(at: root, config: config)
        let context = try MetalContext()
        let prompt = [5, 8, 13, 21, 34, 55]
        let greedy = ModelRunner.Sampling(temperature: 0)
        let count = 20

        let plain = try runner(installed, config: config, context: context)
        var distribution = try plain.prefill(tokens: prompt)
        var reference: [Int] = []
        for _ in 0..<count {
            let token = plain.sample(from: distribution, using: greedy)
            reference.append(token)
            distribution = try plain.forward(token: token)
        }

        let speculative = try runner(installed, config: config, context: context)
        distribution = try speculative.prefill(tokens: prompt)
        var produced: [Int] = []
        var round = 0
        while produced.count < count {
            // Right for a few tokens, then wrong, in a pattern that moves with the round.
            let at = produced.count
            let draft = (0..<4).map { offset -> Int in
                let index = at + offset
                guard index < reference.count else { return 1 }
                return offset < 1 + round % 4 ? reference[index] : (reference[index] + 1) % 250
            }
            let outcome = try speculative.step(from: distribution, draft: draft, sampling: greedy)
            produced += outcome.tokens
            distribution = outcome.next
            round += 1
        }
        #expect(Array(produced.prefix(count)) == reference)
    }

    // MARK: - The prediction layer

    /// A miniature of Qwen 4's prediction layer: one attending layer of `qwen4Tiny`'s shape.
    static let tinyDrafter = Qwen35MoeConfig(
        name: "Qwen4 tiny MTP", layerCount: 1, hiddenSize: 64, vocabSize: 256,
        maxPositionEmbeddings: 512, fullAttentionInterval: 1, attentionHeadCount: 4,
        keyValueHeadCount: 2, headDim: 32,
        linearKeyHeads: 2, linearValueHeads: 4, linearKeyHeadDim: 16, linearValueHeadDim: 16,
        expertCount: 8, expertsPerToken: 2, moeIntermediateSize: 32,
        sharedExpertIntermediateSize: 32, quantBits: 4, gateBits: 8, groupSize: 32,
        family: .qwen4, routerIsBF16: true, residentBits: 8, expertDownBits: 5,
        qwen4: Qwen4Extras(
            hyperStreams: 4, hyperRank: 32, engramLayers: [], ngramSize: 3, headsPerNgram: 2,
            ngramVocabularyBase: 101, ngramEndToken: 255, engramEmbedDim: 128,
            engramConvKernel: 4, engramBits: 4, indexerHeads: 2, indexerHeadDim: 32,
            indexerBudget: 16, indexerCompressRatio: 4, drafter: true))

    private func drafting(
        _ installed: URL, layer: URL, context: MetalContext
    ) throws -> (Qwen35MoeRunner, Qwen4Drafter) {
        let model = try runner(installed, config: .qwen4Tiny, context: context)
        let drafter = try Qwen4Drafter(
            model: model, root: layer, config: Self.tinyDrafter,
            slotsPerLayer: Self.tinyDrafter.expertsPerToken, prefillChunk: 8)
        drafter.flushThreshold = 3
        model.drafter = drafter
        return (model, drafter)
    }

    /// The drafter follows the model through prefills, batched verifications that keep part of
    /// what they checked, its own taken-back guesses and a rewind, and ends where a drafter
    /// that watched the same tokens read one at a time ends: the same guesses. Generation
    /// with its guesses is plain greedy decoding.
    @Test("The prediction layer follows the model through speculation and rewinds")
    func drafterFollows() async throws {
        let root = try fixture.temporary()
        defer { try? FileManager.default.removeItem(at: root) }
        let installed = try await fixture.install(at: root, config: .qwen4Tiny)
        let layer = try await fixture.install(
            at: root.appending(path: "mtp"), config: Self.tinyDrafter)
        let context = try MetalContext()
        let prompt = [5, 8, 13, 21, 34, 55, 89, 144, 233]
        let greedy = ModelRunner.Sampling(temperature: 0)
        let count = 16

        let plain = try runner(installed, config: .qwen4Tiny, context: context)
        var distribution = try plain.prefill(tokens: prompt)
        var reference: [Int] = []
        for _ in 0..<count {
            let token = plain.sample(from: distribution, using: greedy)
            reference.append(token)
            distribution = try plain.forward(token: token)
        }

        // Speculating, with the drafter's guesses.
        let (model, drafter) = try drafting(installed, layer: layer, context: context)
        distribution = try model.prefill(tokens: prompt)
        var produced: [Int] = []
        while produced.count < count {
            let outcome = try model.step(from: distribution, draft: [], sampling: greedy)
            produced += outcome.tokens
            distribution = outcome.next
        }
        #expect(Array(produced.prefix(count)) == reference)
        #expect(model.speculationStatistics.verifications > 0)
        #expect(!drafter.lost)

        // The same tokens one at a time, then the same question to both drafters.
        let (watcher, slow) = try drafting(installed, layer: layer, context: context)
        try watcher.prefill(tokens: prompt)
        for token in produced { try watcher.forward(token: token) }
        #expect(watcher.position == model.position)
        let a = try drafter.draft(first: 42, count: 3)
        let b = try slow.draft(first: 42, count: 3)
        #expect(a == b, "after speculation: \(a) and \(b)")

        // Back to the end of the prompt, and on again by a different path.
        model.rewind(to: prompt.count)
        watcher.rewind(to: prompt.count)
        #expect(!drafter.lost && !slow.lost)
        for token in [61, 7, 99] {
            try model.forward(token: token)
            try watcher.forward(token: token)
        }
        let c = try drafter.draft(first: 17, count: 3)
        let d = try slow.draft(first: 17, count: 3)
        #expect(c == d, "after a rewind: \(c) and \(d)")
        #expect(c.count == 3)
    }
}
