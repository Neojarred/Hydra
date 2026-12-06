import Foundation
import Metal
import Testing

@testable import HydraMetal

/// Hy-MT3's router: experts chosen on `sigmoid(logit) + bias`, weighted by the sigmoid alone,
/// normalized over the chosen eight and scaled by 2.826.
///
/// The two halves use different numbers on purpose, and that is the defect this guards
/// against: a router that weights by the biased score, or chooses by the plain one, still
/// produces eight finite weights that sum to the scale, and a model that reads slightly worse.
@Suite("Hy-MT3 router kernel")
struct HyRouterKernelTests {

    private let experts = 128
    private let topK = 8
    private let scale: Float = 2.826

    /// The reference, written from the model's Python and computed in double precision.
    private func reference(logits: [Float], bias: [Float]) -> [(Int, Double)] {
        let s: [Double] = logits.map { (x: Float) -> Double in 1 / (1 + exp(-Double(x))) }
        let biased: [Double] = (0..<logits.count).map { (e: Int) -> Double in
            s[e] + Double(bias[e])
        }
        let chosen: [Int] = Array((0..<logits.count).sorted { biased[$0] > biased[$1] }.prefix(topK))
        var total = 0.0
        for e in chosen { total += s[e] }
        let norm = Double(scale) / (total + 1e-20)
        return chosen.map { (e: Int) -> (Int, Double) in (e, s[e] * norm) }
    }

    private func floats(_ count: Int, seed: UInt64, spread: Float) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return (Float(Int(state >> 40) % 2001) / 1000 - 1) * spread
        }
    }

    private func buffer(_ device: MTLDevice, _ values: [Float]) -> MTLBuffer? {
        values.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }
    }

    /// Runs the batched kernel over `tokens` tokens, and the single one on each token, and
    /// returns both sets of (index, weight) per token.
    private func route(logits: [Float], bias: [Float], tokens: Int) throws
        -> (batched: [[(Int, Float)]], single: [[(Int, Float)]])
    {
        let context = try MetalContext()
        let encoder = ForwardEncoder(context: context)
        let device = context.device
        guard let l = buffer(device, logits), let b = buffer(device, bias),
            let bi = device.makeBuffer(length: tokens * topK * 4, options: .storageModeShared),
            let bw = device.makeBuffer(length: tokens * topK * 4, options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer()
        else { throw MetalContext.ContextError.functionMissing("buffers") }

        try encoder.routerSigmoidTopKBatched(
            logits: l, bias: b, biasOffset: 0, indices: bi, weights: bw,
            expertCount: experts, topK: topK, tokens: tokens, scale: scale, in: command)
        context.commit(command)
        command.waitUntilCompleted()

        var single: [[(Int, Float)]] = []
        for token in 0..<tokens {
            let slice = Array(logits[(token * experts)..<((token + 1) * experts)])
            guard let tl = buffer(device, slice),
                let si = device.makeBuffer(length: topK * 4, options: .storageModeShared),
                let sw = device.makeBuffer(length: topK * 4, options: .storageModeShared),
                let c = context.commandQueue.makeCommandBuffer()
            else { throw MetalContext.ContextError.functionMissing("buffers") }
            try encoder.routerSigmoidTopK(
                logits: tl, bias: b, biasOffset: 0, indices: si, weights: sw,
                expertCount: experts, topK: topK, scale: scale, in: c)
            context.commit(c)
            c.waitUntilCompleted()
            let i = si.contents().bindMemory(to: UInt32.self, capacity: topK)
            let w = sw.contents().bindMemory(to: Float.self, capacity: topK)
            single.append((0..<topK).map { (Int(i[$0]), w[$0]) })
        }

        let i = bi.contents().bindMemory(to: UInt32.self, capacity: tokens * topK)
        let w = bw.contents().bindMemory(to: Float.self, capacity: tokens * topK)
        let batched = (0..<tokens).map { t in
            (0..<topK).map { (Int(i[t * topK + $0]), w[t * topK + $0]) }
        }
        return (batched, single)
    }

    @Test("Chooses and weights as the reference does, batched and single alike")
    func matchesReference() throws {
        let tokens = 5
        // Logits at the spread a trained router produces, and a bias of the size the
        // checkpoint's correction terms have: enough to reorder near neighbours.
        let logits = floats(tokens * experts, seed: 0x407, spread: 4)
        let bias = floats(experts, seed: 0xB1A5, spread: 0.05)
        let (batched, single) = try route(logits: logits, bias: bias, tokens: tokens)

        for token in 0..<tokens {
            let expected = reference(
                logits: Array(logits[(token * experts)..<((token + 1) * experts)]), bias: bias)
            #expect(batched[token].map(\.0) == expected.map(\.0), "token \(token) chose differently")
            for (got, want) in zip(batched[token], expected) {
                #expect(abs(Double(got.1) - want.1) < 1e-5, "token \(token) expert \(want.0)")
            }
            // The same function behind both entry points: equal, not close.
            #expect(batched[token].map(\.0) == single[token].map(\.0))
            #expect(batched[token].map(\.1) == single[token].map(\.1))
        }
    }

    /// The bias moves selection and never weight. An expert with the lowest logit and a large
    /// bias must be chosen, and its weight must be its own small sigmoid share.
    @Test("The bias chooses but does not weigh")
    func biasChoosesButDoesNotWeigh() throws {
        var logits = floats(experts, seed: 0x5EED, spread: 2)
        let underdog = 77
        logits[underdog] = -6
        var bias = [Float](repeating: 0, count: experts)
        bias[underdog] = 2

        let (batched, _) = try route(logits: logits, bias: bias, tokens: 1)
        let expected = reference(logits: logits, bias: bias)
        #expect(batched[0].first?.0 == underdog, "the biased expert was not chosen first")
        let weight = batched[0].first { $0.0 == underdog }?.1 ?? .nan
        #expect(abs(Double(weight) - expected[0].1) < 1e-6)
        #expect(weight < 0.05, "the bias leaked into the weight: \(weight)")
        let total = batched[0].reduce(Float(0)) { $0 + $1.1 }
        #expect(abs(total - scale) < 1e-4, "weights sum to \(total), not the scale")
    }
}
