import Foundation
import HydraCore
import HydraFormat
import HydraMetal
import Metal

/// What a batched verification costs against the tokens it could accept.
///
/// Speculative decoding pays when checking `k` guesses in one pass costs well under `k`
/// ordinary steps. On a machine that reads every resident weight once a token that is the
/// expected shape, but the experts of `k` tokens are a union, read from a cache that holds a
/// few of each layer's, so the answer is a measurement rather than an argument.
enum BenchVerify {

    static func run(model: any ModelDescriptor, root: URL, rounds: Int = 4) throws {
        let context = try MetalContext()
        let profile = context.hardwareProfile(memoryBandwidth: 94e9, diskBandwidth: 5.5e9)
        let budget = MemoryBudget(
            config: model, hardware: profile, contextLength: 4096, policy: .recommended)
        let mapping = try ModelMapping(root: root, model: model, device: context.device)
        let expertCache = ExpertSlotCache(
            root: root, model: model, slotsPerLayer: budget.expertSlotsPerLayer,
            device: context.device)
        let runner = try ModelRuntime.makeRunner(
            model: model, context: context, mapping: mapping,
            expertCache: expertCache, contextLength: 4096)
        mapping.prefault()
        print("\(model.name), \(budget.expertSlotsPerLayer)/\(model.expertCount) experts cached")

        let filler = (0..<256).map { 1000 + ($0 * 7919) % 20000 }
        _ = try runner.prefill(tokens: filler)
        let origin = runner.position

        // Warm: the experts this context likes are in the cache before either arm is timed.
        for token in 0..<8 { _ = try runner.forward(token: 2000 + token, needsLogits: true) }
        runner.rewind(to: origin)

        for k in [0, 2, 3, 4] {
            var seconds: [Double] = []
            var gpu: [Double] = []
            var phases: [ModelRunner.Timings] = []
            for round in 0..<rounds {
                let batch = (0..<max(k, 1)).map { 2000 + (($0 + round * 3) * 131) % 5000 }
                runner.rewind(to: origin)
                let start = Date()
                if k == 0 {
                    _ = try runner.forward(token: batch[0], needsLogits: true)
                } else {
                    _ = try runner.verify(tokens: batch)
                }
                seconds.append(Date().timeIntervalSince(start))
                gpu.append((runner as? Qwen35MoeRunner)?.lastGPUSeconds ?? 0)
                phases.append(runner.lastTimings)
            }
            func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] * 1000 }
            func mean(_ path: KeyPath<ModelRunner.Timings, Double>) -> Double {
                phases.map { $0[keyPath: path] }.reduce(0, +) / Double(phases.count) * 1000
            }
            print(String(
                format: "  %@  %6.1f ms (gpu %5.1f ms) · waits %5.1f · expert I/O %5.1f · encode %4.1f · head %4.1f",
                k == 0 ? "decode  " : "verify \(k)", median(seconds), median(gpu),
                mean(\.attentionAndRouter), mean(\.expertIO), mean(\.mixture), mean(\.head)))
        }
    }
}
