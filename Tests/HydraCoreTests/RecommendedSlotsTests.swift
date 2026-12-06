import Testing

@testable import HydraCore

/// The recommended slot count belongs to the model, because the models disagree (M-079).
///
/// Gemma 4 at 4 bits decodes 25 % faster at 32 slots a layer than at 8, Qwen 3.6 is no faster
/// at any count and slower above 32. A single rule for both was wrong for one of them whichever
/// rule it was, and it was: "twice the minimum" ran Gemma at sixteen and Qwen at sixteen.
@Suite("The recommended expert cache")
struct RecommendedSlotsTests {

    private func slots(_ config: any ModelDescriptor, _ hardware: HardwareProfile) -> Int {
        MemoryBudget(config: config, hardware: hardware, contextLength: 8192, policy: .recommended)
            .expertSlotsPerLayer
    }

    @Test("Gemma 4 takes a quarter of its pool on a 24 GiB machine")
    func gemma() {
        #expect(slots(Gemma4MLXConfig.a4b, .appleM4_24GB) == 32)
    }

    @Test("Qwen 3.6 takes the minimum, at either quantization",
          arguments: [Qwen35MoeConfig.a3bQ4, .a3bQ8])
    func qwen(config: Qwen35MoeConfig) {
        #expect(slots(config, .appleM4_24GB) == config.expertsPerToken)
    }

    @Test("Qwen 4 takes 32, where speculation turns hits into fewer copies (M-083)")
    func qwen4() {
        #expect(slots(Qwen35MoeConfig.qwen4A3BQ4, .appleM4_24GB) == 32)
        let wrapped: any ModelDescriptor = Qwen35MoeConfig.qwen4A3BQ4
        #expect(wrapped.preferredSlotsPerLayer == 32)
    }

    @Test("GPT-OSS keeps the minimum it was measured at",
          arguments: [GptOssConfig.b20, .b120])
    func gptOss(config: GptOssConfig) {
        #expect(slots(config, .appleM4_24GB) == config.expertsPerToken)
    }

    @Test("A smaller machine gets less, never below the minimum")
    func smallerMachine() {
        // About what an 8 GiB Mac offers the GPU. The preference is 32; half the free room is
        // less than that, and the cache gives way rather than crowding out the page cache.
        let small = HardwareProfile(
            metalWorkingSetCeiling: 5_700_000_000, memoryBandwidth: 100e9, diskBandwidth: 3e9)
        let budget = MemoryBudget(
            config: Gemma4MLXConfig.a4b, hardware: small, contextLength: 8192,
            policy: .recommended)
        #expect(budget.expertSlotsPerLayer < 32)
        #expect(budget.expertSlotsPerLayer >= budget.minimumSlotsPerLayer)
        #expect(budget.expertSlotsPerLayer <= budget.ceilingSlotsPerLayer / 2 + 1)
    }

    @Test("The preference is read through the wrapper, not the protocol's default")
    func dispatch() {
        // The failure this exists for: a member that lives only in an extension is statically
        // dispatched, and the MLX wrapper would answer with the minimum.
        let wrapped: any ModelDescriptor = Gemma4MLXConfig.a4b
        #expect(wrapped.preferredSlotsPerLayer == Gemma4Config.a4b.preferredSlotsPerLayer)
        #expect(wrapped.preferredSlotsPerLayer > wrapped.expertsPerToken)
    }
}
