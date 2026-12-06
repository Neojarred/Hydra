import Foundation
import Testing

@testable import HydraCore
@testable import HydraTokenize

/// Hy-MT3's tokenizer against Hugging Face's own `tokenizers` (0.23.3), which produced every
/// id below from the checkpoint's `tokenizer.json`.
///
/// What this pins is the pre-tokenizer, three `Split` steps in sequence, which no other model
/// here has. A sequence collapsed into one alternation splits `12345678` and CJK runs
/// differently, and the model then reads a text it was never shown, fluently and a little wrong.
///
/// Skipped when no copy of the file is on this machine: it is 9.5 MB and comes with the model.
@Suite("Hy-MT3 tokenizes as the reference does")
struct HyMT3TokenizerTests {

    static let goldens: [(String, [Int])] = [
        ("Hello, world!",
         [16883, 11, 2385, 0]),
        ("The museum opens at nine in the morning.",
         [628, 24971, 21034, 552, 15876, 280, 252, 11780, 13]),
        ("Please keep your boarding pass until you leave the airport.",
         [9675, 3397, 840, 70880, 1929, 3902, 444, 8043, 252, 31629, 13]),
        ("Le musée ouvre à 9h00, n'est-ce pas ?",
         [4711, 2908, 11025, 11799, 58790, 6165, 206, 24, 71, 439, 11, 302, 36715, 76782, 13150, 3987]),
        ("Das Museum öffnet um 09:30 Uhr. Größe: 12345678 m².",
         [51180, 16767, 16801, 647, 4757, 6746, 206, 4950, 25, 1259, 743, 10553, 13, 7578, 4064, 48366, 25, 206, 7827, 18695, 3880, 281, 9259, 13]),
        ("今天天气真好。我们去公园散步吧！",
         [7331, 12523, 104846, 292, 98558, 15012, 43428, 6687, 2853]),
        ("東京の天気は晴れです。カタカナとひらがな。",
         [104950, 3325, 1088, 42474, 5827, 23602, 7995, 43885, 292, 23268, 17883, 23268, 33761, 5574, 79263, 9827, 6521, 6969, 292]),
        ("Το μουσείο ανοίγει στις εννέα το πρωί.",
         [105000, 9399, 14297, 24968, 13499, 85921, 9399, 11965, 10754, 9399, 20790, 17056, 46492, 19455, 90647, 15198, 25140, 10754, 10754, 31506, 5714, 68115, 14278, 11905, 18971, 20790, 13]),
        ("Музей открывается в девять утра.",
         [30995, 39049, 12230, 109619, 15239, 29007, 3382, 5491, 14043, 78880, 95607, 3615, 13]),
        ("مرحبا بالعالم",
         [31297, 7640, 4772, 1052, 25565, 5010, 46673]),
        ("e-mail: test@example.com, URL https://x.org/a_b?c=1",
         [68, 23856, 25, 1647, 31402, 3048, 11, 7673, 9594, 2969, 87, 6246, 21457, 2866, 30, 66, 28, 16]),
        ("  leading and  doubled  spaces \n\nnew\r\nlines\t tab",
         [206, 6255, 289, 206, 39208, 206, 10004, 3308, 2993, 185, 13050, 184, 11662]),
        ("emoji 🙂 and 👨‍👩‍👧 family",
         [20734, 12130, 83894, 289, 104596, 101, 14548, 48883, 102, 14548, 48883, 100, 3832]),
        ("It's 3.14159 and 1,000,000 dollars; don't!",
         [2171, 665, 206, 18, 13, 11729, 5148, 289, 206, 16, 11, 1545, 11, 1545, 14440, 26, 2475, 1638, 0]),
        ("<｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>Translate the following text into Greek. Note that you should only output the translated result without any additional explanation:\n\nThe museum opens at nine in the morning.<｜hy_Assistant｜><think></think>",
         [120000, 120044, 70830, 277, 9002, 647, 497, 25, 5130, 25152, 1326, 120006, 26403, 252, 1873, 2602, 1079, 11610, 13, 10306, 369, 444, 1029, 1370, 3602, 252, 17960, 1398, 2553, 1232, 5682, 12509, 1015, 628, 24971, 21034, 552, 15876, 280, 252, 11780, 13, 120007, 120029, 120030]),
    ]

    static func tokenizer() throws -> BPETokenizer? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [
            home + "/Library/Application Support/Hydra/Models/hy-mt3-30b-a3b-q6.hydra"
                + "/tokenizer/tokenizer.json",
            ProcessInfo.processInfo.environment["HY_MT3_TOKENIZER"] ?? "",
        ]
        guard let path = candidates.first(where: {
            !$0.isEmpty && FileManager.default.fileExists(atPath: $0)
        }) else { return nil }
        return try TokenizerFile.parseJSON(at: URL(fileURLWithPath: path), architecture: .hyMT3)
    }

    @Test("Every golden encodes to the reference ids and decodes back")
    func matchesReference() throws {
        guard let tokenizer = try Self.tokenizer() else { return }
        for (text, ids) in Self.goldens {
            let encoded = tokenizer.encode(text, allowSpecial: true)
            #expect(encoded == ids, Comment(rawValue: text))
            // A carriage return does not survive: the reference drops it too, so the ids above
            // carry none. Every other byte round-trips.
            #expect(
                tokenizer.decode(encoded) == text.replacingOccurrences(of: "\r", with: ""),
                Comment(rawValue: text))
        }
    }

    @Test("The rendered prompt is the template's, marker for marker")
    func promptMatchesTemplate() {
        let prompt = HyMT3Format().render(
            turns: [.user(HyMT3Prompt.request(
                text: "The museum opens at nine in the morning.",
                into: HyMT3Prompt.language(named: "Greek")!))],
            settings: PromptSettings(reasoning: .off))
        #expect(prompt == Self.goldens.last!.0)
    }

    @Test("A Chinese target gets the Chinese template, with the terms ahead of it")
    func chineseTemplate() {
        let request = HyMT3Prompt.request(
            text: "Hydra runs on a Mac.", into: HyMT3Prompt.language(named: "zh")!,
            terms: [.init(source: "Hydra", target: "九头蛇")])
        #expect(request.hasPrefix("参考下面的翻译：\nHydra 翻译成 九头蛇\n\n将以下文本翻译为中文"))
        #expect(request.hasSuffix("：\n\nHydra runs on a Mac."))
    }

    @Test("The card lists 102 languages, each code once")
    func languageList() {
        #expect(HyMT3Prompt.languages.count == 102)
        #expect(Set(HyMT3Prompt.languages.map(\.code)).count == 102)
    }
}
