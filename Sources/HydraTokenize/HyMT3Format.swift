import Foundation
import HydraCore

/// Tencent Hy-MT3's prompt, transcribed from the checkpoint's own `chat_template.jinja`.
///
/// The template is a general chat template with tools and reasoning in it. A translator uses a
/// sliver: no tools, no system prompt, reasoning off. Rendered that way, one request is
///
/// ```
/// <｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>{prompt}<｜hy_Assistant｜><think></think>
/// ```
///
/// The `reasoning_mode` marker is easy to miss: the template appends it to the system prompt
/// whenever there are no tools, and `no_think` is the default effort, so a prompt without it is
/// one the model was not trained on. The empty think block in the generation prompt is the
/// same choice made on the other side.
///
/// Every marker is a single added token, so the parser has no partial marker to hold back.
public struct HyMT3Format: ConversationFormat {

    public enum Marker: String, CaseIterable {
        case begin = "<｜hy_begin▁of▁sentence｜>"
        case user = "<｜hy_User｜>"
        case assistant = "<｜hy_Assistant｜>"
        case reasoningMode = "<｜reasoning_mode｜>"
        case thinkOpen = "<think>"
        case thinkClose = "</think>"
        /// `eos_token` in the config and the template: what closes an assistant turn.
        case end = "<eos:6124c78e>"
        /// Declared by the tokenizer but not emitted by the template. Treated as an end too,
        /// so a model that reaches for it stops rather than printing it.
        case endOfSentence = "<｜hy_end▁of▁sentence｜>"
        case endOfTurn = "<｜hy_EOT｜>"
    }

    public init() {}

    public var name: String { "hy-mt3" }
    public var reservedStopTokens: Int { 2 }

    public func render(turns: [ChatTurn], settings: PromptSettings) -> String {
        renderOpen(turns: turns, settings: settings) + generationPrompt(settings)
    }

    public func renderOpen(turns: [ChatTurn], settings: PromptSettings) -> String {
        var out = Marker.begin.rawValue
        // The template concatenates system messages with no separator, then the effort marker.
        if let instructions = settings.instructions?.trimmingCharacters(
            in: .whitespacesAndNewlines), !instructions.isEmpty
        {
            out += instructions
        }
        out += Marker.reasoningMode.rawValue + "reasoning_effort:no_think"
        for turn in turns {
            switch turn.role {
            case .user:
                out += Marker.user.rawValue + turn.content
            case .assistant:
                out += Marker.assistant.rawValue + Marker.thinkOpen.rawValue
                    + Marker.thinkClose.rawValue + turn.content + Marker.end.rawValue
            }
        }
        return out
    }

    /// The assistant marker and an empty, closed think block: the `no_think` generation prompt.
    public func generationPrompt(_ settings: PromptSettings) -> String {
        Marker.assistant.rawValue + Marker.thinkOpen.rawValue + Marker.thinkClose.rawValue
    }

    public func makeParser(
        tokenizer: BPETokenizer, settings: PromptSettings
    ) -> any ConversationParser {
        HyMT3Parser(tokenizer: tokenizer)
    }
}

/// Turns Hy-MT3's tokens into answer text, and stops at its end markers.
///
/// Accumulates bytes and decodes at a character boundary, for the reason `QwenParser` gives:
/// a translator's output is mostly not ASCII, and byte-level BPE splits a Greek or Japanese
/// character across tokens whenever it likes.
final class HyMT3Parser: ConversationParser {

    private let tokenizer: BPETokenizer
    private let stops: Set<Int>
    private var pendingBytes: [UInt8] = []
    private(set) var isFinished = false

    init(tokenizer: BPETokenizer) {
        self.tokenizer = tokenizer
        self.stops = Set(
            [HyMT3Format.Marker.end, .endOfSentence, .endOfTurn].compactMap {
                tokenizer.id(of: $0.rawValue)
            })
    }

    func consume(_ token: Int) -> [PromptEvent] {
        guard !isFinished else { return [] }
        if stops.contains(token) {
            isFinished = true
            let rest = String(decoding: pendingBytes, as: UTF8.self)
            pendingBytes = []
            return rest.isEmpty ? [.stopped] : [.answer(rest), .stopped]
        }
        // Any other marker, a stray `<think>` most likely, is scaffolding and not translation.
        if tokenizer.isSpecial(token) { return [] }

        pendingBytes += tokenizer.bytes(for: token)
        let boundary = HyMT3Parser.completeUTF8Prefix(pendingBytes)
        guard boundary > 0 else { return [] }
        let text = String(decoding: pendingBytes[..<boundary], as: UTF8.self)
        pendingBytes.removeFirst(boundary)
        return text.isEmpty ? [] : [.answer(text)]
    }

    /// How many leading bytes form whole characters; the rest wait for the next token.
    static func completeUTF8Prefix(_ bytes: [UInt8]) -> Int {
        var index = bytes.count
        var continuation = 0
        while index > 0, continuation < 4 {
            let byte = bytes[index - 1]
            if byte & 0b1100_0000 == 0b1000_0000 {
                index -= 1
                continuation += 1
                continue
            }
            let length: Int
            if byte & 0b1000_0000 == 0 { length = 1 }
            else if byte & 0b1110_0000 == 0b1100_0000 { length = 2 }
            else if byte & 0b1111_0000 == 0b1110_0000 { length = 3 }
            else { length = 4 }
            return index - 1 + length <= bytes.count ? bytes.count : index - 1
        }
        return index == bytes.count ? bytes.count : index
    }
}

// MARK: - Translation requests

/// The instructions Hy-MT3 was trained to follow, from Tencent's model card.
///
/// The card gives each template in a Chinese and an English spelling and says to name the
/// language in the prompt's own language. It gives no rule for choosing between them; this uses
/// the Chinese one when the text is going **into** Chinese, the case its own example shows, and
/// the English one otherwise.
public enum HyMT3Prompt {

    /// A language the model was trained on: the English name the English prompt uses, and the
    /// Chinese name where a Chinese prompt would need it.
    public struct Language: Sendable, Hashable, Identifiable {
        public let code: String
        public let name: String
        public let chineseName: String?
        public var id: String { code }

        public init(code: String, name: String, chineseName: String? = nil) {
            self.code = code
            self.name = name
            self.chineseName = chineseName
        }
    }

    /// The card's list, in its order: Hy-MT2's 33, its five Chinese minority languages and
    /// dialects, then the 64 Hy-MT3 adds. 102 in all.
    public static let languages: [Language] = [
        .init(code: "zh", name: "Chinese", chineseName: "中文"),
        .init(code: "en", name: "English"), .init(code: "fr", name: "French"),
        .init(code: "pt", name: "Portuguese"), .init(code: "es", name: "Spanish"),
        .init(code: "ja", name: "Japanese"), .init(code: "tr", name: "Turkish"),
        .init(code: "ru", name: "Russian"), .init(code: "ar", name: "Arabic"),
        .init(code: "ko", name: "Korean"), .init(code: "th", name: "Thai"),
        .init(code: "it", name: "Italian"), .init(code: "de", name: "German"),
        .init(code: "vi", name: "Vietnamese"), .init(code: "ms", name: "Malay"),
        .init(code: "id", name: "Indonesian"), .init(code: "tl", name: "Filipino"),
        .init(code: "hi", name: "Hindi"),
        .init(code: "zh-TR", name: "Traditional Chinese", chineseName: "繁体中文"),
        .init(code: "pl", name: "Polish"), .init(code: "cs", name: "Czech"),
        .init(code: "nl", name: "Dutch"), .init(code: "km", name: "Khmer"),
        .init(code: "my", name: "Burmese"), .init(code: "fa", name: "Persian"),
        .init(code: "gu", name: "Gujarati"), .init(code: "ur", name: "Urdu"),
        .init(code: "te", name: "Telugu"), .init(code: "mr", name: "Marathi"),
        .init(code: "he", name: "Hebrew"), .init(code: "bn", name: "Bengali"),
        .init(code: "ta", name: "Tamil"), .init(code: "uk", name: "Ukrainian"),
        .init(code: "bo", name: "Tibetan"), .init(code: "mn", name: "Traditional Mongolian"),
        .init(code: "yue", name: "Cantonese", chineseName: "粤语"),
        .init(code: "kk", name: "Arabic Kazakh"), .init(code: "ug", name: "Uyghur"),
        .init(code: "el", name: "Greek"), .init(code: "cy", name: "Welsh"),
        .init(code: "si", name: "Sinhala"), .init(code: "ro", name: "Romanian"),
        .init(code: "ca", name: "Catalan"), .init(code: "pa", name: "Punjabi"),
        .init(code: "hu", name: "Hungarian"), .init(code: "gl", name: "Galician"),
        .init(code: "sd", name: "Sindhi"), .init(code: "bg", name: "Bulgarian"),
        .init(code: "eu", name: "Basque"), .init(code: "as", name: "Assamese"),
        .init(code: "sr", name: "Serbian"), .init(code: "af", name: "Afrikaans"),
        .init(code: "or", name: "Odia"), .init(code: "hr", name: "Croatian"),
        .init(code: "lb", name: "Luxembourgish"), .init(code: "kn", name: "Kannada"),
        .init(code: "sk", name: "Slovak"), .init(code: "mt", name: "Maltese"),
        .init(code: "ml", name: "Malayalam"), .init(code: "sl", name: "Slovenian"),
        .init(code: "eo", name: "Esperanto"), .init(code: "sa", name: "Sanskrit"),
        .init(code: "sq", name: "Albanian"), .init(code: "yi", name: "Yiddish"),
        .init(code: "lo", name: "Lao"), .init(code: "mk", name: "Macedonian"),
        .init(code: "hy", name: "Armenian"), .init(code: "jv", name: "Javanese"),
        .init(code: "be", name: "Belarusian"), .init(code: "ka", name: "Georgian"),
        .init(code: "su", name: "Sundanese"), .init(code: "lt", name: "Lithuanian"),
        .init(code: "az", name: "Azerbaijani"), .init(code: "ceb", name: "Cebuano"),
        .init(code: "lv", name: "Latvian"), .init(code: "uz", name: "Uzbek"),
        .init(code: "war", name: "Waray"), .init(code: "et", name: "Estonian"),
        .init(code: "ky", name: "Kyrgyz"), .init(code: "sw", name: "Swahili"),
        .init(code: "fi", name: "Finnish"), .init(code: "tk", name: "Turkmen"),
        .init(code: "am", name: "Amharic"), .init(code: "sv", name: "Swedish"),
        .init(code: "tg", name: "Tajik"), .init(code: "so", name: "Somali"),
        .init(code: "da", name: "Danish"), .init(code: "tt", name: "Tatar"),
        .init(code: "mg", name: "Malagasy"), .init(code: "nb", name: "Norwegian"),
        .init(code: "ba", name: "Bashkir"), .init(code: "ht", name: "Haitian Creole"),
        .init(code: "nn", name: "Norwegian Nynorsk"), .init(code: "ku", name: "Kurdish"),
        .init(code: "is", name: "Icelandic"), .init(code: "ckb", name: "Central Kurdish"),
        .init(code: "kk-Cyrl", name: "Cyrillic Kazakh"), .init(code: "ga", name: "Irish"),
        .init(code: "ps", name: "Pashto"), .init(code: "mn-Cyrl", name: "Cyrillic Mongolian"),
        .init(code: "gd", name: "Scottish Gaelic"), .init(code: "ne", name: "Nepali"),
    ]

    /// A language by code or by English name, case ignored.
    public static func language(named query: String) -> Language? {
        let q = query.lowercased()
        return languages.first { $0.code.lowercased() == q || $0.name.lowercased() == q }
    }

    /// A term the translation must use: `source` is rendered as `target`.
    public struct Term: Sendable, Equatable {
        public var source: String
        public var target: String
        public init(source: String, target: String) {
            self.source = source
            self.target = target
        }
    }

    /// The user turn that asks for one translation.
    ///
    /// - Parameter terms: the card's terminology intervention, a list of fixed renderings put
    ///   ahead of the request. Empty gives the default template.
    public static func request(
        text: String, into target: Language, terms: [Term] = []
    ) -> String {
        let terms = terms.filter {
            !$0.source.trimmingCharacters(in: .whitespaces).isEmpty
                && !$0.target.trimmingCharacters(in: .whitespaces).isEmpty
        }
        if let chinese = target.chineseName {
            var out = ""
            if !terms.isEmpty {
                out += "参考下面的翻译：\n"
                out += terms.map { "\($0.source) 翻译成 \($0.target)" }.joined(separator: "\n")
                out += "\n\n"
            }
            return out + "将以下文本翻译为\(chinese)，注意只需要输出翻译后的结果，不要额外解释：\n\n"
                + text
        }
        var out = ""
        if !terms.isEmpty {
            out += "Reference the following translations:\n"
            out += terms.map { "\($0.source) translates to \($0.target)" }.joined(separator: "\n")
            out += "\n\n"
        }
        return out + "Translate the following text into \(target.name). "
            + "Note that you should only output the translated result without any additional "
            + "explanation:\n\n" + text
    }
}
