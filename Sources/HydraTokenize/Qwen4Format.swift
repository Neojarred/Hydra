import Foundation
import HydraCore

/// Qwen 4's prompt format, transcribed from `chat_template.jinja` in the published checkpoint.
///
/// The turns are Qwen 3.6's, `<|im_start|>role\n … <|im_end|>\n`, and four things are not:
///
/// - **Every prompt opens with a system turn naming the reasoning effort**,
///   `Reasoning effort is set to high.`, with the tool declaration after it when there is one.
///   A user's own instructions are a second system turn, after that one.
/// - **The effort is a level**, `xhigh`, `high`, `low` or `off`, where 3.6's was a switch.
///   This app's four levels map onto it with `medium` as the model's default `high` and `high`
///   as `xhigh` (see `effort`).
/// - **The thinking block has no newlines.** The generation prompt is
///   `<|im_start|>assistant\n<think>`, and an empty one is `<think></think>`; 3.6 wrote
///   `<think>\n` and `<think>\n\n</think>\n\n`. A newline the model did not expect there is a
///   token it was never trained to follow.
/// - **Reasoning is kept in the history** (`preserve_thinking` defaults to true), as
///   `<think>{reasoning}</think>{answer}`, where 3.6 dropped it from earlier turns. Keeping it
///   is also what lets a conversation's next turn reuse the cache: the history renders to the
///   tokens the model actually wrote.
///
/// The parser is Qwen 3.6's: the markers, the tool-call dialect and the streaming are the same.
public struct Qwen4Format: ConversationFormat {

    public init() {}

    public var name: String { "qwen-4" }
    public var reservedStopTokens: Int { 8 }
    public var supportsTools: Bool { true }

    private typealias Marker = QwenFormat.Marker

    /// The template's effort for this app's reasoning level.
    public static func effort(_ level: ReasoningLevel) -> String {
        switch level {
        case .off: return "off"
        case .low: return "low"
        case .medium: return "high"
        case .high: return "xhigh"
        }
    }

    public func render(turns: [ChatTurn], settings: PromptSettings) -> String {
        renderOpen(turns: turns, settings: settings) + generationPrompt(settings)
    }

    public func renderOpen(turns: [ChatTurn], settings: PromptSettings) -> String {
        var out = Marker.start.rawValue + "system\n"
            + "Reasoning effort is set to \(Self.effort(settings.reasoning))."
        if !settings.tools.isEmpty { out += "\n\n" + Self.toolDeclaration(settings.tools) }
        out += Marker.end.rawValue + "\n"

        // The date and the user's instructions, as a system message of their own: the template
        // renders any system message after its fixed first turn.
        var system: [String] = []
        if settings.searching || !settings.tools.isEmpty {
            system.append(QwenFormat.situation(today: settings.today ?? QwenFormat.today()))
        }
        let instructions = settings.instructions?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let instructions, !instructions.isEmpty { system.append(instructions) }
        if !system.isEmpty {
            out += Marker.start.rawValue + "system\n" + system.joined(separator: "\n\n")
                + Marker.end.rawValue + "\n"
        }

        for turn in turns {
            switch turn.role {
            case .user:
                let pictures = String(repeating: QwenFormat.Vision.placeholder, count: turn.images)
                out += Marker.start.rawValue + "user\n" + pictures + turn.content
                    + Marker.end.rawValue + "\n"
            case .assistant:
                let (reasoning, answer) = Self.splitThinking(turn.content)
                out += Marker.start.rawValue + "assistant\n"
                    + Marker.thinkOpen.rawValue + reasoning + Marker.thinkClose.rawValue + answer
                    + Marker.end.rawValue + "\n"
            }
        }
        return out
    }

    public func generationPrompt(_ settings: PromptSettings) -> String {
        Marker.start.rawValue + "assistant\n" + Self.thinkingOpener(settings)
    }

    /// `<think>`, or `<think></think>` with thinking off. No newlines: see the type's note.
    static func thinkingOpener(_ settings: PromptSettings) -> String {
        settings.reasoning == .off
            ? Marker.thinkOpen.rawValue + Marker.thinkClose.rawValue
            : Marker.thinkOpen.rawValue
    }

    /// A stored assistant turn's reasoning and answer, each trimmed as the template trims them.
    ///
    /// The app stores a turn as the text the model wrote after the generation prompt, so the
    /// reasoning arrives without its opening tag. A turn with no closing tag is all answer.
    static func splitThinking(_ content: String) -> (reasoning: String, answer: String) {
        guard let close = content.range(of: Marker.thinkClose.rawValue) else {
            return ("", content.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        var reasoning = String(content[..<close.lowerBound])
        if let open = reasoning.range(of: Marker.thinkOpen.rawValue) {
            reasoning = String(reasoning[open.upperBound...])
        }
        return (
            reasoning.trimmingCharacters(in: .whitespacesAndNewlines),
            String(content[close.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        )
    }

    /// The search query pass, thinking closed, as Qwen 3.6's.
    public func renderQueryRequest() -> String {
        Marker.start.rawValue + "user\n" + QwenFormat.queryInstruction + Marker.end.rawValue
            + "\n" + Marker.start.rawValue + "assistant\n"
            + Marker.thinkOpen.rawValue + Marker.thinkClose.rawValue
    }

    public func renderSearchResults(_ text: String, settings: PromptSettings) -> String {
        Marker.start.rawValue + "user\n"
            + Marker.toolResponseOpen.rawValue + "\n" + text + "\n"
            + Marker.toolResponseClose.rawValue + "\n\n" + QwenFormat.answerInstruction
            + Marker.end.rawValue + "\n"
            + generationPrompt(settings)
    }

    /// A tool's output as the template's `tool` turn, then the assistant reopened.
    public func renderToolResult(_ text: String, settings: PromptSettings) -> String {
        Marker.end.rawValue + "\n"
            + Marker.start.rawValue + "tool\n" + text + "\n" + Marker.end.rawValue + "\n"
            + generationPrompt(settings)
    }

    /// The template's `render_tools`, word for word.
    static func toolDeclaration(_ tools: [ToolDefinition]) -> String {
        var out = "# Tools\n\nYou may call one or more functions to assist with the user query."
            + "\n\nYou are provided with function signatures within <tools></tools> XML tags:"
            + "\n<tools>\n"
        for tool in tools { out += QwenFormat.schema(for: tool) + "\n" }
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            + "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
        return out
    }

    public func makeParser(
        tokenizer: BPETokenizer, settings: PromptSettings
    ) -> any ConversationParser {
        QwenFormat().makeParser(tokenizer: tokenizer, settings: settings)
    }
}
