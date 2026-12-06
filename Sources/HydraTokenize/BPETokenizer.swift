import Foundation
import HydraCore

/// Tokeniseur BPE byte-level, compatible `o200k_harmony`.
///
/// Three peculiarities of GPT-OSS's file shape the implementation:
///
/// - **`ignore_merges = true`**: if a pre-split piece appears verbatim in the vocabulary it
///   is emitted directly, **without applying the merges**. Skipping this rule gives a
///   different split on many common words.
/// - **regular-expression pre-splitting** before any merging: merges never cross a piece
///   boundary.
/// - **special tokens** (`<|start|>`, `<|message|>`, `<|channel|>`…) recognized before BPE:
///   they are what carries the Harmony format, and they must never be merged with ordinary
///   text.
public final class BPETokenizer: @unchecked Sendable {

    /// o200k's pre-split pattern, taken verbatim from the tokenizer file.
    /// Qwen3.5/3.6's pre-tokenizer, read from `Qwen/Qwen3.6-35B-A3B/tokenizer.json`.
    ///
    /// The GPT-2 lineage pattern, and **not** the one above: GPT-OSS splits runs of digits at
    /// three (`\p{N}{1,3}`) and treats case boundaries specially, where this takes digits one at
    /// a time and letters in one run. The same text splits differently, so the two cannot share
    /// a constant however similar they look.
    public static let qwenPretokenPattern =
        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"#
        + #"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    /// Hy-MT3's pre-tokenizer: three `Split` steps run **in sequence**, each one isolating its
    /// matches inside the pieces the previous one left. Read from the checkpoint's
    /// `tokenizer.json`, the CJK range written as escapes rather than as the literal characters
    /// the file carries.
    ///
    /// Not one alternation. Digits are cut into threes first and CJK runs isolated second, so by
    /// the time the GPT-2-like third pattern runs, neither can be absorbed into a neighbouring
    /// word, which a single pattern would allow.
    public static let hyMT3PretokenSequence: [String] = [
        #"\p{N}{1,3}"#,
        #"[\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+"#,
        ##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"##
            + #"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#,
    ]

    public static let pretokenPattern =
        #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#
        + #"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#
        + #"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    /// Byte-level encoded string → identifier.
    private let vocabulary: [String: Int]
    /// Identifier → raw bytes, pre-decoded once and for all.
    private let pieces: [[UInt8]]
    /// Mergeable pair → rank. The lowest rank is applied first.
    private let mergeRanks: [Pair: Int]
    private let regex: NSRegularExpression?
    /// The sequence form, for a model that splits in several passes. Exclusive with `regex`.
    private let splitSequence: [NSRegularExpression]
    public let conventions: Conventions

    public let specialTokens: [String: Int]
    private let specialByID: [Int: String]
    private let specialRegex: NSRegularExpression?

    public var count: Int { pieces.count }

    struct Pair: Hashable {
        let left: String
        let right: String
    }

    /// The conventions surrounding the merges, which differ per model while the algorithm does
    /// not (D-023).
    ///
    /// These are read from `tokenizer.json`, never assumed. Every one of them changes which
    /// identifiers come out for the same text, and a mismatch produces a model that reads
    /// subtly the wrong words, no error, just worse answers.
    public struct Conventions: Sendable, Equatable {

        /// How text becomes the string form the vocabulary is keyed by.
        public enum Encoding: Sendable, Equatable {
            /// GPT-2 byte-level: every byte maps to a printable Unicode character, so any byte
            /// sequence is representable and the vocabulary is full of `Ġ`.
            case byteLevel
            /// SentencePiece-style: a space becomes `U+2581`, and any byte with no piece of
            /// its own falls back to a `<0xNN>` token. Gemma 4's arrangement.
            case metaSpaceWithByteFallback
        }

        /// Unicode normalization applied before anything else.
        ///
        /// Qwen declares an `NFC` normalizer; GPT-OSS and Gemma declare none. It is a no-op on
        /// ASCII, which is exactly why it would have gone unnoticed: the text that distinguishes
        /// them is accented or CJK, where a decomposed sequence and a composed one are different
        /// strings and therefore different tokens.
        public enum Normalization: Sendable, Equatable {
            case none
            case nfc
        }

        public var normalization: Normalization
        public var encoding: Encoding
        /// Whether a piece already present in the vocabulary skips the merges entirely.
        /// **True for GPT-OSS, false for Gemma**, the same text tokenizes differently.
        public var ignoreMerges: Bool
        /// The pattern used to pre-split, or `nil` when the model does not pre-split.
        public var preTokenizerPattern: String?
        /// Patterns applied one after another, each isolating its matches within the pieces
        /// the last produced. Empty for every model but Hy-MT3.
        public var preTokenizerSequence: [String] = []

        public static let gptOss = Conventions(
            normalization: .none, encoding: .byteLevel, ignoreMerges: true,
            preTokenizerPattern: BPETokenizer.pretokenPattern)

        /// Qwen3.5/3.6, read from its `tokenizer.json` rather than assumed from its family.
        ///
        /// Byte-level like GPT-OSS and **not** otherwise like it: `ignore_merges` is false where
        /// GPT-OSS's is true, the pre-tokenizer is the GPT-2 lineage pattern rather than
        /// o200k's, and there is an NFC normalizer where GPT-OSS has none. Three differences,
        /// any one of which produces a token sequence the model has never seen, from a
        /// vocabulary that looks familiar enough to borrow.
        public static let qwen = Conventions(
            normalization: .nfc, encoding: .byteLevel, ignoreMerges: false,
            preTokenizerPattern: BPETokenizer.qwenPretokenPattern)

        /// Qwen 4: the same pre-tokenizer pattern and byte-level encoding as Qwen 3.6, and
        /// **no normalizer and `ignore_merges: true`**, read from its `tokenizer.json`. Both
        /// differ from 3.6, and either alone yields token ids the model was not trained on for
        /// some inputs: NFC rewrites decomposed accents, and a piece in the vocabulary that the
        /// merges would split differently is taken whole.
        public static let qwen4 = Conventions(
            normalization: .none, encoding: .byteLevel, ignoreMerges: true,
            preTokenizerPattern: BPETokenizer.qwenPretokenPattern)

        /// Gemma 4: the normalizer replaces spaces before anything else runs, so its declared
        /// `Split(" ")` pre-tokenizer matches nothing and the merges see the whole string.
        public static let gemma4 = Conventions(
            normalization: .none, encoding: .metaSpaceWithByteFallback, ignoreMerges: false,
            preTokenizerPattern: nil)

        /// Hy-MT3: byte-level, no normalizer, `ignore_merges` false, and a pre-tokenizer of three
        /// splits in sequence rather than one pattern.
        public static let hyMT3: Conventions = {
            var conventions = Conventions(
                normalization: .none, encoding: .byteLevel, ignoreMerges: false,
                preTokenizerPattern: nil)
            conventions.preTokenizerSequence = BPETokenizer.hyMT3PretokenSequence
            return conventions
        }()

        /// The conventions a model's vocabulary is keyed by.
        ///
        /// **There is deliberately no default.** A convenience initializer used to supply
        /// `.gptOss`, so loading Gemma's vocabulary produced a tokenizer that ran GPT-2
        /// byte-level encoding over it: every space became `Ġ` instead of `▁`, `▁capital`
        /// never formed, and the model was fed a sequence no Gemma has ever seen. It answered
        ///, fluently, with punctuation, which is exactly the failure D-023 says must be made
        /// impossible to reach by omission rather than caught by inspection.
        public static func `for`(_ architecture: ModelArchitecture) -> Conventions {
            switch architecture {
            case .gptOss: return .gptOss
            case .gemma4: return .gemma4
            case .qwen35Moe: return .qwen
            case .hyMT3: return .hyMT3
            case .qwen4: return .qwen4
            }
        }

        public init(
            normalization: Normalization = .none, encoding: Encoding, ignoreMerges: Bool,
            preTokenizerPattern: String?
        ) {
            self.normalization = normalization
            self.encoding = encoding
            self.ignoreMerges = ignoreMerges
            self.preTokenizerPattern = preTokenizerPattern
        }
    }

    /// `U+2581 LOWER ONE EIGHTH BLOCK`, SentencePiece's stand-in for a space.
    public static let metaSpace: Character = "\u{2581}"

    public enum TokenizerError: Error, CustomStringConvertible {
        case malformedFile(String)
        case unknownToken(String)

        public var description: String {
            switch self {
            case .malformedFile(let detail): return "unreadable tokenizer file: \(detail)"
            case .unknownToken(let token): return "jeton inconnu : \(token)"
            }
        }
    }


    public init(
        vocabulary: [String: Int], merges: [(String, String)], specialTokens: [String: Int],
        conventions: Conventions
    ) throws {
        self.conventions = conventions
        self.vocabulary = vocabulary
        self.specialTokens = specialTokens
        self.specialByID = Dictionary(
            uniqueKeysWithValues: specialTokens.map { ($0.value, $0.key) })

        var ranks: [Pair: Int] = [:]
        ranks.reserveCapacity(merges.count)
        for (rank, merge) in merges.enumerated() {
            ranks[Pair(left: merge.0, right: merge.1)] = rank
        }
        self.mergeRanks = ranks

        // The reverse table, pre-decoded: decoding is on generation's hot path and must not
        // redo the byte-level conversion for every token.
        let highest = max(
            vocabulary.values.max() ?? 0, specialTokens.values.max() ?? 0)
        var table = [[UInt8]](repeating: [], count: highest + 1)
        for (piece, id) in vocabulary {
            table[id] = Self.bytes(of: piece, conventions: conventions)
        }
        for (piece, id) in specialTokens { table[id] = Array(piece.utf8) }
        self.pieces = table

        self.regex = try conventions.preTokenizerPattern.map {
            try NSRegularExpression(pattern: $0)
        }
        self.splitSequence = try conventions.preTokenizerSequence.map {
            try NSRegularExpression(pattern: $0)
        }

        if specialTokens.isEmpty {
            self.specialRegex = nil
        } else {
            let alternatives = specialTokens.keys
                .sorted { $0.count > $1.count }  // longest wins
                .map { NSRegularExpression.escapedPattern(for: $0) }
                .joined(separator: "|")
            self.specialRegex = try NSRegularExpression(pattern: alternatives)
        }
    }

    // MARK: - Encoding

    /// Encodes text.
    ///
    /// - Parameter allowSpecial: if true, sequences like `<|start|>` present in the text are
    ///   recognized as special tokens. Leave it **false** for user-supplied text: otherwise a
    ///   message containing `<|end|>` could cut the conversation short or usurp a role.
    ///
    public func encode(_ text: String, allowSpecial: Bool = false) -> [Int] {
        guard allowSpecial, let specialRegex else {
            return encodeOrdinary(text)
        }

        var out: [Int] = []
        let full = text as NSString
        var cursor = 0
        specialRegex.enumerateMatches(
            in: text, range: NSRange(location: 0, length: full.length)
        ) { match, _, _ in
            guard let match else { return }
            if match.range.location > cursor {
                let before = full.substring(
                    with: NSRange(location: cursor, length: match.range.location - cursor))
                out.append(contentsOf: encodeOrdinary(before))
            }
            let token = full.substring(with: match.range)
            if let id = specialTokens[token] { out.append(id) }
            cursor = match.range.location + match.range.length
        }
        if cursor < full.length {
            out.append(contentsOf: encodeOrdinary(
                full.substring(with: NSRange(location: cursor, length: full.length - cursor))))
        }
        return out
    }

    private func encodeOrdinary(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }

        if !splitSequence.isEmpty {
            return Self.split(text, by: splitSequence).flatMap { applyMerges(normalized($0)) }
        }

        // A model that does not pre-split hands the whole run to the merges. Gemma is that
        // case: its normalizer replaces spaces before its declared `Split(" ")` ever runs, so
        // the pre-tokenizer matches nothing.
        guard let regex else { return applyMerges(normalized(text)) }

        var out: [Int] = []
        let full = text as NSString
        regex.enumerateMatches(
            in: text, range: NSRange(location: 0, length: full.length)
        ) { match, _, _ in
            guard let match, match.range.length > 0 else { return }
            let piece = full.substring(with: match.range)
            out.append(contentsOf: applyMerges(normalized(piece)))
        }
        return out
    }

    /// `Split(behavior: Isolated)` applied in sequence: every match becomes its own piece, and
    /// so does every stretch between matches. Each pattern runs over each piece the previous
    /// one produced, never over the joined text.
    static func split(_ text: String, by patterns: [NSRegularExpression]) -> [String] {
        var pieces = [text]
        for pattern in patterns {
            var next: [String] = []
            next.reserveCapacity(pieces.count * 2)
            for piece in pieces {
                let ns = piece as NSString
                var cursor = 0
                pattern.enumerateMatches(
                    in: piece, range: NSRange(location: 0, length: ns.length)
                ) { match, _, _ in
                    guard let match, match.range.length > 0 else { return }
                    if match.range.location > cursor {
                        next.append(ns.substring(with: NSRange(
                            location: cursor, length: match.range.location - cursor)))
                    }
                    next.append(ns.substring(with: match.range))
                    cursor = match.range.location + match.range.length
                }
                if cursor < ns.length {
                    next.append(ns.substring(from: cursor))
                }
            }
            pieces = next
        }
        return pieces
    }

    /// Puts text into the form the vocabulary is keyed by.
    private func normalized(_ text: String) -> String {
        // NFC first, where the model declares it. A no-op on ASCII, and the difference
        // between one token and several on accented or CJK text.
        let text = conventions.normalization == .nfc ? text.precomposedStringWithCanonicalMapping : text
        switch conventions.encoding {
        case .byteLevel:
            return ByteLevel.encode(Array(text.utf8))
        case .metaSpaceWithByteFallback:
            return text.replacingOccurrences(of: " ", with: String(Self.metaSpace))
        }
    }

    /// The starting symbols of the merge loop.
    ///
    /// Byte-level guarantees every character has a piece. Byte fallback does not: a character
    /// absent from the vocabulary is replaced by one `<0xNN>` token per UTF-8 byte, which is
    /// what makes an unseen script encodable at all rather than silently dropped.
    private func initialSymbols(_ piece: String) -> [String] {
        guard conventions.encoding == .metaSpaceWithByteFallback else {
            return piece.map { String($0) }
        }
        var out: [String] = []
        for character in piece {
            let single = String(character)
            if vocabulary[single] != nil {
                out.append(single)
            } else {
                for byte in single.utf8 {
                    out.append(String(format: "<0x%02X>", byte))
                }
            }
        }
        return out
    }

    /// Applies the BPE merges to a piece already converted to byte-level.
    private func applyMerges(_ piece: String) -> [Int] {
        // `ignore_merges`: a piece present verbatim in the vocabulary is emitted directly.
        // True for GPT-OSS, without it, "hello" would be split even though it exists, and
        // **false for Gemma**, where taking the shortcut gives different identifiers for the
        // same text.
        if conventions.ignoreMerges, let id = vocabulary[piece] { return [id] }

        var symbols = initialSymbols(piece)
        guard symbols.count > 1 else {
            return symbols.first.flatMap { vocabulary[$0] }.map { [$0] } ?? []
        }

        while symbols.count > 1 {
            var bestRank = Int.max
            var bestIndex = -1
            for index in 0..<(symbols.count - 1) {
                let pair = Pair(left: symbols[index], right: symbols[index + 1])
                if let rank = mergeRanks[pair], rank < bestRank {
                    bestRank = rank
                    bestIndex = index
                }
            }
            guard bestIndex >= 0 else { break }
            symbols[bestIndex] += symbols[bestIndex + 1]
            symbols.remove(at: bestIndex + 1)
        }

        // A symbol missing from the vocabulary should not exist, byte-level guarantees every
        // byte has a representation. We skip it rather than fail.
        return symbols.compactMap { vocabulary[$0] }
    }

    /// The bytes one vocabulary entry stands for.
    ///
    /// This *is* the decoder each model declares. GPT-OSS reverses the byte-level mapping.
    /// Gemma applies `Replace(U+2581 -> " ")` then `ByteFallback`: a `<0xNN>` entry is the raw
    /// byte NN, which is how the vocabulary represents bytes it has no piece for.
    static func bytes(of piece: String, conventions: Conventions) -> [UInt8] {
        switch conventions.encoding {
        case .byteLevel:
            return ByteLevel.decode(piece)
        case .metaSpaceWithByteFallback:
            if let byte = byteFallbackValue(piece) { return [byte] }
            return Array(piece.replacingOccurrences(
                of: String(metaSpace), with: " ").utf8)
        }
    }

    /// The byte a `<0xNN>` entry stands for, or `nil` for an ordinary piece.
    static func byteFallbackValue(_ piece: String) -> UInt8? {
        guard piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") else { return nil }
        return UInt8(piece.dropFirst(3).dropLast(), radix: 16)
    }

    // MARK: - Decoding

    /// Reconstructs the text of a sequence of identifiers.
    ///
    /// Decoding goes through **bytes** before UTF-8: a multi-byte character may be spread over
    /// several tokens, and decoding token by token would produce replacement characters in the
    /// middle of accented words or emoji.
    public func decode(_ ids: [Int], skipSpecial: Bool = false) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)
        for id in ids {
            guard id >= 0, id < pieces.count else { continue }
            if skipSpecial, specialByID[id] != nil { continue }
            bytes.append(contentsOf: pieces[id])
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// A token's raw bytes, for safe incremental decoding.
    public func bytes(for id: Int) -> [UInt8] {
        guard id >= 0, id < pieces.count else { return [] }
        return pieces[id]
    }

    public func isSpecial(_ id: Int) -> Bool { specialByID[id] != nil }
    public func name(of id: Int) -> String? { specialByID[id] }
    public func id(of token: String) -> Int? { specialTokens[token] ?? vocabulary[token] }
}
