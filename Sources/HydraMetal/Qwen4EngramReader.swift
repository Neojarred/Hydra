import Foundation
import HydraCore

/// Qwen 4's n-gram tables, read a row at a time on the CPU (D-030).
///
/// `engram.bin` is 11.5 GB of 4-bit rows, of which a token needs sixteen: one per head, each
/// 128 values, chosen by a hash of the token and the two before it. That is 1.2 KB of a file
/// the size of the rest of the model, so the tables are never resident. They are mapped,
/// with the kernel told the access is random so it does not read ahead around each row, and
/// the sixteen rows are dequantized here into the 2048 floats the GPU then projects.
///
/// Not a `MappedFile`: that wraps its mapping in a Metal buffer, which this file is too large
/// for on a small machine and which nothing here needs, since only the CPU reads it.
public final class Qwen4EngramReader: @unchecked Sendable {

    public enum ReaderError: Error, CustomStringConvertible {
        case openFailed(String, errno: Int32)
        case wrongSize(String, bytes: Int, expected: Int)
        case mapFailed(String, errno: Int32)

        public var description: String {
            switch self {
            case let .openFailed(name, e):
                return "cannot open \(name): \(String(cString: strerror(e)))"
            case let .wrongSize(name, bytes, expected):
                return "\(name) is \(bytes) B where the layout expects \(expected) B"
            case let .mapFailed(name, e):
                return "cannot mmap \(name): \(String(cString: strerror(e)))"
            }
        }
    }

    private let base: UnsafeMutableRawPointer
    private let length: Int
    private let extras: Qwen4Extras
    private let layout: Qwen4EngramLayout
    private let groupSize: Int
    /// Per engram layer: its tables in head order, their sizes, and the hash multipliers.
    private let tables: [Int: [Qwen4EngramLayout.Table]]
    private let sizes: [Int: [Int]]
    private let multipliers: [Int: [UInt64]]

    public init(url: URL, config: Qwen35MoeConfig) throws {
        guard let extras = config.qwen4, let layout = config.engramLayout else {
            preconditionFailure("an engram reader for a model without one")
        }
        let name = url.lastPathComponent
        let descriptor = open(url.path, O_RDONLY)
        guard descriptor >= 0 else { throw ReaderError.openFailed(name, errno: errno) }
        defer { close(descriptor) }
        var info = stat()
        guard fstat(descriptor, &info) == 0 else { throw ReaderError.openFailed(name, errno: errno) }
        let size = Int(info.st_size)
        guard size >= layout.byteCount else {
            throw ReaderError.wrongSize(name, bytes: size, expected: layout.byteCount)
        }
        guard let pointer = mmap(nil, size, PROT_READ, MAP_PRIVATE, descriptor, 0),
            pointer != MAP_FAILED
        else { throw ReaderError.mapFailed(name, errno: errno) }
        madvise(pointer, size, MADV_RANDOM)

        self.base = pointer
        self.length = size
        self.extras = extras
        self.layout = layout
        self.groupSize = config.groupSize
        var tables: [Int: [Qwen4EngramLayout.Table]] = [:]
        var sizes: [Int: [Int]] = [:]
        var multipliers: [Int: [UInt64]] = [:]
        for (index, layer) in extras.engramLayers.enumerated() {
            let own = layout.tables(layer: layer).sorted { $0.head < $1.head }
            tables[layer] = own
            sizes[layer] = own.map(\.rows)
            multipliers[layer] = extras.multipliers(engramIndex: index, vocabSize: config.vocabSize)
        }
        self.tables = tables
        self.sizes = sizes
        self.multipliers = multipliers
    }

    deinit { munmap(base, length) }

    /// The concatenated rows for one token, `engramEmbedDim` floats.
    ///
    /// - Parameter history: the `ngramSize - 1` tokens before this one, oldest first, with the
    ///   end token standing in for positions before the start.
    public func read(
        layer: Int, token: Int, history: [Int], into destination: UnsafeMutableBufferPointer<Float>
    ) {
        guard let tables = tables[layer], let sizes = sizes[layer],
            let multipliers = multipliers[layer]
        else { preconditionFailure("layer \(layer) has no engram") }
        precondition(destination.count == extras.engramEmbedDim)
        let rows = extras.rows(
            token: token, history: history, sizes: sizes, multipliers: multipliers)
        let width = extras.ngramHeadDim
        let bytes = UnsafeRawBufferPointer(start: base, count: length)
        for (head, table) in tables.enumerated() {
            let slice = UnsafeMutableBufferPointer(
                rebasing: destination[(head * width)..<((head + 1) * width)])
            MLXAffineRow.read(
                row: rows[head], into: slice, bytes: bytes, layout: table.quantization,
                words: table.weightsOffset, scales: table.scalesOffset,
                biases: table.biasesOffset, bits: extras.engramBits, groupSize: groupSize)
        }
    }
}
