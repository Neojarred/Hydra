import Foundation
import HydraCore
import HydraFormat
import Metal

/// Reads one row of an MLX affine-quantized matrix on the CPU.
///
/// Written once and shared, because both quantized checkpoints need exactly this and for the
/// same reason: the embedding table is read a row at a time on the way in, by the CPU, before
/// anything reaches the GPU. Reading it as BF16, which is what the unquantized path does, yields
/// packed integers reinterpreted as floats: finite, enormous, and nothing to do with the token.
///
/// A second transcription of `q · scale + bias` is a second chance to get the group arithmetic
/// wrong, so there is one.
public enum MLXAffineRow {

    /// Dequantizes row `index` into `destination`, which must be `layout.cols` long.
    ///
    /// - Parameters:
    ///   - words, scales, biases: byte offsets of the three tensors within `bytes`.
    public static func read(
        row index: Int, into destination: UnsafeMutableBufferPointer<Float>,
        bytes: UnsafeRawBufferPointer, layout: MLXAffineLayout,
        words: Int, scales: Int, biases: Int, bits: Int, groupSize: Int
    ) {
        precondition(destination.count == layout.cols)
        let mask = UInt64((1 << bits) - 1)
        let wordBase = words + index * layout.wordsPerRow * 4
        let groupBase = scales + index * layout.groupsPerRow * 2
        let biasBase = biases + index * layout.groupsPerRow * 2

        func word(_ i: Int) -> UInt64 {
            // The word past the end of the row is only ever read for its zero high bits, and
            // only when a value ends exactly on the boundary; never load it.
            guard i < layout.wordsPerRow else { return 0 }
            return UInt64(UInt32(littleEndian: bytes.loadUnaligned(
                fromByteOffset: wordBase + i * 4, as: UInt32.self)))
        }

        // One rule for every width: value `c` starts at bit `c · bits` of the row's bit stream.
        // At 4 and 8 bits no value straddles a word and this is the per-word unpacking it
        // always was; at 6 bits one value in sixteen spans two words, and reading the pair as
        // one 64-bit quantity is what makes that case not a case.
        for column in 0..<layout.cols {
            let bit = column * bits
            let pair = word(bit >> 5) | (word((bit >> 5) + 1) << 32)
            let q = Float((pair >> UInt64(bit & 31)) & mask)
            let group = column / groupSize
            let scale = BF16.toFloat(
                UInt16(littleEndian: bytes.loadUnaligned(
                    fromByteOffset: groupBase + group * 2, as: UInt16.self)))
            let bias = BF16.toFloat(
                UInt16(littleEndian: bytes.loadUnaligned(
                    fromByteOffset: biasBase + group * 2, as: UInt16.self)))
            destination[column] = q * scale + bias
        }
    }
}
