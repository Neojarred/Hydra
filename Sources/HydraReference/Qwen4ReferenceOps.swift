import Foundation

/// Qwen 4's new operations on the CPU, in Double, transcribed from mlx-lm's `qwen4_exp`
/// `layers.py` (D-030). What the GPU kernels are checked against.
public enum Qwen4ReferenceOps {

    static func sigmoid(_ x: Double) -> Double { 1 / (1 + exp(-x)) }
    static func silu(_ x: Double) -> Double { x * sigmoid(x) }

    /// `RMSNorm(group_size=size)`: each group normed without a weight, then the whole row
    /// scaled by `weight`.
    public static func groupRMSNorm(
        _ x: [Double], weight: [Double], size: Int, eps: Double
    ) -> [Double] {
        var out = x
        for g in 0..<(x.count / size) {
            let span = (g * size)..<((g + 1) * size)
            let mean = x[span].reduce(0) { $0 + $1 * $1 } / Double(size)
            let inverse = 1 / (mean + eps).squareRoot()
            for i in span { out[i] = x[i] * inverse * weight[i] }
        }
        return out
    }

    /// `GatedResidual`: the sublayer's input and, with `injects`, each stream's weight.
    public static func hyperMix(
        hidden: [Double], norm: [Double], down: [[Double]], up: [[Double]],
        streams: Int, rank: Int, eps: Double, injects: Bool
    ) -> (mixed: [Double], inject: [Double]) {
        let size = hidden.count / streams
        let normed = groupRMSNorm(hidden, weight: norm, size: size, eps: eps)
        let d = down.map { row in zip(row, normed).reduce(0) { $0 + $1.0 * $1.1 } }
        let w = (0..<rank).map { silu(d[$0] / Double(streams)) }
        let u = up.map { row in sigmoid(zip(row, w).reduce(0) { $0 + $1.0 * $1.1 }) }
        var mixed = [Double](repeating: 0, count: size)
        for s in 0..<streams {
            for i in 0..<size { mixed[i] += u[s * size + i] * normed[s * size + i] }
        }
        mixed = mixed.map { $0 / Double(streams) }
        let inject = injects
            ? (0..<streams).map { 2 * sigmoid(d[rank + $0] / Double(streams)) } : []
        return (mixed, inject)
    }

    /// `_inject`: `x` added to every stream, scaled per stream.
    public static func inject(_ hidden: [Double], x: [Double], weights: [Double]) -> [Double] {
        var out = hidden
        for s in 0..<weights.count {
            for i in 0..<x.count { out[s * x.count + i] += x[i] * weights[s] }
        }
        return out
    }

    /// `PLELayer` for one token, without its convolution's history: the gated value.
    public static func engramGated(
        key: [Double], query: [Double], value: [Double], streams: Int
    ) -> [Double] {
        let size = value.count
        var out = [Double](repeating: 0, count: streams * size)
        for s in 0..<streams {
            var g = 0.0
            for i in 0..<size { g += key[s * size + i] * query[s * size + i] }
            g /= Double(size).squareRoot()
            g = (max(abs(g), 1e-6)).squareRoot() * (g > 0 ? 1 : (g < 0 ? -1 : 0))
            let w = sigmoid(g)
            for i in 0..<size { out[s * size + i] = w * value[i] }
        }
        return out
    }

    /// The dilated depthwise convolution over a sequence: `inputs[t]` is a token's row,
    /// `weight[c][j]`, history zero.
    public static func dilatedConv(
        _ inputs: [[Double]], weight: [[Double]], dilation: Int
    ) -> [[Double]] {
        let kernel = weight[0].count
        let channels = inputs[0].count
        return inputs.indices.map { t in
            (0..<channels).map { c in
                var acc = 0.0
                for j in 0..<kernel {
                    let source = t - (kernel - 1 - j) * dilation
                    if source >= 0 { acc += weight[c][j] * inputs[source][c] }
                }
                return silu(acc)
            }
        }
    }

    /// The indexer's selection for a query at `position`: the positions it attends to.
    ///
    /// `blockKeys[b]` already normed and rotated. Returns the sorted positions.
    public static func indexerPositions(
        query: [[Double]], blockKeys: [[Double]], position: Int, ratio: Int, topK: Int
    ) -> [Int] {
        let visible = (position + 1) / ratio
        if visible <= topK { return Array(0...position) }
        let dim = Double(query[0].count)
        let scores: [(Double, Int)] = (0..<visible).map { b in
            let s = query.reduce(0.0) { total, q in
                total + max(zip(q, blockKeys[b]).reduce(0) { $0 + $1.0 * $1.1 }, 0)
            }
            return (s / dim.squareRoot(), b)
        }
        let chosen = scores.sorted { $0.0 != $1.0 ? $0.0 > $1.0 : $0.1 < $1.1 }
            .prefix(topK).map(\.1).sorted()
        var out = chosen.flatMap { b in (0..<ratio).map { b * ratio + $0 } }
        out += Array((visible * ratio)...max(visible * ratio, position)).filter { $0 <= position }
        return out
    }
}
