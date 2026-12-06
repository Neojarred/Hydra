import Foundation
import Metal

/// The dispatches only Qwen 4 makes (D-030). Every one takes a token count, so decoding is the
/// one-token case of prefill and the two cannot drift apart.
extension ForwardEncoder {

    public typealias Span = (buffer: MTLBuffer, offset: Int)

    /// RMS norm over each `size`-wide group of every token's row, then a per-element weight.
    public func qwen4GroupRMSNorm(
        input: Span, weight: Span, output: Span,
        tokens: Int, groups: Int, size: Int, eps: Float, in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(groups), UInt32(size))
        var epsilon = eps
        try encode(
            "qwen4_group_rms_norm", in: commandBuffer,
            threadgroups: tokens * groups, threadsPerThreadgroup: 256
        ) {
            $0.setBuffer(input.buffer, offset: input.offset, index: 0)
            $0.setBuffer(weight.buffer, offset: weight.offset, index: 1)
            $0.setBuffer(output.buffer, offset: output.offset, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 3)
            $0.setBytes(&epsilon, length: 4, index: 4)
        }
    }

    public func qwen4HyperSquash(
        down: MTLBuffer, output: MTLBuffer, tokens: Int, downRows: Int, rank: Int, streams: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(UInt32(tokens), UInt32(downRows), UInt32(rank), UInt32(streams))
        try encodeLinear("qwen4_hyper_squash", in: commandBuffer, elements: tokens * rank) {
            $0.setBuffer(down, offset: 0, index: 0)
            $0.setBuffer(output, offset: 0, index: 1)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 2)
        }
    }

    public func qwen4HyperMix(
        up: MTLBuffer, normed: MTLBuffer, down: MTLBuffer, mixed: Span, inject: MTLBuffer,
        tokens: Int, size: Int, streams: Int, rank: Int, downRows: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(UInt32(tokens), UInt32(size), UInt32(streams), UInt32(rank))
        var rows = UInt32(downRows)
        try encodeLinear("qwen4_hyper_mix", in: commandBuffer, elements: tokens * size) {
            $0.setBuffer(up, offset: 0, index: 0)
            $0.setBuffer(normed, offset: 0, index: 1)
            $0.setBuffer(down, offset: 0, index: 2)
            $0.setBuffer(mixed.buffer, offset: mixed.offset, index: 3)
            $0.setBuffer(inject, offset: 0, index: 4)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
            $0.setBytes(&rows, length: 4, index: 6)
        }
    }

    public func qwen4HyperInject(
        hidden: MTLBuffer, x: Span, inject: MTLBuffer, tokens: Int, size: Int, streams: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(UInt32(tokens), UInt32(size), UInt32(streams), 0)
        try encodeLinear(
            "qwen4_hyper_inject", in: commandBuffer, elements: tokens * streams * size
        ) {
            $0.setBuffer(hidden, offset: 0, index: 0)
            $0.setBuffer(x.buffer, offset: x.offset, index: 1)
            $0.setBuffer(inject, offset: 0, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
        }
    }

    public func qwen4HyperTile(
        input: MTLBuffer, hidden: MTLBuffer, tokens: Int, size: Int, streams: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(UInt32(tokens), UInt32(size), UInt32(streams), 0)
        try encodeLinear(
            "qwen4_hyper_tile", in: commandBuffer, elements: tokens * streams * size
        ) {
            $0.setBuffer(input, offset: 0, index: 0)
            $0.setBuffer(hidden, offset: 0, index: 1)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 2)
        }
    }

    public func qwen4EngramGate(
        key: MTLBuffer, query: MTLBuffer, value: MTLBuffer, gated: MTLBuffer,
        tokens: Int, streams: Int, size: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD2<UInt32>(UInt32(streams), UInt32(size))
        try encode(
            "qwen4_engram_gate", in: commandBuffer,
            threadgroups: tokens * streams, threadsPerThreadgroup: 256
        ) {
            $0.setBuffer(key, offset: 0, index: 0)
            $0.setBuffer(query, offset: 0, index: 1)
            $0.setBuffer(value, offset: 0, index: 2)
            $0.setBuffer(gated, offset: 0, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
        }
    }

    public func qwen4EngramConv(
        hidden: MTLBuffer, gated: MTLBuffer, normed: MTLBuffer, weight: Span, state: MTLBuffer,
        tokens: Int, channels: Int, kernel: Int, dilation: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        precondition((kernel - 1) * dilation <= 32 && kernel <= 8, "engram conv too wide")
        var dims = SIMD4<UInt32>(
            UInt32(tokens), UInt32(channels), UInt32(kernel), UInt32(dilation))
        try encodeLinear("qwen4_engram_conv", in: commandBuffer, elements: channels) {
            $0.setBuffer(hidden, offset: 0, index: 0)
            $0.setBuffer(gated, offset: 0, index: 1)
            $0.setBuffer(normed, offset: 0, index: 2)
            $0.setBuffer(weight.buffer, offset: weight.offset, index: 3)
            $0.setBuffer(state, offset: 0, index: 4)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
        }
    }

    public func qwen4IndexerSplit(
        qk: MTLBuffer, query: MTLBuffer, ring: MTLBuffer,
        tokens: Int, heads: Int, dim: Int, ratio: Int, firstPosition: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(UInt32(tokens), UInt32(heads), UInt32(dim), UInt32(ratio))
        var first = UInt32(firstPosition)
        try encodeLinear(
            "qwen4_indexer_split", in: commandBuffer, elements: tokens * (heads + 1) * dim
        ) {
            $0.setBuffer(qk, offset: 0, index: 0)
            $0.setBuffer(query, offset: 0, index: 1)
            $0.setBuffer(ring, offset: 0, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
            $0.setBytes(&first, length: 4, index: 4)
        }
    }

    /// Block keys for blocks `firstBlock ..< firstBlock + count`. Must run **before**
    /// `qwen4IndexerSplit` overwrites the ring with this chunk's tail.
    public func qwen4IndexerBlockKeys(
        qk: MTLBuffer, ring: MTLBuffer, norm: Span, blocks: MTLBuffer,
        heads: Int, dim: Int, ratio: Int, rotaryDim: Int, firstPosition: Int,
        firstBlock: Int, count: Int, theta: Float, eps: Float,
        axes: [SIMD4<UInt32>]? = nil,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        guard count > 0 else { return }
        // Each block's rotary position, its first token's three axes: linear for text, the
        // image's grid for a picture's tokens (D-030).
        let positions = axes ?? (0..<count).map {
            let p = UInt32((firstBlock + $0) * ratio)
            return SIMD4<UInt32>(p, p, p, 0)
        }
        precondition(positions.count == count, "one rotary position a block")
        let axesBytes = count * MemoryLayout<SIMD4<UInt32>>.stride
        let axesBuffer: MTLBuffer? = axesBytes > 4096
            ? positions.withUnsafeBytes {
                context.device.makeBuffer(
                    bytes: $0.baseAddress!, length: axesBytes, options: .storageModeShared)
            }
            : nil
        precondition(dim <= 256, "indexer head wider than the kernel's tile")
        var dims = SIMD4<UInt32>(UInt32(heads), UInt32(dim), UInt32(ratio), UInt32(rotaryDim))
        var range = SIMD2<UInt32>(UInt32(firstPosition), UInt32(firstBlock))
        var t = theta, e = eps
        try encode(
            "qwen4_indexer_block_keys", in: commandBuffer,
            threadgroups: count, threadsPerThreadgroup: max(32, (dim + 31) / 32 * 32)
        ) {
            $0.setBuffer(qk, offset: 0, index: 0)
            $0.setBuffer(ring, offset: 0, index: 1)
            $0.setBuffer(norm.buffer, offset: norm.offset, index: 2)
            $0.setBuffer(blocks, offset: 0, index: 3)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
            $0.setBytes(&range, length: MemoryLayout<SIMD2<UInt32>>.size, index: 5)
            $0.setBytes(&t, length: 4, index: 6)
            $0.setBytes(&e, length: 4, index: 7)
            let compute = $0
            if let axesBuffer {
                compute.setBuffer(axesBuffer, offset: 0, index: 8)
            } else {
                positions.withUnsafeBytes { raw in
                    compute.setBytes(raw.baseAddress!, length: axesBytes, index: 8)
                }
            }
        }
    }

    public func qwen4IndexerScores(
        query: MTLBuffer, blocks: MTLBuffer, scores: MTLBuffer,
        tokens: Int, heads: Int, dim: Int, blockCount: Int, stride: Int,
        firstPosition: Int, ratio: Int, in commandBuffer: MTLCommandBuffer
    ) throws {
        guard blockCount > 0 else { return }
        var dims = SIMD4<UInt32>(UInt32(heads), UInt32(dim), UInt32(blockCount), UInt32(stride))
        var where_ = SIMD2<UInt32>(UInt32(firstPosition), UInt32(ratio))
        let pipeline = try context.pipeline("qwen4_indexer_scores")
        let encoder = try context.encoder(for: commandBuffer, name: "qwen4_indexer_scores")
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(query, offset: 0, index: 0)
        encoder.setBuffer(blocks, offset: 0, index: 1)
        encoder.setBuffer(scores, offset: 0, index: 2)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
        encoder.setBytes(&where_, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
        let perGroup = 8
        encoder.dispatchThreadgroups(
            MTLSize(width: (blockCount + perGroup - 1) / perGroup, height: tokens, depth: 1),
            threadsPerThreadgroup: MTLSize(width: perGroup * 32, height: 1, depth: 1))
    }

    public func qwen4IndexerSelect(
        scores: MTLBuffer, positions: MTLBuffer, counts: MTLBuffer,
        tokens: Int, stride: Int, topK: Int, ratio: Int, maxPositions: Int, firstPosition: Int,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(
            UInt32(stride), UInt32(topK), UInt32(ratio), UInt32(maxPositions))
        var first = UInt32(firstPosition)
        try encode(
            "qwen4_indexer_select", in: commandBuffer,
            threadgroups: tokens, threadsPerThreadgroup: 1024
        ) {
            $0.setBuffer(scores, offset: 0, index: 0)
            $0.setBuffer(positions, offset: 0, index: 1)
            $0.setBuffer(counts, offset: 0, index: 2)
            $0.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
            $0.setBytes(&first, length: 4, index: 4)
        }
    }

    public func qwen4AttentionIndexed(
        query: MTLBuffer, keyCache: MTLBuffer, valueCache: MTLBuffer,
        positions: MTLBuffer, counts: MTLBuffer, output: MTLBuffer,
        tokens: Int, qHeads: Int, kvHeads: Int, headDim: Int, maxPositions: Int, smScale: Float,
        in commandBuffer: MTLCommandBuffer
    ) throws {
        var dims = SIMD4<UInt32>(
            UInt32(qHeads), UInt32(kvHeads), UInt32(headDim), UInt32(maxPositions))
        var scale = smScale
        let pipeline = try context.pipeline("qwen4_attention_indexed")
        let encoder = try context.encoder(for: commandBuffer, name: "qwen4_attention_indexed")
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(query, offset: 0, index: 0)
        encoder.setBuffer(keyCache, offset: 0, index: 1)
        encoder.setBuffer(valueCache, offset: 0, index: 2)
        encoder.setBuffer(positions, offset: 0, index: 3)
        encoder.setBuffer(counts, offset: 0, index: 4)
        encoder.setBuffer(output, offset: 0, index: 5)
        encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 6)
        encoder.setBytes(&scale, length: 4, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: qHeads, height: tokens, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(Self.attentionThreads, pipeline.maxTotalThreadsPerThreadgroup),
                height: 1, depth: 1))
    }
}
