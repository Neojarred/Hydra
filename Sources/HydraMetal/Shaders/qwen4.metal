// Concatenated after gemma.metal, qwen.metal and hy.metal: uses `bf16_to_float`, `kRowBlock`
// and `kBatchTile` from there.
//
// What Qwen 4 needs that no earlier model did (D-030): 5-bit MLX affine weights for the expert
// down projections, the four-stream hyper-connection around every sublayer, the engram gate
// at one layer, and the block-sparse attention its indexer chooses.

// MARK: - 5-bit affine

/// One 5-bit value from a unit of five words.
///
/// MLX writes a 5-bit row as one little-endian bit stream: value `v` occupies bits `5v` to
/// `5v + 4`, so thirty-two values fill exactly five words and four of them straddle a word
/// boundary (values 6, 12, 19 and 25). Called with a constant `v` inside unrolled loops, so
/// the word choice and both shifts fold away.
inline float q5_at(thread const uint *w, uint v) {
    const uint bit = v * 5u;
    const uint index = bit >> 5;
    const uint shift = bit & 31u;
    uint value = w[index] >> shift;
    if (shift > 27u) {
        value |= w[index + 1u] << (32u - shift);
    }
    return (float)(value & 31u);
}

/// `y = W · x` for a 5-bit MLX affine matrix, one simdgroup to a row.
///
/// The 6-bit kernel's shape with a unit of five words and thirty-two values. A unit never
/// straddles a group: groups are a multiple of thirty-two columns, which the Swift side
/// requires. The accumulation order is the one `mlx_affine_gemm_5` keeps per token.
[[kernel]] void mlx_affine_gemv_5(
    device const uint   *words   [[buffer(0)]],
    device const ushort *scales  [[buffer(1)]],
    device const ushort *biases  [[buffer(2)]],
    device const float  *x       [[buffer(3)]],
    device float        *y       [[buffer(4)]],
    constant uint4      &dims    [[buffer(5)]],  // (rows, cols, 5, groupSize)
    uint  group     [[threadgroup_position_in_grid]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint rows = dims.x, cols = dims.y, groupSize = dims.w;
    const uint row = group * simdCount + simd;
    if (row >= rows) { return; }

    const uint wordsPerRow  = cols * 5u / 32u;
    const uint groupsPerRow = cols / groupSize;
    const uint units = cols / 32u;

    device const uint   *w = words  + (ulong)row * wordsPerRow;
    device const ushort *s = scales + (ulong)row * groupsPerRow;
    device const ushort *b = biases + (ulong)row * groupsPerRow;

    float acc = 0.0f;
    for (uint u = lane; u < units; u += 32u) {
        uint unit[5];
        for (uint k = 0; k < 5u; ++k) { unit[k] = w[5u * u + k]; }
        const uint base = u * 32u;
        const uint g = base / groupSize;
        float dotQX = 0.0f;
        float sumX  = 0.0f;
        for (uint v = 0; v < 32u; ++v) {
            const float xv = x[base + v];
            dotQX = fma(q5_at(unit, v), xv, dotQX);
            sumX += xv;
        }
        acc = fma(bf16_to_float(s[g]), dotQX, fma(bf16_to_float(b[g]), sumX, acc));
    }

    const float total = simd_sum(acc);
    if (lane == 0) { y[row] = total; }
}

/// `Y = W · X` for a 5-bit MLX affine matrix, blocked in rows and tokens.
///
/// `mlx_affine_gemm_6` with the five-word unit; `Σx` comes from `chunk_sums` at thirty-two
/// values a chunk, and each token's arithmetic is exactly the GEMV's.
template <uint TB>
[[kernel]] void mlx_affine_gemm_5_t(
    device const uint   *words   [[buffer(0)]],
    device const ushort *scales  [[buffer(1)]],
    device const ushort *biases  [[buffer(2)]],
    device const float  *x       [[buffer(3)]],  // [cols][paddedTokens], transposed
    device float        *y       [[buffer(4)]],  // [tokens][rows]
    constant uint4      &dims    [[buffer(5)]],  // (rows, cols, tokens, groupSize)
    constant uint       &padded  [[buffer(6)]],
    device const float  *sums    [[buffer(7)]],  // [units][paddedTokens]
    uint  group     [[threadgroup_position_in_grid]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint rows = dims.x, cols = dims.y, tokens = dims.z, groupSize = dims.w;

    constexpr uint RB = kRowBlock;
    constexpr uint VEC = TB / 4u;

    const uint row0 = (group * simdCount + simd) * RB;
    if (row0 >= rows) { return; }
    const uint rowSpan = min(RB, rows - row0);

    const uint wordsPerRow  = cols * 5u / 32u;
    const uint groupsPerRow = cols / groupSize;
    const uint units = cols / 32u;

    for (uint t0 = 0; t0 < tokens; t0 += TB) {
        const uint span = min(TB, tokens - t0);

        float acc[RB][TB];
        for (uint r = 0; r < RB; ++r) {
            for (uint i = 0; i < TB; ++i) { acc[r][i] = 0.0f; }
        }

        for (uint u = lane; u < units; u += 32u) {
            const uint base = u * 32u;
            const uint g = base / groupSize;

            uint unit[RB][5];
            for (uint r = 0; r < RB; ++r) {
                const ulong at = (ulong)(row0 + r) * wordsPerRow + 5u * u;
                const bool live = r < rowSpan;
                for (uint k = 0; k < 5u; ++k) { unit[r][k] = live ? words[at + k] : 0u; }
            }

            float dotQX[RB][TB];
            for (uint r = 0; r < RB; ++r) {
                for (uint i = 0; i < TB; ++i) { dotQX[r][i] = 0.0f; }
            }

            for (uint v = 0; v < 32u; ++v) {
                device const float4 *xt = reinterpret_cast<device const float4 *>(
                    x + (ulong)(base + v) * padded + t0);
                float4 xv[VEC];
                for (uint k = 0; k < VEC; ++k) { xv[k] = xt[k]; }
                for (uint r = 0; r < RB; ++r) {
                    const float q = q5_at(unit[r], v);
                    for (uint k = 0; k < VEC; ++k) {
                        dotQX[r][k * 4 + 0] = fma(q, xv[k].x, dotQX[r][k * 4 + 0]);
                        dotQX[r][k * 4 + 1] = fma(q, xv[k].y, dotQX[r][k * 4 + 1]);
                        dotQX[r][k * 4 + 2] = fma(q, xv[k].z, dotQX[r][k * 4 + 2]);
                        dotQX[r][k * 4 + 3] = fma(q, xv[k].w, dotQX[r][k * 4 + 3]);
                    }
                }
            }

            device const float4 *cs =
                reinterpret_cast<device const float4 *>(sums + (ulong)u * padded + t0);
            float4 sx[VEC];
            for (uint k = 0; k < VEC; ++k) { sx[k] = cs[k]; }

            for (uint r = 0; r < rowSpan; ++r) {
                const float scale = bf16_to_float(scales[(ulong)(row0 + r) * groupsPerRow + g]);
                const float bias  = bf16_to_float(biases[(ulong)(row0 + r) * groupsPerRow + g]);
                for (uint k = 0; k < VEC; ++k) {
                    acc[r][k * 4 + 0] =
                        fma(scale, dotQX[r][k * 4 + 0], fma(bias, sx[k].x, acc[r][k * 4 + 0]));
                    acc[r][k * 4 + 1] =
                        fma(scale, dotQX[r][k * 4 + 1], fma(bias, sx[k].y, acc[r][k * 4 + 1]));
                    acc[r][k * 4 + 2] =
                        fma(scale, dotQX[r][k * 4 + 2], fma(bias, sx[k].z, acc[r][k * 4 + 2]));
                    acc[r][k * 4 + 3] =
                        fma(scale, dotQX[r][k * 4 + 3], fma(bias, sx[k].w, acc[r][k * 4 + 3]));
                }
            }
        }

        for (uint r = 0; r < RB; ++r) {
            for (uint i = 0; i < TB; ++i) {
                const float total = simd_sum(acc[r][i]);
                if (lane == 0u && i < span && r < rowSpan) {
                    y[(ulong)(t0 + i) * rows + row0 + r] = total;
                }
            }
        }
    }
}

template [[host_name("mlx_affine_gemm_5")]] kernel void
mlx_affine_gemm_5_t<kBatchTile>(
    device const uint *, device const ushort *, device const ushort *,
    device const float *, device float *, constant uint4 &, constant uint &,
    device const float *, uint, uint, uint, uint);

template [[host_name("mlx_affine_gemm_5_t4")]] kernel void
mlx_affine_gemm_5_t<4u>(
    device const uint *, device const ushort *, device const ushort *,
    device const float *, device float *, constant uint4 &, constant uint &,
    device const float *, uint, uint, uint, uint);

// MARK: - Hyper-connection

/// RMS norm over each `size`-wide group of a row, then a per-element weight.
///
/// The four streams are normalized **separately** and scaled by one 8192-wide weight:
/// `RMSNorm(group_size=2048)` in the reference, which norms each stream without a weight and
/// then multiplies the whole row. One threadgroup a (token, group).
kernel void qwen4_group_rms_norm(
    device const float  *x      [[buffer(0)]],  // [tokens][groups * size]
    device const ushort *weight [[buffer(1)]],  // BF16, [groups * size]
    device float        *out    [[buffer(2)]],
    constant uint2      &dims   [[buffer(3)]],  // (groups, size)
    constant float      &eps    [[buffer(4)]],
    uint which     [[threadgroup_position_in_grid]],
    uint lane      [[thread_position_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]])
{
    const uint groups = dims.x, size = dims.y;
    const uint token = which / groups, group = which % groups;
    const ulong base = (ulong)token * groups * size + (ulong)group * size;
    device const float *xi = x + base;
    device float *oi = out + base;
    device const ushort *w = weight + (ulong)group * size;

    float partial = 0.0f;
    for (uint i = lane; i < size; i += laneCount) { partial += xi[i] * xi[i]; }
    threadgroup float shared[32];
    partial = simd_sum(partial);
    if (lane % 32u == 0) { shared[lane / 32u] = partial; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inverse;
    if (lane == 0) {
        float total = 0.0f;
        for (uint s = 0; s < (laneCount + 31u) / 32u; ++s) { total += shared[s]; }
        inverse = rsqrt(total / (float)size + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < size; i += laneCount) {
        oi[i] = xi[i] * inverse * bf16_to_float(w[i]);
    }
}

/// `silu(down[:rank] / streams)`, the low-rank mix's activation, per token.
kernel void qwen4_hyper_squash(
    device const float *down [[buffer(0)]],  // [tokens][downRows]
    device float       *w    [[buffer(1)]],  // [tokens][rank]
    constant uint4     &dims [[buffer(2)]],  // (tokens, downRows, rank, streams)
    uint gid [[thread_position_in_grid]])
{
    const uint tokens = dims.x, downRows = dims.y, rank = dims.z;
    if (gid >= tokens * rank) { return; }
    const uint token = gid / rank, i = gid % rank;
    const float v = down[(ulong)token * downRows + i] / (float)dims.w;
    w[gid] = v / (1.0f + exp(-v));
}

/// The sublayer's input and, when the layer injects, each stream's write weight.
///
/// `mixed[d] = mean_s(sigmoid(up[s·size + d]) · normed[s·size + d])` and
/// `inject[s] = 2 · sigmoid(down[rank + s] / streams)`. One thread a (token, column).
kernel void qwen4_hyper_mix(
    device const float *up     [[buffer(0)]],  // [tokens][streams * size], pre-sigmoid
    device const float *normed [[buffer(1)]],  // [tokens][streams * size]
    device const float *down   [[buffer(2)]],  // [tokens][downRows]
    device float       *mixed  [[buffer(3)]],  // [tokens][size]
    device float       *inject [[buffer(4)]],  // [tokens][streams]
    constant uint4     &dims   [[buffer(5)]],  // (tokens, size, streams, rank)
    constant uint      &downRows [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    const uint tokens = dims.x, size = dims.y, streams = dims.z, rank = dims.w;
    if (gid >= tokens * size) { return; }
    const uint token = gid / size, d = gid % size;
    const ulong row = (ulong)token * streams * size;
    float total = 0.0f;
    for (uint s = 0; s < streams; ++s) {
        const float u = up[row + s * size + d];
        total += normed[row + s * size + d] / (1.0f + exp(-u));
    }
    mixed[gid] = total / (float)streams;
    if (d < streams && downRows > rank) {
        const float logit = down[(ulong)token * downRows + rank + d] / (float)streams;
        inject[token * streams + d] = 2.0f / (1.0f + exp(-logit));
    }
}

/// `h[s·size + d] += x[d] · inject[s]`, every stream of every token.
kernel void qwen4_hyper_inject(
    device float       *h      [[buffer(0)]],  // [tokens][streams * size]
    device const float *x      [[buffer(1)]],  // [tokens][size]
    device const float *inject [[buffer(2)]],  // [tokens][streams]
    constant uint4     &dims   [[buffer(3)]],  // (tokens, size, streams, _)
    uint gid [[thread_position_in_grid]])
{
    const uint tokens = dims.x, size = dims.y, streams = dims.z;
    if (gid >= tokens * streams * size) { return; }
    const uint token = gid / (streams * size);
    const uint rest = gid % (streams * size);
    const uint s = rest / size, d = rest % size;
    h[gid] += x[token * size + d] * inject[token * streams + s];
}

/// The embedding repeated into every stream: `tile(embed, streams)`.
kernel void qwen4_hyper_tile(
    device const float *x    [[buffer(0)]],  // [tokens][size]
    device float       *h    [[buffer(1)]],  // [tokens][streams * size]
    constant uint4     &dims [[buffer(2)]],  // (tokens, size, streams, _)
    uint gid [[thread_position_in_grid]])
{
    const uint tokens = dims.x, size = dims.y, streams = dims.z;
    if (gid >= tokens * streams * size) { return; }
    const uint token = gid / (streams * size);
    const uint d = (gid % (streams * size)) % size;
    h[gid] = x[token * size + d];
}

// MARK: - Engram

/// Each stream's gate on the engram value, and the gated value written into every stream.
///
/// `g = (key_s · query_s) / sqrt(size)`, then `sign(g) · sqrt(max(|g|, 1e-6))`, then
/// `gated[s·size + d] = sigmoid(g) · value[d]`. One threadgroup a (token, stream).
kernel void qwen4_engram_gate(
    device const float *key    [[buffer(0)]],  // [tokens][streams * size], normed
    device const float *query  [[buffer(1)]],  // [tokens][streams * size], normed
    device const float *value  [[buffer(2)]],  // [tokens][size]
    device float       *gated  [[buffer(3)]],  // [tokens][streams * size]
    constant uint2     &dims   [[buffer(4)]],  // (streams, size)
    uint which     [[threadgroup_position_in_grid]],
    uint lane      [[thread_position_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]])
{
    const uint streams = dims.x, size = dims.y;
    const uint token = which / streams, s = which % streams;
    const ulong base = (ulong)token * streams * size + (ulong)s * size;
    float partial = 0.0f;
    for (uint i = lane; i < size; i += laneCount) { partial += key[base + i] * query[base + i]; }
    threadgroup float shared[32];
    partial = simd_sum(partial);
    if (lane % 32u == 0) { shared[lane / 32u] = partial; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float weight;
    if (lane == 0) {
        float total = 0.0f;
        for (uint k = 0; k < (laneCount + 31u) / 32u; ++k) { total += shared[k]; }
        float g = total / sqrt((float)size);
        g = sqrt(max(fabs(g), 1e-6f)) * sign(g);
        weight = 1.0f / (1.0f + exp(-g));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *v = value + (ulong)token * size;
    for (uint i = lane; i < size; i += laneCount) { gated[base + i] = weight * v[i]; }
}

/// The engram's dilated short convolution, and its sum into the streams.
///
/// `h += gated + silu(Σ_j w[c, j] · normed[t - (kernel-1-j)·dilation])` per channel, over a
/// chunk of tokens in order, with the history the previous call left in `state`. One thread a
/// channel, which walks the chunk: the recurrence is in the token index, as the causal
/// convolution's is.
kernel void qwen4_engram_conv(
    device float        *h      [[buffer(0)]],  // [tokens][channels], += here
    device const float  *gated  [[buffer(1)]],  // [tokens][channels]
    device const float  *normed [[buffer(2)]],  // [tokens][channels]
    device const ushort *weight [[buffer(3)]],  // BF16, [channels][kernel]
    device float        *state  [[buffer(4)]],  // [history][channels], oldest first
    constant uint4      &dims   [[buffer(5)]],  // (tokens, channels, kernel, dilation)
    uint c [[thread_position_in_grid]])
{
    const uint tokens = dims.x, channels = dims.y, kernelSize = dims.z, dilation = dims.w;
    if (c >= channels) { return; }
    const uint history = (kernelSize - 1u) * dilation;
    constexpr uint maxHistory = 32u;
    float past[maxHistory];
    for (uint i = 0; i < history; ++i) { past[i] = state[(ulong)i * channels + c]; }
    float w[8];
    for (uint j = 0; j < kernelSize; ++j) { w[j] = bf16_to_float(weight[c * kernelSize + j]); }

    for (uint t = 0; t < tokens; ++t) {
        const float xn = normed[(ulong)t * channels + c];
        float acc = w[kernelSize - 1u] * xn;
        for (uint j = 0; j + 1u < kernelSize; ++j) { acc += w[j] * past[j * dilation]; }
        const float y = acc / (1.0f + exp(-acc));
        h[(ulong)t * channels + c] += gated[(ulong)t * channels + c] + y;
        for (uint i = 0; i + 1u < history; ++i) { past[i] = past[i + 1u]; }
        if (history > 0u) { past[history - 1u] = xn; }
    }
    for (uint i = 0; i < history; ++i) { state[(ulong)i * channels + c] = past[i]; }
}

// MARK: - Indexer

/// The indexer's query heads and its one raw key, split out of `index_qk_proj`, and the raw
/// key kept in a four-row ring until its block completes.
kernel void qwen4_indexer_split(
    device const float *qk    [[buffer(0)]],  // [tokens][(heads + 1) * dim]
    device float       *query [[buffer(1)]],  // [tokens][heads * dim]
    device float       *ring  [[buffer(2)]],  // [ratio][dim], row = position % ratio
    constant uint4     &dims  [[buffer(3)]],  // (tokens, heads, dim, ratio)
    constant uint      &firstPosition [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint tokens = dims.x, heads = dims.y, dim = dims.z, ratio = dims.w;
    const uint width = (heads + 1u) * dim;
    if (gid >= tokens * width) { return; }
    const uint token = gid / width, i = gid % width;
    const float v = qk[gid];
    if (i < heads * dim) {
        query[token * heads * dim + i] = v;
    } else {
        // Raw keys for a whole chunk: a chunk can complete several blocks, so the ring is
        // only the tail. The block keys read the chunk's own rows (`qwen4_indexer_block_keys`).
        const uint position = firstPosition + token;
        if (token + ratio >= tokens) {
            ring[(position % ratio) * dim + (i - heads * dim)] = v;
        }
    }
}

/// The key of every block that completes in this chunk: the mean of its four raw keys,
/// normed, rotated to the block's **first** position.
///
/// A block's raw keys are partly in the ring (from earlier calls) and partly in this chunk's
/// projection output. One threadgroup a block, one thread a component.
kernel void qwen4_indexer_block_keys(
    device const float  *qk      [[buffer(0)]],  // [tokens][(heads + 1) * dim]
    device const float  *ring    [[buffer(1)]],  // [ratio][dim], before this chunk
    device const ushort *norm    [[buffer(2)]],  // BF16, [dim]
    device float        *blocks  [[buffer(3)]],  // [maxBlocks][dim]
    constant uint4      &dims    [[buffer(4)]],  // (heads, dim, ratio, rotaryDim)
    constant uint2      &range   [[buffer(5)]],  // (firstPosition, firstBlock)
    constant float      &theta   [[buffer(6)]],
    constant float      &eps     [[buffer(7)]],
    device const uint4  *axes    [[buffer(8)]],  // [count], the block's first token's (t, h, w)
    uint which [[threadgroup_position_in_grid]],
    uint i     [[thread_position_in_threadgroup]])
{
    const uint heads = dims.x, dim = dims.y, ratio = dims.z, rotary = dims.w;
    const uint firstPosition = range.x;
    const uint block = range.y + which;
    const uint width = (heads + 1u) * dim;
    threadgroup float pooled[256];
    threadgroup float shared[32];

    if (i < dim) {
        float total = 0.0f;
        for (uint r = 0; r < ratio; ++r) {
            const uint position = block * ratio + r;
            total += position >= firstPosition
                ? qk[(ulong)(position - firstPosition) * width + heads * dim + i]
                : ring[(position % ratio) * dim + i];
        }
        pooled[i] = total / (float)ratio;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float partial = i < dim ? pooled[i] * pooled[i] : 0.0f;
    partial = simd_sum(partial);
    if (i % 32u == 0) { shared[i / 32u] = partial; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0) {
        float total = 0.0f;
        for (uint s = 0; s < (dim + 31u) / 32u; ++s) { total += shared[s]; }
        shared[0] = rsqrt(total / (float)dim + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = shared[0];
    if (i < dim) { pooled[i] = pooled[i] * inverse * bf16_to_float(norm[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < dim) {
        const uint halfRotary = rotary / 2u;
        float v = pooled[i];
        if (i < rotary) {
            const uint pair = i % halfRotary;
            const float frequency = pow(theta, -2.0f * (float)pair / (float)rotary);
            // Interleaved multimodal rotary: frequency j turns with axis j % 3, as the
            // attention's own tables do. For text all three axes are the same position.
            const uint4 at = axes[which];
            const uint axis = pair % 3u;
            const float position = (float)(axis == 0u ? at.x : (axis == 1u ? at.y : at.z));
            const float angle = position * frequency;
            const float c = cos(angle), s = sin(angle);
            v = i < halfRotary
                ? pooled[i] * c - pooled[i + halfRotary] * s
                : pooled[i] * c + pooled[i - halfRotary] * s;
        }
        blocks[(ulong)block * dim + i] = v;
    }
}

/// Each query's score against each block it can see: `Σ_h relu(q_h · k) / sqrt(dim)`.
///
/// A block is visible to the query at position `p` when it is complete by then,
/// `block < (p + 1) / ratio`. One simdgroup a (block, token); invisible blocks score `-inf`.
kernel void qwen4_indexer_scores(
    device const float *query  [[buffer(0)]],  // [tokens][heads * dim], normed and rotated
    device const float *blocks [[buffer(1)]],  // [maxBlocks][dim]
    device float       *scores [[buffer(2)]],  // [tokens][stride]
    constant uint4     &dims   [[buffer(3)]],  // (heads, dim, blockCount, stride)
    constant uint2     &where_ [[buffer(4)]],  // (firstPosition, ratio)
    uint2 group [[threadgroup_position_in_grid]],
    uint  simd  [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint heads = dims.x, dim = dims.y, blockCount = dims.z, stride = dims.w;
    const uint block = group.x * simdCount + simd;
    const uint token = group.y;
    if (block >= blockCount) { return; }
    const uint position = where_.x + token;
    const uint visible = (position + 1u) / where_.y;
    if (block >= visible) {
        if (lane == 0) { scores[(ulong)token * stride + block] = -INFINITY; }
        return;
    }
    device const float *k = blocks + (ulong)block * dim;
    device const float *q = query + (ulong)token * heads * dim;
    float total = 0.0f;
    for (uint h = 0; h < heads; ++h) {
        float partial = 0.0f;
        for (uint i = lane; i < dim; i += 32u) { partial += q[h * dim + i] * k[i]; }
        total += max(simd_sum(partial), 0.0f);
    }
    if (lane == 0) { scores[(ulong)token * stride + block] = total / sqrt((float)dim); }
}

/// A float's bits, ordered so that a larger float is a larger key.
inline uint qwen4_order_key(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// Each query's key positions: the top `k` blocks it can see, every token of each, then the
/// tokens of its own incomplete block up to itself.
///
/// The top `k` by a radix select on the score's bits, four passes of eight, one threadgroup a
/// token. Ties at the threshold go to the lower block, so the selection is deterministic. The
/// positions come out in block order, which is not the reference's order and changes nothing:
/// attention is a sum over the set. A query that sees `k` blocks or fewer gets every position,
/// which is the reference's dense causal attention, exactly.
kernel void qwen4_indexer_select(
    device const float *scores    [[buffer(0)]],  // [tokens][stride]
    device uint        *positions [[buffer(1)]],  // [tokens][maxPositions]
    device uint        *counts    [[buffer(2)]],  // [tokens]
    constant uint4     &dims      [[buffer(3)]],  // (stride, topK, ratio, maxPositions)
    constant uint      &firstPosition [[buffer(4)]],
    uint token     [[threadgroup_position_in_grid]],
    uint lane      [[thread_position_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]])
{
    const uint stride = dims.x, topK = dims.y, ratio = dims.z, maxPositions = dims.w;
    const uint position = firstPosition + token;
    const uint visible = (position + 1u) / ratio;
    device const float *s = scores + (ulong)token * stride;
    device uint *out = positions + (ulong)token * maxPositions;

    threadgroup uint histogram[256];
    threadgroup uint prefix[1024];
    threadgroup uint chosen[2];   // (threshold key, ties still to take)
    threadgroup uint written;

    if (visible <= topK) {
        // Every block: dense causal, positions 0 ... position.
        for (uint p = lane; p <= position; p += laneCount) { out[p] = p; }
        if (lane == 0) { counts[token] = position + 1u; }
        return;
    }

    // --- Radix select: the key of the topK-th largest, and how many ties at it to keep ---
    uint wantedPrefix = 0u, wantedMask = 0u, remaining = topK;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint b = lane; b < 256u; b += laneCount) { histogram[b] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = lane; b < visible; b += laneCount) {
            const uint key = qwen4_order_key(s[b]);
            if ((key & wantedMask) == wantedPrefix) {
                atomic_fetch_add_explicit(
                    (threadgroup atomic_uint *)&histogram[(key >> shift) & 255u], 1u,
                    memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            uint above = 0u;
            uint digit = 255u;
            for (int d = 255; d >= 0; --d) {
                const uint n = histogram[d];
                if (above + n >= remaining) { digit = (uint)d; break; }
                above += n;
            }
            chosen[0] = digit;
            chosen[1] = remaining - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wantedPrefix |= chosen[0] << shift;
        wantedMask |= 255u << shift;
        remaining = chosen[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint threshold = wantedPrefix;
    // `remaining` is how many blocks whose key equals the threshold are taken.

    // --- Compaction in block order, a tile of `laneCount` blocks at a time ---
    if (lane == 0) { written = 0u; chosen[1] = remaining; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0; base < visible; base += laneCount) {
        const uint b = base + lane;
        const uint key = b < visible ? qwen4_order_key(s[b]) : 0u;
        const bool above = b < visible && key > threshold;
        const bool tie = b < visible && key == threshold;
        // Ties first, so each knows how many earlier ties were taken.
        prefix[lane] = tie ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint offset = 1; offset < laneCount; offset <<= 1) {
            const uint add = lane >= offset ? prefix[lane - offset] : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix[lane] += add;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint tiesBefore = prefix[lane] - (tie ? 1u : 0u);
        const uint tiesLeft = chosen[1];
        const bool take = above || (tie && tiesBefore < tiesLeft);
        const uint tiesTaken = min(prefix[laneCount - 1u], tiesLeft);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix[lane] = take ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint offset = 1; offset < laneCount; offset <<= 1) {
            const uint add = lane >= offset ? prefix[lane - offset] : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix[lane] += add;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (take) {
            const uint slot = written + prefix[lane] - 1u;
            for (uint r = 0; r < ratio; ++r) { out[slot * ratio + r] = b * ratio + r; }
        }
        const uint total = prefix[laneCount - 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) { written += total; chosen[1] = tiesLeft - tiesTaken; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // --- The query's own incomplete block ---
    const uint taken = written * ratio;
    const uint own = visible * ratio;
    for (uint p = own + lane; p <= position; p += laneCount) { out[taken + (p - own)] = p; }
    if (lane == 0) { counts[token] = taken + (position + 1u - own); }
}

/// Attention over an explicit list of key positions, a query at a time.
///
/// `attention_decode`'s online softmax with the position read from the list rather than
/// counted from a start. Grid (qHeads, tokens). No sink: Qwen has none.
kernel void qwen4_attention_indexed(
    device const float  *q         [[buffer(0)]],  // [tokens][qHeads * headDim]
    device const half   *kCache    [[buffer(1)]],  // [capacity][kvHeads][headDim]
    device const half   *vCache    [[buffer(2)]],
    device const uint   *positions [[buffer(3)]],  // [tokens][maxPositions]
    device const uint   *counts    [[buffer(4)]],  // [tokens]
    device float        *out       [[buffer(5)]],  // [tokens][qHeads * headDim]
    constant uint4      &dims      [[buffer(6)]],  // (qHeads, kvHeads, headDim, maxPositions)
    constant float      &smScale   [[buffer(7)]],
    uint2 group    [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simd      [[simdgroup_index_in_threadgroup]],
    uint simdCount [[simdgroups_per_threadgroup]])
{
    const uint qHeads = dims.x, kvHeads = dims.y, headDim = dims.z, maxPositions = dims.w;
    const uint head = group.x, token = group.y;
    const uint kvHead = head / (qHeads / kvHeads);
    const uint keyCount = counts[token];
    device const uint *list = positions + (ulong)token * maxPositions;
    device const float *qh = q + ((ulong)token * qHeads + head) * headDim;

    float runningMax = -INFINITY;
    float denominator = 0.0f;
    constexpr uint maxSlice = kMaxAttentionHeadDim / 32u;
    float accumulator[maxSlice];
    for (uint i = 0; i < maxSlice; ++i) { accumulator[i] = 0.0f; }
    const uint slice = (headDim + 31u) / 32u;

    for (uint k = simd; k < keyCount; k += simdCount) {
        const uint kBase = (list[k] * kvHeads + kvHead) * headDim;
        float partial = 0.0f;
        for (uint i = lane; i < headDim; i += 32u) { partial += qh[i] * float(kCache[kBase + i]); }
        const float logit = simd_sum(partial) * smScale;
        const float newMax = max(runningMax, logit);
        const float correction = exp(runningMax - newMax);
        const float weight = exp(logit - newMax);
        denominator = denominator * correction + weight;
        runningMax = newMax;
        for (uint s = 0; s < slice; ++s) {
            const uint i = lane + s * 32u;
            if (i < headDim) {
                accumulator[s] = accumulator[s] * correction + weight * float(vCache[kBase + i]);
            }
        }
    }

    threadgroup float sharedMax[32];
    threadgroup float sharedDen[32];
    threadgroup float sharedOut[kMaxAttentionHeadDim];
    if (lane == 0u) { sharedMax[simd] = runningMax; }
    for (uint i = simd * 32u + lane; i < headDim; i += simdCount * 32u) { sharedOut[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float globalMax = sharedMax[0];
    for (uint s = 1; s < simdCount; ++s) { globalMax = max(globalMax, sharedMax[s]); }
    // A simdgroup that saw no key holds -inf and contributes nothing.
    const float rescale = runningMax == -INFINITY ? 0.0f : exp(runningMax - globalMax);
    if (lane == 0u) { sharedDen[simd] = denominator * rescale; }
    for (uint s = 0; s < simdCount; ++s) {
        if (s == simd) {
            for (uint k = 0; k < slice; ++k) {
                const uint i = lane + k * 32u;
                if (i < headDim) { sharedOut[i] += accumulator[k] * rescale; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = 0.0f;
    for (uint s = 0; s < simdCount; ++s) { total += sharedDen[s]; }
    const float inverse = 1.0f / total;
    device float *o = out + ((ulong)token * qHeads + head) * headDim;
    for (uint i = simd * 32u + lane; i < headDim; i += simdCount * 32u) {
        o[i] = sharedOut[i] * inverse;
    }
}
