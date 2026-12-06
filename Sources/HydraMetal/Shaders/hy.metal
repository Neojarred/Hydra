// Concatenated after gemma.metal and qwen.metal: uses `bf16_to_float`, `kRowBlock` and
// `kBatchTile` from there.
//
// What Hy-MT3 needs that no earlier model did: 6-bit MLX affine weights, and a router that
// scores with a sigmoid and selects with a learned bias (D-028).

/// One 6-bit value from a unit of three words.
///
/// MLX writes a 6-bit row as one little-endian bit stream: value `v` occupies bits `6v` to
/// `6v + 5`, so sixteen values fill exactly three words and two of them straddle a word
/// boundary (values 5 and 10). Called with a constant `v` inside fully unrolled loops, so the
/// word choice and both shifts fold away and what remains is a shift, an or and a mask.
inline float q6_at(uint w0, uint w1, uint w2, uint v) {
    const uint bit = v * 6u;
    const uint index = bit >> 5;
    const uint shift = bit & 31u;
    const uint lo = index == 0u ? w0 : (index == 1u ? w1 : w2);
    uint value = lo >> shift;
    if (shift > 26u) {
        // Straddles: the high bits are the low bits of the next word. Never true for index 2.
        const uint hi = index == 0u ? w1 : w2;
        value |= hi << (32u - shift);
    }
    return (float)(value & 63u);
}

/// `y = W · x` for a 6-bit MLX affine matrix, one simdgroup to a row.
///
/// The 4- and 8-bit kernel's shape with a **unit** of three words and sixteen values where it
/// has a chunk of four words. A unit never straddles a group: groups are a multiple of sixteen
/// columns, which the Swift side requires, so the scale and bias are read once a unit and the
/// bias is hoisted as `scale·Σ(q·x) + bias·Σx`, as there.
///
/// The accumulation order, value by value within a unit and unit by unit across lanes, is the
/// one `mlx_affine_gemm_6` keeps per token, so prefill and decoding agree to the bit.
[[kernel]] void mlx_affine_gemv_6(
    device const uint   *words   [[buffer(0)]],
    device const ushort *scales  [[buffer(1)]],
    device const ushort *biases  [[buffer(2)]],
    device const float  *x       [[buffer(3)]],
    device float        *y       [[buffer(4)]],
    constant uint4      &dims    [[buffer(5)]],  // (rows, cols, 6, groupSize)
    uint  group     [[threadgroup_position_in_grid]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint rows = dims.x, cols = dims.y, groupSize = dims.w;
    const uint row = group * simdCount + simd;
    if (row >= rows) { return; }

    const uint wordsPerRow  = cols * 6u / 32u;
    const uint groupsPerRow = cols / groupSize;
    const uint units = cols / 16u;

    device const uint   *w = words  + (ulong)row * wordsPerRow;
    device const ushort *s = scales + (ulong)row * groupsPerRow;
    device const ushort *b = biases + (ulong)row * groupsPerRow;

    float acc = 0.0f;
    for (uint u = lane; u < units; u += 32u) {
        const uint w0 = w[3u * u], w1 = w[3u * u + 1u], w2 = w[3u * u + 2u];
        const uint base = u * 16u;
        const uint g = base / groupSize;
        float dotQX = 0.0f;
        float sumX  = 0.0f;
        for (uint v = 0; v < 16u; ++v) {
            const float xv = x[base + v];
            dotQX = fma(q6_at(w0, w1, w2, v), xv, dotQX);
            sumX += xv;
        }
        acc = fma(bf16_to_float(s[g]), dotQX, fma(bf16_to_float(b[g]), sumX, acc));
    }

    const float total = simd_sum(acc);
    if (lane == 0) { y[row] = total; }
}

/// `Y = W · X` for a 6-bit MLX affine matrix, blocked in rows and tokens.
///
/// `mlx_affine_gemm_t`'s wide-group path with the unit for the chunk: `kRowBlock` rows share
/// each tile of transposed activations, `Σx` comes from `chunk_sums` run at sixteen values a
/// chunk, and each token's arithmetic is exactly the GEMV's, so the result is bit-identical to
/// running `mlx_affine_gemv_6` once per token.
[[kernel]] void mlx_affine_gemm_6(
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

    constexpr uint TB = kBatchTile;
    constexpr uint RB = kRowBlock;
    constexpr uint VEC = TB / 4u;

    const uint row0 = (group * simdCount + simd) * RB;
    if (row0 >= rows) { return; }
    const uint rowSpan = min(RB, rows - row0);

    const uint wordsPerRow  = cols * 6u / 32u;
    const uint groupsPerRow = cols / groupSize;
    const uint units = cols / 16u;

    for (uint t0 = 0; t0 < tokens; t0 += TB) {
        const uint span = min(TB, tokens - t0);

        float acc[RB][TB];
        for (uint r = 0; r < RB; ++r) {
            for (uint i = 0; i < TB; ++i) { acc[r][i] = 0.0f; }
        }

        for (uint u = lane; u < units; u += 32u) {
            const uint base = u * 16u;
            const uint g = base / groupSize;

            uint w0[RB], w1[RB], w2[RB];
            for (uint r = 0; r < RB; ++r) {
                const ulong at = (ulong)(row0 + r) * wordsPerRow + 3u * u;
                const bool live = r < rowSpan;
                w0[r] = live ? words[at] : 0u;
                w1[r] = live ? words[at + 1u] : 0u;
                w2[r] = live ? words[at + 2u] : 0u;
            }

            float dotQX[RB][TB];
            for (uint r = 0; r < RB; ++r) {
                for (uint i = 0; i < TB; ++i) { dotQX[r][i] = 0.0f; }
            }

            for (uint v = 0; v < 16u; ++v) {
                device const float4 *xt = reinterpret_cast<device const float4 *>(
                    x + (ulong)(base + v) * padded + t0);
                float4 xv[VEC];
                for (uint k = 0; k < VEC; ++k) { xv[k] = xt[k]; }
                for (uint r = 0; r < RB; ++r) {
                    const float q = q6_at(w0[r], w1[r], w2[r], v);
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

/// Hy-MT3's router for one token: select on `sigmoid(logit) + bias`, weight by the sigmoid.
///
/// The reference is GLM4-MoE's `group_expert_select` at one group, run in float32:
///
/// ```
/// s = sigmoid(logits)
/// chosen = top_k(s + bias)
/// w = s[chosen] / (Σ s[chosen] + 1e-20) · scale
/// ```
///
/// The bias steers the choice and never reaches the weights; applying it to the weights too
/// gives a model that still routes to the right experts and mixes them in the wrong amounts.
/// Strictly greater wins, so a tie goes to the smaller index and greedy decoding reproduces.
inline void sigmoid_bias_select(
    device const float *logits, device const float *bias, uint expertCount, uint topK,
    float scale, device uint *indices, device float *weights)
{
    float chosenScore[8];
    uint  chosenIndex[8];
    for (uint k = 0; k < topK; ++k) {
        float best = -INFINITY;
        uint bestIndex = 0;
        for (uint e = 0; e < expertCount; ++e) {
            bool taken = false;
            for (uint j = 0; j < k; ++j) { taken = taken || (chosenIndex[j] == e); }
            if (taken) { continue; }
            const float s = 1.0f / (1.0f + exp(-logits[e]));
            const float biased = s + bias[e];
            if (biased > best) { best = biased; bestIndex = e; }
        }
        chosenIndex[k] = bestIndex;
        chosenScore[k] = 1.0f / (1.0f + exp(-logits[bestIndex]));
    }
    float total = 0.0f;
    for (uint k = 0; k < topK; ++k) { total += chosenScore[k]; }
    const float norm = scale / (total + 1e-20f);
    for (uint k = 0; k < topK; ++k) {
        indices[k] = chosenIndex[k];
        weights[k] = chosenScore[k] * norm;
    }
}

kernel void router_sigmoid_topk(
    device const float *logits  [[buffer(0)]],  // [expertCount]
    device const float *bias    [[buffer(1)]],  // [expertCount], F32 as the checkpoint stores it
    device uint        *indices [[buffer(2)]],  // [topK]
    device float       *weights [[buffer(3)]],  // [topK]
    constant uint2     &dims    [[buffer(4)]],  // (expertCount, topK)
    constant float     &scale   [[buffer(5)]],
    uint lane [[thread_position_in_threadgroup]])
{
    if (lane != 0) { return; }
    sigmoid_bias_select(logits, bias, dims.x, min(dims.y, 8u), scale, indices, weights);
}

/// The same for a prefill chunk, one threadgroup a token.
kernel void router_sigmoid_topk_batch(
    device const float *logits  [[buffer(0)]],  // [tokens][expertCount]
    device const float *bias    [[buffer(1)]],
    device uint        *indices [[buffer(2)]],  // [tokens][topK]
    device float       *weights [[buffer(3)]],  // [tokens][topK]
    constant uint4     &dims    [[buffer(4)]],  // (expertCount, topK, tokens, _)
    constant float     &scale   [[buffer(5)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane  [[thread_position_in_threadgroup]])
{
    if (lane != 0 || token >= dims.z) { return; }
    const uint topK = min(dims.y, 8u);
    sigmoid_bias_select(
        logits + (ulong)token * dims.x, bias, dims.x, topK, scale,
        indices + (ulong)token * topK, weights + (ulong)token * topK);
}
