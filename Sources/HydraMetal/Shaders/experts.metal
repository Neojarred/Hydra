// Concatenated after qwen4.metal: uses `bf16_to_float` and `q5_at`.
//
// A decoding step's routed experts in two dispatches instead of twenty-seven (M-081).
//
// The per-expert form ran eight gate GEMVs, eight up GEMVs, a SiLU, eight down GEMVs, a scale
// and a sum, one after another in the serial encoder. Each GEMV is 512 or 2048 rows, 64 to 256
// threadgroups, too few to fill the GPU, and the encoder drains between them although the
// eight experts are independent. Here an expert is a grid dimension: the gate and up rows of
// all eight run as one launch, and the down rows of all eight as another, which also applies
// the routing weights, sums the ranks in order and adds the shared expert.
//
// Each row's arithmetic is the GEMV's, lane split and order included (`lane_dot` below is
// `mlx_affine_gemv_t` and `mlx_affine_gemv_5` with the reduction left to the caller), so the
// projections are unchanged; only the final sum may contract differently.
//
// The eight experts' blobs are bound at buffers 0 to 7, each at its gate's offset, with the
// other eight tensors at the offsets in `ExpertOffsets`, which the blob layout makes the same
// for every expert.

struct ExpertOffsets {
    uint gateWords, gateScales, gateBiases;
    uint upWords, upScales, upBiases;
    uint downWords, downScales, downBiases;
};

/// One lane's share of an MLX affine row's dot product with `x`, in the GEMV's order.
template <uint BITS>
struct LaneDot {
    static inline float run(
        device const uint *w, device const ushort *s, device const ushort *b,
        device const float *x, uint cols, uint groupSize, uint lane)
    {
        constexpr uint perWord = 32u / BITS;
        constexpr uint mask = (1u << BITS) - 1u;
        const uint wordsPerRow = cols / perWord;
        device const uint4 *wv = reinterpret_cast<device const uint4 *>(w);
        const uint chunks = wordsPerRow / 4u;
        const uint valuesPerChunk = 4u * perWord;
        const bool wideGroups = groupSize >= valuesPerChunk;
        const uint groupShift = 31u - clz(groupSize);

        float acc = 0.0f;
        for (uint c = lane; c < chunks; c += 32u) {
            const uint4 packed = wv[c];
            const uint base = c * valuesPerChunk;
            if (wideGroups) {
                const uint g = base >> groupShift;
                const float scale = bf16_to_float(s[g]);
                const float bias  = bf16_to_float(b[g]);
                float dotQX = 0.0f;
                float sumX  = 0.0f;
                for (uint j = 0; j < 4u; ++j) {
                    const uint word = packed[j];
                    const uint wbase = base + j * perWord;
                    for (uint slot = 0; slot < perWord; ++slot) {
                        const float q  = (float)((word >> (slot * BITS)) & mask);
                        const float xv = x[wbase + slot];
                        dotQX = fma(q, xv, dotQX);
                        sumX += xv;
                    }
                }
                acc = fma(scale, dotQX, fma(bias, sumX, acc));
            } else {
                for (uint j = 0; j < 4u; ++j) {
                    const uint word = packed[j];
                    const uint wbase = base + j * perWord;
                    const uint g = wbase >> groupShift;
                    float dotQX = 0.0f;
                    float sumX  = 0.0f;
                    for (uint slot = 0; slot < perWord; ++slot) {
                        const float q  = (float)((word >> (slot * BITS)) & mask);
                        const float xv = x[wbase + slot];
                        dotQX = fma(q, xv, dotQX);
                        sumX += xv;
                    }
                    acc = fma(bf16_to_float(s[g]), dotQX, fma(bf16_to_float(b[g]), sumX, acc));
                }
            }
        }
        for (uint i = chunks * 4u + lane; i < wordsPerRow; i += 32u) {
            const uint packed = w[i];
            const uint base = i * perWord;
            const uint g = base / groupSize;
            const float scale = bf16_to_float(s[g]);
            const float bias  = bf16_to_float(b[g]);
            float dotQX = 0.0f;
            float sumX  = 0.0f;
            for (uint slot = 0; slot < perWord; ++slot) {
                const float q  = (float)((packed >> (slot * BITS)) & mask);
                const float xv = x[base + slot];
                dotQX = fma(q, xv, dotQX);
                sumX += xv;
            }
            acc = fma(scale, dotQX, fma(bias, sumX, acc));
        }
        return acc;
    }
};

template <>
struct LaneDot<5> {
    static inline float run(
        device const uint *w, device const ushort *s, device const ushort *b,
        device const float *x, uint cols, uint groupSize, uint lane)
    {
        const uint units = cols / 32u;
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
        return acc;
    }
};

inline device const uchar *expert_blob(
    uint expert,
    device const uchar *e0, device const uchar *e1, device const uchar *e2,
    device const uchar *e3, device const uchar *e4, device const uchar *e5,
    device const uchar *e6, device const uchar *e7)
{
    switch (expert) {
    case 0: return e0;
    case 1: return e1;
    case 2: return e2;
    case 3: return e3;
    case 4: return e4;
    case 5: return e5;
    case 6: return e6;
    default: return e7;
    }
}

/// The words of row `row` of a `BITS`-wide matrix with `cols` columns.
template <uint BITS>
inline uint words_per_row(uint cols) { return cols * BITS / 32u; }

/// `activated[e][r] = silu(gate_e[r] · x) · (up_e[r] · x)` for every expert `e` and row `r`.
///
/// A simdgroup owns one row of one expert, gate and up together; threadgroups run over the
/// rows of expert 0, then expert 1, and so on.
template <uint BITS>
[[kernel]] void qwen_experts_gate_up_t(
    device const uchar *e0 [[buffer(0)]], device const uchar *e1 [[buffer(1)]],
    device const uchar *e2 [[buffer(2)]], device const uchar *e3 [[buffer(3)]],
    device const uchar *e4 [[buffer(4)]], device const uchar *e5 [[buffer(5)]],
    device const uchar *e6 [[buffer(6)]], device const uchar *e7 [[buffer(7)]],
    device const float *x         [[buffer(8)]],
    device float       *activated [[buffer(9)]],   // [experts][inner]
    constant uint4     &dims      [[buffer(10)]],  // (inner, cols, groupSize, experts)
    constant ExpertOffsets &o     [[buffer(11)]],
    uint  group     [[threadgroup_position_in_grid]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint inner = dims.x, cols = dims.y, groupSize = dims.z;
    const uint groupsPerExpert = (inner + simdCount - 1u) / simdCount;
    const uint expert = group / groupsPerExpert;
    const uint row = (group % groupsPerExpert) * simdCount + simd;
    if (expert >= dims.w || row >= inner) { return; }

    device const uchar *blob = expert_blob(expert, e0, e1, e2, e3, e4, e5, e6, e7);
    const uint wordsPerRow = words_per_row<BITS>(cols);
    const uint groupsPerRow = cols / groupSize;

    device const uint *gw = reinterpret_cast<device const uint *>(blob + o.gateWords)
        + (ulong)row * wordsPerRow;
    device const ushort *gs = reinterpret_cast<device const ushort *>(blob + o.gateScales)
        + (ulong)row * groupsPerRow;
    device const ushort *gb = reinterpret_cast<device const ushort *>(blob + o.gateBiases)
        + (ulong)row * groupsPerRow;
    device const uint *uw = reinterpret_cast<device const uint *>(blob + o.upWords)
        + (ulong)row * wordsPerRow;
    device const ushort *us = reinterpret_cast<device const ushort *>(blob + o.upScales)
        + (ulong)row * groupsPerRow;
    device const ushort *ub = reinterpret_cast<device const ushort *>(blob + o.upBiases)
        + (ulong)row * groupsPerRow;

    const float g = simd_sum(LaneDot<BITS>::run(gw, gs, gb, x, cols, groupSize, lane));
    const float u = simd_sum(LaneDot<BITS>::run(uw, us, ub, x, cols, groupSize, lane));
    if (lane == 0) {
        activated[expert * inner + row] = (g / (1.0f + exp(-g))) * u;
    }
}

/// `out[r] = Σ_e weight[e] · (down_e[r] · activated[e]) + shared[r]`, ranks summed in order.
///
/// A simdgroup owns one output row and walks the experts in rank order, so the sum is the one
/// `sum_expert_slices` made over the scaled slices.
template <uint BITS>
[[kernel]] void qwen_experts_down_t(
    device const uchar *e0 [[buffer(0)]], device const uchar *e1 [[buffer(1)]],
    device const uchar *e2 [[buffer(2)]], device const uchar *e3 [[buffer(3)]],
    device const uchar *e4 [[buffer(4)]], device const uchar *e5 [[buffer(5)]],
    device const uchar *e6 [[buffer(6)]], device const uchar *e7 [[buffer(7)]],
    device const float *activated [[buffer(8)]],   // [experts][inner]
    device const float *weights   [[buffer(9)]],   // [experts]
    device const float *shared    [[buffer(10)]],  // [hidden]
    device float       *out       [[buffer(11)]],  // [hidden]
    constant uint4     &dims      [[buffer(12)]],  // (hidden, inner, groupSize, experts)
    constant ExpertOffsets &o     [[buffer(13)]],
    uint  group     [[threadgroup_position_in_grid]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint hidden = dims.x, inner = dims.y, groupSize = dims.z, experts = dims.w;
    const uint row = group * simdCount + simd;
    if (row >= hidden) { return; }
    const uint wordsPerRow = words_per_row<BITS>(inner);
    const uint groupsPerRow = inner / groupSize;

    float total = 0.0f;
    for (uint e = 0; e < experts; ++e) {
        device const uchar *blob = expert_blob(e, e0, e1, e2, e3, e4, e5, e6, e7);
        device const uint *w = reinterpret_cast<device const uint *>(blob + o.downWords)
            + (ulong)row * wordsPerRow;
        device const ushort *s = reinterpret_cast<device const ushort *>(blob + o.downScales)
            + (ulong)row * groupsPerRow;
        device const ushort *b = reinterpret_cast<device const ushort *>(blob + o.downBiases)
            + (ulong)row * groupsPerRow;
        const float d = simd_sum(
            LaneDot<BITS>::run(w, s, b, activated + e * inner, inner, groupSize, lane));
        const float scaled = d * weights[e];
        total += scaled;
    }
    if (lane == 0) { out[row] = total + shared[row]; }
}

template [[host_name("qwen_experts_gate_up_4")]] kernel void
qwen_experts_gate_up_t<4>(
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const float *, device float *, constant uint4 &, constant ExpertOffsets &,
    uint, uint, uint, uint);
template [[host_name("qwen_experts_gate_up_8")]] kernel void
qwen_experts_gate_up_t<8>(
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const float *, device float *, constant uint4 &, constant ExpertOffsets &,
    uint, uint, uint, uint);

template [[host_name("qwen_experts_down_4")]] kernel void
qwen_experts_down_t<4>(
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const float *, device const float *, device const float *, device float *,
    constant uint4 &, constant ExpertOffsets &, uint, uint, uint, uint);
template [[host_name("qwen_experts_down_5")]] kernel void
qwen_experts_down_t<5>(
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const float *, device const float *, device const float *, device float *,
    constant uint4 &, constant ExpertOffsets &, uint, uint, uint, uint);
template [[host_name("qwen_experts_down_8")]] kernel void
qwen_experts_down_t<8>(
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const uchar *, device const uchar *, device const uchar *, device const uchar *,
    device const float *, device const float *, device const float *, device float *,
    constant uint4 &, constant ExpertOffsets &, uint, uint, uint, uint);

// MARK: - A few tokens: a verification, a drafter's batch

/// Where each (token, rank) pair's expert lives: GPU addresses, at most eight tokens of eight.
struct ExpertTable {
    device const uchar *blob[64];
};

/// `activated[p][r] = silu(gate_p[r] · x[token(p)]) · (up_p[r] · x[token(p)])` for every pair
/// `p = token · ranks + rank`. An expert two tokens chose is read by both, from cache.
template <uint BITS>
[[kernel]] void qwen_experts_gate_up_batch_t(
    constant ExpertTable &table   [[buffer(0)]],
    device const float *x         [[buffer(1)]],   // [tokens][cols]
    device float       *activated [[buffer(2)]],   // [pairs][inner]
    constant uint4     &dims      [[buffer(3)]],   // (inner, cols, groupSize, pairs)
    constant ExpertOffsets &o     [[buffer(4)]],
    constant uint      &ranks     [[buffer(5)]],
    uint  group     [[threadgroup_position_in_grid]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint inner = dims.x, cols = dims.y, groupSize = dims.z;
    const uint groupsPerPair = (inner + simdCount - 1u) / simdCount;
    const uint pair = group / groupsPerPair;
    const uint row = (group % groupsPerPair) * simdCount + simd;
    if (pair >= dims.w || row >= inner) { return; }

    device const uchar *blob = table.blob[pair];
    device const float *input = x + (ulong)(pair / ranks) * cols;
    const uint wordsPerRow = words_per_row<BITS>(cols);
    const uint groupsPerRow = cols / groupSize;

    device const uint *gw = reinterpret_cast<device const uint *>(blob + o.gateWords)
        + (ulong)row * wordsPerRow;
    device const ushort *gs = reinterpret_cast<device const ushort *>(blob + o.gateScales)
        + (ulong)row * groupsPerRow;
    device const ushort *gb = reinterpret_cast<device const ushort *>(blob + o.gateBiases)
        + (ulong)row * groupsPerRow;
    device const uint *uw = reinterpret_cast<device const uint *>(blob + o.upWords)
        + (ulong)row * wordsPerRow;
    device const ushort *us = reinterpret_cast<device const ushort *>(blob + o.upScales)
        + (ulong)row * groupsPerRow;
    device const ushort *ub = reinterpret_cast<device const ushort *>(blob + o.upBiases)
        + (ulong)row * groupsPerRow;

    const float g = simd_sum(LaneDot<BITS>::run(gw, gs, gb, input, cols, groupSize, lane));
    const float u = simd_sum(LaneDot<BITS>::run(uw, us, ub, input, cols, groupSize, lane));
    if (lane == 0) {
        activated[(ulong)pair * inner + row] = (g / (1.0f + exp(-g))) * u;
    }
}

/// `out[t][r] = Σ_rank weight[t][rank] · (down[r] · activated[t][rank]) + shared[t][r]`, the
/// ranks summed in order, as `sum_expert_slices_batched` sums the scaled slots.
template <uint BITS>
[[kernel]] void qwen_experts_down_batch_t(
    constant ExpertTable &table   [[buffer(0)]],
    device const float *activated [[buffer(1)]],   // [pairs][inner]
    device const float *weights   [[buffer(2)]],   // [tokens][ranks]
    device const float *shared    [[buffer(3)]],   // [tokens][hidden]
    device float       *out       [[buffer(4)]],   // [tokens][hidden]
    constant uint4     &dims      [[buffer(5)]],   // (hidden, inner, groupSize, tokens)
    constant ExpertOffsets &o     [[buffer(6)]],
    constant uint      &ranks     [[buffer(7)]],
    uint  group     [[threadgroup_position_in_grid]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint hidden = dims.x, inner = dims.y, groupSize = dims.z;
    const uint groupsPerToken = (hidden + simdCount - 1u) / simdCount;
    const uint token = group / groupsPerToken;
    const uint row = (group % groupsPerToken) * simdCount + simd;
    if (token >= dims.w || row >= hidden) { return; }
    const uint wordsPerRow = words_per_row<BITS>(inner);
    const uint groupsPerRow = inner / groupSize;

    float total = 0.0f;
    for (uint rank = 0; rank < ranks; ++rank) {
        const uint pair = token * ranks + rank;
        device const uchar *blob = table.blob[pair];
        device const uint *w = reinterpret_cast<device const uint *>(blob + o.downWords)
            + (ulong)row * wordsPerRow;
        device const ushort *s = reinterpret_cast<device const ushort *>(blob + o.downScales)
            + (ulong)row * groupsPerRow;
        device const ushort *b = reinterpret_cast<device const ushort *>(blob + o.downBiases)
            + (ulong)row * groupsPerRow;
        const float d = simd_sum(LaneDot<BITS>::run(
            w, s, b, activated + (ulong)pair * inner, inner, groupSize, lane));
        const float scaled = d * weights[pair];
        total += scaled;
    }
    if (lane == 0) {
        out[(ulong)token * hidden + row] = total + shared[(ulong)token * hidden + row];
    }
}

template [[host_name("qwen_experts_gate_up_batch_4")]] kernel void
qwen_experts_gate_up_batch_t<4>(
    constant ExpertTable &, device const float *, device float *, constant uint4 &,
    constant ExpertOffsets &, constant uint &, uint, uint, uint, uint);
template [[host_name("qwen_experts_gate_up_batch_8")]] kernel void
qwen_experts_gate_up_batch_t<8>(
    constant ExpertTable &, device const float *, device float *, constant uint4 &,
    constant ExpertOffsets &, constant uint &, uint, uint, uint, uint);

template [[host_name("qwen_experts_down_batch_4")]] kernel void
qwen_experts_down_batch_t<4>(
    constant ExpertTable &, device const float *, device const float *, device const float *,
    device float *, constant uint4 &, constant ExpertOffsets &, constant uint &,
    uint, uint, uint, uint);
template [[host_name("qwen_experts_down_batch_5")]] kernel void
qwen_experts_down_batch_t<5>(
    constant ExpertTable &, device const float *, device const float *, device const float *,
    device float *, constant uint4 &, constant ExpertOffsets &, constant uint &,
    uint, uint, uint, uint);
template [[host_name("qwen_experts_down_batch_8")]] kernel void
qwen_experts_down_batch_t<8>(
    constant ExpertTable &, device const float *, device const float *, device const float *,
    device float *, constant uint4 &, constant ExpertOffsets &, constant uint &,
    uint, uint, uint, uint);
