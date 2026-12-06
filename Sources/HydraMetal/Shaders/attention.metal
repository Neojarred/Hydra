// Concatenated after common.metal, which provides bf16_to_float.
//
// GPT-OSS's non-MoE operators: normalization, RoPE, attention with sinks, SwiGLU, router.
// Each is validated against HydraReference's CPU implementation, itself validated against an
// independent transcription of gpt_oss/torch/model.py.

/// RMSNorm: x / sqrt(mean(x²) + eps) * scale.
/// One threadgroup per row, SIMD reduction.
kernel void rms_norm(
    device const float  *x       [[buffer(0)]],
    device const ushort *scale   [[buffer(1)]],  // BF16
    device float        *out     [[buffer(2)]],
    constant uint       &size    [[buffer(3)]],
    constant float      &eps     [[buffer(4)]],
    uint lane      [[thread_position_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]])
{
    float partial = 0.0f;
    for (uint i = lane; i < size; i += laneCount) {
        const float v = x[i];
        partial += v * v;
    }

    threadgroup float shared[32];
    partial = simd_sum(partial);
    if (lane % 32u == 0) { shared[lane / 32u] = partial; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inverse;
    if (lane == 0) {
        const uint simdCount = (laneCount + 31u) / 32u;
        float total = 0.0f;
        for (uint i = 0; i < simdCount; ++i) { total += shared[i]; }
        inverse = rsqrt(total / float(size) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < size; i += laneCount) {
        out[i] = x[i] * inverse * bf16_to_float(scale[i]);
    }
}

/// Applies RoPE to a vector of heads.
///
/// **Split into two halves**, not into interleaved pairs: component `i` pairs with component
/// `i + headDim/2`. This is the opposite of the SwiGLU in the same model. The cos/sin tables
/// already carry the YaRN concentration.
kernel void rope_apply(
    device float       *x        [[buffer(0)]],  // [heads * headDim], modified in place
    device const float *cosTable [[buffer(1)]],  // [headDim/2]
    device const float *sinTable [[buffer(2)]],
    constant uint4     &dims     [[buffer(3)]],  // (heads, headDim, rotaryDim, _)
    uint gid [[thread_position_in_grid]])
{
    const uint heads   = dims.x;
    const uint headDim = dims.y;
    // Only the first `rotaryDim` components of a head turn, paired `i` with `i + rotaryDim/2`,
    // and the rest pass through untouched: Qwen's partial rotary. Gemma's proportional rotary
    // turns the whole head with zero frequencies past its fraction, which is rotaryDim ==
    // headDim (D-030).
    // `half` is a reserved type in Metal: this variable cannot carry that name.
    const uint halfDim = dims.z / 2u;
    if (gid >= heads * halfDim) { return; }

    const uint head  = gid / halfDim;
    const uint index = gid % halfDim;
    const uint base  = head * headDim;

    const float c = cosTable[index];
    const float s = sinTable[index];
    const float x1 = x[base + index];
    const float x2 = x[base + halfDim + index];

    x[base + index]           = x1 * c - x2 * s;
    x[base + halfDim + index] = x2 * c + x1 * s;
}

/// GPT-OSS's SwiGLU.
///
/// Three departures from the usual formulation, all verified against the reference
/// implementation:
///   1. split on **even and odd indices**, so `gate_up` is interleaved;
///   2. **asymmetric** clamping, the gate from above only, the linear branch on both sides;
///   3. the linear branch gets **+1**, and the swish uses `sigmoid(1.702·x)`.
kernel void swiglu(
    device const float *x     [[buffer(0)]],  // [2 * size] interleaved
    device float       *out   [[buffer(1)]],  // [size]
    constant uint      &size  [[buffer(2)]],
    constant float2    &params [[buffer(3)]], // (alpha, limit)
    uint gid [[thread_position_in_grid]])
{
    if (gid >= size) { return; }
    const float alpha = params.x;
    const float limit = params.y;

    const float gate   = min(x[2u * gid], limit);
    const float linear = clamp(x[2u * gid + 1u], -limit, limit);
    const float activated = gate * (1.0f / (1.0f + exp(-alpha * gate)));
    out[gid] = activated * (linear + 1.0f);
}

/// Decoding attention: one query against the KV cache, with sinks.
///
/// The **sink** is a learned per-head logit, present in the softmax but absent from the
/// numerator: it enlarges the denominator, which lets a head look at nothing. We exploit it
/// here to initialize the online softmax cleanly, the running maximum starts at the sink,
/// and the denominator at 1.
///
/// The KV cache is indexed circularly when `ringSize > 0`, which covers the sliding-window
/// layers without copying anything: GPT-OSS's 128-token window fits in a bounded ring
/// whatever the context length.
///
/// One threadgroup per query head, SIMD reduction over the key dimension.
/// The widest attention head in any model this kernel serves.
///
/// Gemma 4's full-attention layers are 512 wide; its sliding layers and GPT-OSS are narrower.
/// Both the per-lane accumulator and the threadgroup merge buffer are sized on this, and a
/// model exceeding it would overflow both, silently, since neither is bounds-checked.
constant constexpr uint kMaxAttentionHeadDim = 512u;

/// Decode-step attention, with the key range split across the threadgroup's simdgroups.
///
/// One simdgroup a head used to walk the whole window alone: 16 threadgroups of 32 threads, so
/// 512 lanes on a machine with about 1280, and a loop-carried chain as long as the context,
/// every key's `simd_sum`, running maximum and denominator feeding the next. Benched at a full
/// window it was 4030 µs a layer against 1-4 µs for every other kernel in the layer (M-044),
/// and it is linear in context, so it decides what long conversations cost.
///
/// The keys are independent given an online softmax, which is what makes them splittable: each
/// simdgroup runs the same recurrence over its own stride of the window, and the partials are
/// merged at the end by rescaling each to the common maximum. Standard flash-decoding, and
/// exact, an associativity argument about the sequential form, not an approximation of it.
/// Being a reassociation, it is not bit-identical: greedy decoding can take a different branch
/// at a near-tie, which it does. Agreement with the double-precision reference is the check
/// that applies, and holds to 1e-4 at Gemma's shape over a 600-key window.
kernel void attention_decode(
    device const float  *q         [[buffer(0)]],  // [qHeads * headDim]
    device const half   *kCache    [[buffer(1)]],  // [capacity][kvHeads][headDim]
    device const half   *vCache    [[buffer(2)]],
    device const ushort *sinks     [[buffer(3)]],  // BF16, [qHeads]
    device float        *out       [[buffer(4)]],  // [qHeads * headDim]
    constant uint4      &dims      [[buffer(5)]],  // (qHeads, kvHeads, headDim, keyCount)
    constant uint2      &ring      [[buffer(6)]],  // (ringSize, startPosition)
    constant float      &smScale   [[buffer(7)]],
    uint head      [[threadgroup_position_in_grid]],
    uint lane      [[thread_index_in_simdgroup]],
    uint simd      [[simdgroup_index_in_threadgroup]],
    uint simdCount [[simdgroups_per_threadgroup]])
{
    const uint qHeads   = dims.x;
    const uint kvHeads  = dims.y;
    const uint headDim  = dims.z;
    const uint keyCount = dims.w;

    const uint qMult  = qHeads / kvHeads;
    const uint kvHead = head / qMult;
    const uint ringSize = ring.x;
    const uint startPosition = ring.y;

    // Online softmax over this simdgroup's share.
    //
    // Every simdgroup seeds its running maximum with the sink, but only simdgroup zero gives it
    // weight: the sink is one term in the denominator and must be counted once, not once a
    // simdgroup. Seeding the others with -INFINITY to mean "empty" is the obvious alternative
    // and it is wrong, when `keyCount < simdCount` those simdgroups keep it, and the merge
    // computes `exp(-inf - max)`, which puts NaN into every logit in the model. It survives
    // every fixed-shape kernel test, all of which run more keys than simdgroups.
    float runningMax = bf16_to_float(sinks[head]);
    float denominator = (simd == 0u) ? 1.0f : 0.0f;

    // Sized on the widest head this model family has, not on the common one.
    //
    // Gemma's full-attention layers are 512 wide against the sliding layers' 256, one layer
    // in six, so a lane covers up to 16 components. This array held 8, which is right for
    // every 256-wide head and indexes out of bounds on every 512-wide one. It predates the
    // split, and the kernel tests never reached it: they run 64- and 256-wide heads.
    constexpr uint maxSlice = kMaxAttentionHeadDim / 32u;
    float accumulator[maxSlice];
    for (uint i = 0; i < maxSlice; ++i) { accumulator[i] = 0.0f; }
    const uint slice = (headDim + 31u) / 32u;  // components per lane

    for (uint key = simd; key < keyCount; key += simdCount) {
        const uint position = startPosition + key;
        const uint physical = ringSize > 0u ? (position % ringSize) : position;
        const uint kBase = (physical * kvHeads + kvHead) * headDim;

        // Dot product spread across the lanes of the SIMD group.
        float partial = 0.0f;
        for (uint i = lane; i < headDim; i += 32u) {
            partial += q[head * headDim + i] * float(kCache[kBase + i]);
        }
        const float logit = simd_sum(partial) * smScale;

        const float newMax = max(runningMax, logit);
        const float correction = exp(runningMax - newMax);
        const float weight = exp(logit - newMax);
        denominator = denominator * correction + weight;
        runningMax = newMax;

        for (uint s = 0; s < slice; ++s) {
            const uint i = lane + s * 32u;
            if (i < headDim) {
                accumulator[s] = accumulator[s] * correction
                    + weight * float(vCache[kBase + i]);
            }
        }
    }

    // --- Merge the simdgroups' partial softmaxes ---
    threadgroup float sharedMax[32];
    threadgroup float sharedDen[32];
    threadgroup float sharedOut[kMaxAttentionHeadDim];

    if (lane == 0u) { sharedMax[simd] = runningMax; }
    for (uint i = simd * 32u + lane; i < headDim; i += simdCount * 32u) {
        sharedOut[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float globalMax = sharedMax[0];
    for (uint s = 1; s < simdCount; ++s) { globalMax = max(globalMax, sharedMax[s]); }

    // Finite everywhere: every simdgroup's maximum is at least the sink. A simdgroup that saw
    // no keys contributes a zero denominator and a zero accumulator, not a zero rescale.
    const float rescale = exp(runningMax - globalMax);
    if (lane == 0u) { sharedDen[simd] = denominator * rescale; }

    // One simdgroup at a time into the shared accumulator: eight barriers, against a loop that
    // ran once per key.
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
    for (uint i = simd * 32u + lane; i < headDim; i += simdCount * 32u) {
        out[head * headDim + i] = sharedOut[i] * inverse;
    }
}

/// Selects the `topK` best experts, then softmax **over those logits alone**.
///
/// The selection is `simd_select_topk`'s, whose tie rule keeps greedy decoding reproducible,
/// and the softmax is the single-lane version's exactly, so the output is too.
///
/// That version ran on one thread, eight passes over the logits in device memory with a scan
/// of the chosen list for every expert. Written for 32 and 128 experts, it took 296 µs at
/// Qwen's 256, eighty times a token: a third of a decoding step's GPU time (M-081).
/// The `topK` largest of `count` logits in `row`, best first, every lane receiving them.
///
/// One simdgroup, the logits in registers, up to sixteen a lane. Each round every lane offers
/// its best untaken logit, `simd_max` finds the value and `simd_min` over the lanes holding it
/// the smallest index, so a tie goes to the smallest index, the order a single lane scanning
/// upwards with a strict comparison produces. Shared by every router kernel (M-081).
inline void simd_select_topk(
    device const float *row, uint count, uint topK, uint lane,
    thread float *chosenValues, thread uint *chosenIndices)
{
    constexpr uint kPerLane = 16u;
    count = min(count, 32u * kPerLane);
    float values[kPerLane];
    for (uint j = 0; j < kPerLane; ++j) {
        const uint e = lane + j * 32u;
        values[j] = e < count ? row[e] : -INFINITY;
    }
    for (uint k = 0; k < topK; ++k) {
        float best = -INFINITY;
        uint bestIndex = 0xFFFFFFFFu;
        for (uint j = 0; j < kPerLane; ++j) {
            const uint e = lane + j * 32u;
            if (e < count && values[j] > best) { best = values[j]; bestIndex = e; }
        }
        const float top = simd_max(best);
        const uint winner = simd_min(best == top ? bestIndex : 0xFFFFFFFFu);
        chosenValues[k] = top;
        chosenIndices[k] = winner == 0xFFFFFFFFu ? 0u : winner;
        for (uint j = 0; j < kPerLane; ++j) {
            if (lane + j * 32u == winner) { values[j] = -INFINITY; }
        }
    }
}

kernel void router_topk(
    device const float *logits  [[buffer(0)]],  // [expertCount]
    device uint        *indices [[buffer(1)]],  // [topK]
    device float       *weights [[buffer(2)]],  // [topK]
    constant uint2     &dims    [[buffer(3)]],  // (expertCount, topK)
    uint lane [[thread_position_in_threadgroup]])
{
    if (lane >= 32u) { return; }
    const uint topK = min(dims.y, 8u);
    float chosenValues[8];
    uint  chosenIndices[8];
    simd_select_topk(logits, dims.x, topK, lane, chosenValues, chosenIndices);
    if (lane != 0u) { return; }

    float peak = chosenValues[0];
    for (uint k = 1; k < topK; ++k) { peak = max(peak, chosenValues[k]); }
    float total = 0.0f;
    for (uint k = 0; k < topK; ++k) {
        chosenValues[k] = exp(chosenValues[k] - peak);
        total += chosenValues[k];
    }
    for (uint k = 0; k < topK; ++k) {
        indices[k] = chosenIndices[k];
        weights[k] = chosenValues[k] / total;
    }
}

/// Decode attention with the **keys** split across threadgroups as well as simdgroups.
///
/// `attention_decode` dispatches one threadgroup a query head: sixteen of them for Qwen, on a
/// ten-core GPU, however long the conversation is. At 21k tokens that kernel reads 430 MB of
/// key/value a token and takes 128 ms to do it, about twelve times off the rate the weight
/// projections achieve, and the reason is the same one M-061 found in the router: a launch too
/// narrow to fill the machine (M-067).
///
/// Here the grid is `(head, chunk)`. Each threadgroup runs the same online softmax over its own
/// slice of the keys and writes a partial result; `attention_decode_merge` combines them. At 32
/// chunks that is 512 threadgroups instead of 16.
///
/// **The sink is counted once**, by chunk zero's simdgroup zero, exactly as the single
/// threadgroup version has simdgroup zero count it. Every other partial seeds its running
/// maximum with the sink and gives it no weight, which keeps an empty chunk's maximum finite
/// rather than `-inf`: the merge computes `exp(partialMax - globalMax)`, and an infinity there
/// puts NaN into every logit in the model.
kernel void attention_decode_split(
    device const float  *q          [[buffer(0)]],
    device const half   *kCache     [[buffer(1)]],
    device const half   *vCache     [[buffer(2)]],
    device const ushort *sinks      [[buffer(3)]],
    device float        *partialMax [[buffer(4)]],  // [qHeads][chunks]
    device float        *partialDen [[buffer(5)]],  // [qHeads][chunks]
    device float        *partialOut [[buffer(6)]],  // [qHeads][chunks][headDim]
    constant uint4      &dims       [[buffer(7)]],  // (qHeads, kvHeads, headDim, keyCount)
    constant uint4      &span       [[buffer(8)]],  // (ringSize, startPosition, chunks, _)
    constant float      &smScale    [[buffer(9)]],
    uint2 grid      [[threadgroup_position_in_grid]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint qHeads   = dims.x;
    const uint kvHeads  = dims.y;
    const uint headDim  = dims.z;
    const uint keyCount = dims.w;
    const uint ringSize = span.x;
    const uint startPosition = span.y;
    const uint chunks = span.z;

    const uint head  = grid.x;
    const uint chunk = grid.y;
    if (head >= qHeads || chunk >= chunks) { return; }

    const uint qMult  = qHeads / kvHeads;
    const uint kvHead = head / qMult;

    // A contiguous slice a chunk, so the keys one threadgroup touches stay near each other.
    const uint perChunk = (keyCount + chunks - 1u) / chunks;
    const uint first = chunk * perChunk;
    const uint last  = min(first + perChunk, keyCount);

    float runningMax = bf16_to_float(sinks[head]);
    float denominator = (chunk == 0u && simd == 0u) ? 1.0f : 0.0f;

    constexpr uint maxSlice = kMaxAttentionHeadDim / 32u;
    float accumulator[maxSlice];
    for (uint i = 0; i < maxSlice; ++i) { accumulator[i] = 0.0f; }
    const uint slice = (headDim + 31u) / 32u;

    for (uint key = first + simd; key < last; key += simdCount) {
        const uint position = startPosition + key;
        const uint physical = ringSize > 0u ? (position % ringSize) : position;
        const uint kBase = (physical * kvHeads + kvHead) * headDim;

        float partial = 0.0f;
        for (uint i = lane; i < headDim; i += 32u) {
            partial += q[head * headDim + i] * float(kCache[kBase + i]);
        }
        const float logit = simd_sum(partial) * smScale;

        const float newMax = max(runningMax, logit);
        const float correction = exp(runningMax - newMax);
        const float weight = exp(logit - newMax);
        denominator = denominator * correction + weight;
        runningMax = newMax;

        for (uint s = 0; s < slice; ++s) {
            const uint i = lane + s * 32u;
            if (i < headDim) {
                accumulator[s] = accumulator[s] * correction
                    + weight * float(vCache[kBase + i]);
            }
        }
    }

    // Merge this threadgroup's simdgroups, exactly as the single-threadgroup kernel does, then
    // write the result as a partial rather than as the answer.
    threadgroup float sharedMax[32];
    threadgroup float sharedDen[32];
    threadgroup float sharedOut[kMaxAttentionHeadDim];

    if (lane == 0u) { sharedMax[simd] = runningMax; }
    for (uint i = simd * 32u + lane; i < headDim; i += simdCount * 32u) { sharedOut[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float groupMax = sharedMax[0];
    for (uint s = 1; s < simdCount; ++s) { groupMax = max(groupMax, sharedMax[s]); }

    const float rescale = exp(runningMax - groupMax);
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

    const uint slot = head * chunks + chunk;
    if (simd == 0u && lane == 0u) {
        partialMax[slot] = groupMax;
        partialDen[slot] = total;
    }
    // **Unnormalized.** The merge divides once, at the end, by the total across every chunk.
    for (uint i = simd * 32u + lane; i < headDim; i += simdCount * 32u) {
        partialOut[(ulong)slot * headDim + i] = sharedOut[i];
    }
}

/// Combines the per-chunk partial softmaxes into one answer a head.
kernel void attention_decode_merge(
    device const float *partialMax [[buffer(0)]],
    device const float *partialDen [[buffer(1)]],
    device const float *partialOut [[buffer(2)]],
    device float       *out        [[buffer(3)]],
    constant uint3     &dims       [[buffer(4)]],  // (qHeads, headDim, chunks)
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint width [[threads_per_threadgroup]])
{
    const uint qHeads  = dims.x;
    const uint headDim = dims.y;
    const uint chunks  = dims.z;
    if (head >= qHeads) { return; }

    float globalMax = -INFINITY;
    for (uint c = 0; c < chunks; ++c) {
        globalMax = max(globalMax, partialMax[head * chunks + c]);
    }
    float total = 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        total += partialDen[head * chunks + c] * exp(partialMax[head * chunks + c] - globalMax);
    }
    const float inverse = 1.0f / total;

    for (uint i = lane; i < headDim; i += width) {
        float sum = 0.0f;
        for (uint c = 0; c < chunks; ++c) {
            const uint slot = head * chunks + c;
            sum += partialOut[(ulong)slot * headDim + i]
                * exp(partialMax[slot] - globalMax);
        }
        out[head * headDim + i] = sum * inverse;
    }
}

/// How many query heads one threadgroup serves at once.
///
/// Four, and the number is a register budget rather than a preference. A lane already carries
/// `headDim / 32` accumulator floats for one head, which is 8 at Qwen's 256-wide heads, so four
/// heads cost 32. Eight would cost 64 and Gemma's 512-wide global heads would cost 128, which
/// is why this kernel is used only where it fits and the ungrouped one still exists.
constant constexpr uint kAttentionGroup = 4u;
/// Grouping is offered only up to this width, so the threadgroup arrays below stay small.
constant constexpr uint kGroupedHeadDim = 256u;

/// Decode attention with the key/value row read **once** for several query heads.
///
/// The kernel this replaces reads the same bytes once a query head. Qwen puts sixteen query
/// heads over two key/value heads, so seven eighths of everything it moved was a re-read of a
/// row another threadgroup had already fetched. Measured at 21,504 keys it delivered 8.4 GB/s
/// of useful bytes while moving about 67 on a machine that reads 100, which is not a kernel
/// that needs to be cleverer, it is a kernel reading the same thing eight times.
///
/// So the grid is over **groups of query heads that share a row** rather than over query heads.
/// One threadgroup loads a key, uses it for four dot products, loads the matching value, and
/// accumulates it into four running sums. The arithmetic per head is unchanged, including the
/// online softmax and its correction, and the partials are written into the same slots the
/// merge already reads, so nothing downstream knows the difference.
///
/// Fewer threadgroups is not the loss it looks like. The chunk sweep in `bench-attention` shows
/// long context preferring two chunks to thirty-two, so past a few thousand keys the machine is
/// bandwidth-bound rather than short of work, and trading threadgroups for traffic is the right
/// direction.
kernel void attention_decode_grouped(
    device const float  *q          [[buffer(0)]],
    device const half   *kCache     [[buffer(1)]],
    device const half   *vCache     [[buffer(2)]],
    device const ushort *sinks      [[buffer(3)]],
    device float        *partialMax [[buffer(4)]],  // [qHeads][chunks]
    device float        *partialDen [[buffer(5)]],
    device float        *partialOut [[buffer(6)]],  // [qHeads][chunks][headDim]
    constant uint4      &dims       [[buffer(7)]],  // (qHeads, kvHeads, headDim, keyCount)
    constant uint4      &span       [[buffer(8)]],  // (ringSize, startPosition, chunks, _)
    constant float      &smScale    [[buffer(9)]],
    uint2 grid      [[threadgroup_position_in_grid]],
    uint  lane      [[thread_index_in_simdgroup]],
    uint  simd      [[simdgroup_index_in_threadgroup]],
    uint  simdCount [[simdgroups_per_threadgroup]])
{
    const uint qHeads   = dims.x;
    const uint kvHeads  = dims.y;
    const uint headDim  = dims.z;
    const uint keyCount = dims.w;
    const uint ringSize = span.x;
    const uint startPosition = span.y;
    const uint chunks = span.z;

    const uint group = grid.x;
    const uint chunk = grid.y;
    const uint headBase = group * kAttentionGroup;
    if (headBase >= qHeads || chunk >= chunks) { return; }

    // Every head in the group shares one key/value head. The caller guarantees it by dispatching
    // this kernel only when the group divides the grouped-query ratio.
    const uint qMult  = qHeads / kvHeads;
    const uint kvHead = headBase / qMult;

    const uint perChunk = (keyCount + chunks - 1u) / chunks;
    const uint first = chunk * perChunk;
    const uint last  = min(first + perChunk, keyCount);

    // The queries live in threadgroup memory rather than registers: each lane reads four of them
    // for every component of every key, and four full query vectors would not fit alongside the
    // accumulators.
    threadgroup float qShared[kAttentionGroup * kGroupedHeadDim];
    for (uint i = simd * 32u + lane; i < kAttentionGroup * headDim; i += simdCount * 32u) {
        const uint h = i / headDim;
        const uint c = i % headDim;
        qShared[h * headDim + c] = q[(headBase + h) * headDim + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint maxSlice = kGroupedHeadDim / 32u;
    float accumulator[kAttentionGroup][maxSlice];
    float runningMax[kAttentionGroup];
    float denominator[kAttentionGroup];
    for (uint h = 0; h < kAttentionGroup; ++h) {
        runningMax[h] = bf16_to_float(sinks[headBase + h]);
        // The sink counts once, not once a simdgroup, and only the first chunk owns it.
        denominator[h] = (chunk == 0u && simd == 0u) ? 1.0f : 0.0f;
        for (uint s = 0; s < maxSlice; ++s) { accumulator[h][s] = 0.0f; }
    }
    const uint slice = (headDim + 31u) / 32u;

    for (uint key = first + simd; key < last; key += simdCount) {
        const uint position = startPosition + key;
        const uint physical = ringSize > 0u ? (position % ringSize) : position;
        const uint kBase = (physical * kvHeads + kvHead) * headDim;

        // One pass over the key row, four dot products from it.
        float partial[kAttentionGroup];
        for (uint h = 0; h < kAttentionGroup; ++h) { partial[h] = 0.0f; }
        for (uint i = lane; i < headDim; i += 32u) {
            const float k = float(kCache[kBase + i]);
            for (uint h = 0; h < kAttentionGroup; ++h) {
                partial[h] += qShared[h * headDim + i] * k;
            }
        }

        float weight[kAttentionGroup];
        for (uint h = 0; h < kAttentionGroup; ++h) {
            const float logit = simd_sum(partial[h]) * smScale;
            const float newMax = max(runningMax[h], logit);
            const float correction = exp(runningMax[h] - newMax);
            weight[h] = exp(logit - newMax);
            denominator[h] = denominator[h] * correction + weight[h];
            runningMax[h] = newMax;
            for (uint s = 0; s < slice; ++s) { accumulator[h][s] *= correction; }
        }

        // One pass over the value row, four accumulations from it.
        for (uint s = 0; s < slice; ++s) {
            const uint i = lane + s * 32u;
            if (i < headDim) {
                const float v = float(vCache[kBase + i]);
                for (uint h = 0; h < kAttentionGroup; ++h) {
                    accumulator[h][s] += weight[h] * v;
                }
            }
        }
    }

    // The merge across this threadgroup's simdgroups, once a head, exactly as the ungrouped
    // kernel does it.
    threadgroup float sharedMax[kAttentionGroup][32];
    threadgroup float sharedDen[kAttentionGroup][32];
    threadgroup float sharedOut[kAttentionGroup * kGroupedHeadDim];

    for (uint i = simd * 32u + lane; i < kAttentionGroup * headDim; i += simdCount * 32u) {
        sharedOut[i] = 0.0f;
    }
    for (uint h = 0; h < kAttentionGroup; ++h) {
        if (lane == 0u) { sharedMax[h][simd] = runningMax[h]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float groupMax[kAttentionGroup];
    for (uint h = 0; h < kAttentionGroup; ++h) {
        groupMax[h] = sharedMax[h][0];
        for (uint s = 1; s < simdCount; ++s) { groupMax[h] = max(groupMax[h], sharedMax[h][s]); }
        const float rescale = exp(runningMax[h] - groupMax[h]);
        if (lane == 0u) { sharedDen[h][simd] = denominator[h] * rescale; }
        for (uint s = 0; s < slice; ++s) { accumulator[h][s] *= rescale; }
    }

    for (uint s = 0; s < simdCount; ++s) {
        if (s == simd) {
            for (uint h = 0; h < kAttentionGroup; ++h) {
                for (uint k = 0; k < slice; ++k) {
                    const uint i = lane + k * 32u;
                    if (i < headDim) { sharedOut[h * headDim + i] += accumulator[h][k]; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint h = 0; h < kAttentionGroup; ++h) {
        const uint slot = (headBase + h) * chunks + chunk;
        if (simd == 0u && lane == 0u) {
            float total = 0.0f;
            for (uint s = 0; s < simdCount; ++s) { total += sharedDen[h][s]; }
            partialMax[slot] = groupMax[h];
            partialDen[slot] = total;
        }
        // Unnormalized, as the merge expects.
        for (uint i = simd * 32u + lane; i < headDim; i += simdCount * 32u) {
            partialOut[(ulong)slot * headDim + i] = sharedOut[h * headDim + i];
        }
    }
}
