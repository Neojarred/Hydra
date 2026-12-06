# Hydra, Measurement log

One entry per experiment: what was measured, how, and what we take from it. Negative results
appear on the same footing as positive ones, they are the expensive ones to rediscover, and so
do the times a conclusion was drawn from a benchmark that turned out to be measuring something
else.

Newest first. An entry is never edited to agree with a later one; when a result is overturned
the later entry says which one it retires, so the reasoning that led somewhere wrong stays
readable.

Machine: MacBook Apple M4, 10 GPU cores, 24 GiB, macOS 26.5.2, GPU family **apple9**.
Models installed: GPT-OSS 20B (12.8 GiB), Gemma 4 26B-A4B in BF16 (48.1 GiB) and in the 4-bit
MLX quantization (14.6 GiB), all in `.hydra` format.
Reproduce with: `hydra bench 20b`, `hydra probe 20b`, `hydra bench-gemv`.

## How to read the numbers here

Three things make a figure in this file mean less than it looks like, and all three have
produced a wrong conclusion at least once:

**Thermal drift.** Throughput on this machine moves 20 % between a cold run and a hot one, and
it drifts *within* a run: GPU-busy time was watched wandering from 87 to 109 ms mid-measurement
(M-039). Every comparison here is run against a control built and timed beside it, alternating,
because an A-then-B sweep measures the thermals.

**Warm caches.** A benchmark that reads one matrix repeatedly measures the cache, not the
workload: 6 MiB stays resident and the re-read the change exists to remove never happens
(M-045). A kernel bench has to move the working set production moves.

**Aggregates.** `cb1` at 20 GB/s against a 95 GB/s ceiling looked like a factor of four of
headroom and cost two failed changes, one of them 40 % worse. It is not a kernel: it is the
projections plus the norms, the rotary, the attention and the router, and the last four move
almost no bytes while being averaged in (M-040).

## Index

- [M-078](#m-078-the-key-row-was-read-eight-times-and-the-chunk-count-that-was-right-stopped-being-right) The key row was read eight times
- [M-077](#m-077-the-loop-was-in-the-deliberation-not-the-sampler) The loop was in the deliberation, not the sampler
- [M-076](#m-076-after-the-matrix-kernel-the-tower-is-not-the-cost-any-more) After the matrix kernel the tower is not the cost any more
- [M-075](#m-075-matrix-instructions-halve-the-vision-towers-and-gemma-outgrows-qwen) Matrix instructions halve the vision towers, and Gemma outgrows Qwen
- [M-074](#m-074-gemma-reads-images-and-the-bug-was-in-the-one-stage-nothing-tested) Gemma reads images, and the bug was in the one stage nothing tested
- [M-073](#m-073-the-vision-attention-was-slow-because-its-loops-could-not-unroll) The vision attention was slow because its loops could not unroll
- [M-072](#m-072-the-loop-and-the-duplicate-are-two-ends-of-one-axis-and-no-setting-wins-both) The loop and the duplicate are two ends of one axis, and no setting wins both
- [M-071](#m-071-three-bugs-a-user-found-in-an-hour-and-what-they-have-in-common) Three bugs a user found in an hour, and what they have in common
- [M-070](#m-070-the-vision-tower-is-entirely-attention-and-the-naive-kernel-makes-it-unusable) The vision tower is entirely attention, and the naive kernel makes it unusable
- [M-069](#m-069-the-model-was-not-broken-the-sampler-was-missing-the-parameter-that-stops-loops) The model was not broken, the sampler was missing the parameter that stops loops
- [M-068](#m-068-decode-attention-was-12x-off-because-it-launched-16-threadgroups-and-8x-off-again-for-a-different-reason) Decode attention was 12x off because it launched 16 threadgroups, and 8x off again for a different reason
- [M-067](#m-067-long-context-qwen-is-the-fastest-model-short-and-the-slowest-long) Long context: Qwen is the fastest model short and the slowest long
- [M-066](#m-066-decodes-expert-reads-are-real-io-and-two-attempts-to-remove-them-failed) Decode's expert reads are real I/O, and two attempts to remove them failed
- [M-065](#m-065-decodes-dispatches-are-not-the-cost-and-the-gemv-is-already-at-bandwidth) Decode's dispatches are not the cost, and the GEMV is already at bandwidth
- [M-064](#m-064-prefill-is-at-a-plateau-and-the-two-remaining-costs-trade-against-each-other) Prefill is at a plateau, and the two remaining costs trade against each other
- [M-063](#m-063-the-gemm-tile-does-not-matter-and-three-measurements-said-it-did) The GEMM tile does not matter, and three measurements said it did
- [M-062](#m-062-reading-the-next-batch-while-the-gpu-runs-this-one-another-18-) Reading the next batch while the GPU runs this one: another 18 %
- [M-061](#m-061-one-dispatch-a-token-for-the-router-cost-30--of-qwens-time-to-first-token) One dispatch a token for the router cost 30 % of Qwen's time to first token
- [M-060](#m-060-prefill-issued-118-million-dispatches-removing-950000-of-them-changed-nothing) Prefill issued 1.18 million dispatches; removing 950,000 of them changed nothing
- [M-059](#m-059-2491-dispatches-a-token-and-two-thirds-of-them-are-the-routed-experts) 2491 dispatches a token, and two thirds of them are the routed experts
- [M-058](#m-058-cold-mapping-is-17x-slower-and-the-prefetch-does-not-rescue-it) Cold, mapping is 17x slower, and the prefetch does not rescue it
- [M-057](#m-057-qwens-prefill-chunk-was-gemmas-and-it-cost-41--of-the-bytes) Qwen's prefill chunk was Gemma's, and it cost 41 % of the bytes
- [M-056](#m-056-mapping-the-experts-beats-copying-them-warm-by-31--and-all-the-memory) Mapping the experts beats copying them, warm, by 31 % and all the memory
- [M-055](#m-055-the-expert-cache-is-a-cache-on-top-of-a-cache-and-that-is-why-slots-do-nothing) The expert cache is a cache on top of a cache, and that is why slots do nothing
- [M-054](#m-054-retracted-the-expert-slot-effect-was-thermal-drift) **Retracted**: the expert-slot effect was thermal drift
- [M-053](#m-053-qwen-decodes-at-8-to-14-toks-and-the-round-trips-were-the-first-thing-wrong) Qwen decodes at 8 to 14 tok/s, and the round trips were the first thing wrong
- [M-052](#m-052-the-prefills-expert-slots-never-needed-clearing-and-the-saving-is-45-ms-of-25-s) The prefill's expert slots never needed clearing, and the saving is 45 ms of 25 s
- [M-051](#m-051-a-quantization-kernel-that-was-wrong-at-every-group-size-but-the-one-we-ship) A quantization kernel that was wrong at every group size but the one we ship
- [M-048](#m-048-time-to-first-token-is-not-a-function-of-context-length) Time to first token is not a function of context length
- [M-047](#m-047-prefill-end-to-end-41-s-to-25-s-and-where-the-rest-of-it-is) Prefill, end to end: 41 s to 25 s, and where the rest of it is
- [M-046](#m-046-the-prefill-chunk-has-an-interior-optimum-and-the-app-was-below-it) The prefill chunk has an interior optimum, and the app was below it
- [M-045](#m-045-the-batched-projection-is-bound-by-activations-not-weights) The batched projection is bound by activations, not weights
- [M-044](#m-044-attention-was-the-whole-remaining-budget-and-hid-a-correctness-bug) Attention was the whole remaining budget, and hid a correctness bug
- [M-043](#m-043-overlapping-the-expert-read-with-the-resident-experts-4--reverted) Overlapping the expert read with the resident experts: −4 %, reverted
- [M-042](#m-042-halving-the-round-trips-8--and-gpu-busy-scores-it-zero) Halving the round trips: +8 %, and GPU busy scores it zero
- [M-041](#m-041-one-compute-encoder-per-buffer-instead-of-660) One compute encoder per buffer instead of 660
- [M-040](#m-040-the-gemv-is-bound-by-values-unpacked-not-bytes-moved) The GEMV is bound by values unpacked, not bytes moved
- [M-039](#m-039-per-head-norms-and-an-estimate-wrong-by-45) Per-head norms, and an estimate wrong by 4.5×
- [M-038](#m-038-fusing-the-chain-works-and-gpu-busy-time-makes-it-measurable) Fusing the chain works, and GPU-busy time makes it measurable
- [M-037](#m-037-the-bandwidth-ceiling-and-what-the-seven-failures-actually-meant) The bandwidth ceiling, and what the seven failures actually meant
- [M-036](#m-036-overlapping-cpu-with-gpu-costs-45--on-a-cold-machine-twice-tried) Overlapping CPU with GPU costs 45 %, on a cold machine, twice tried
- [M-035](#m-035-the-gpu-is-idle-46--of-decode-that-is-the-number-and-it-took-five-failures-to-find) The GPU is idle 46 % of decode. That is the number, and it took five failures to find
- [M-034](#m-034-the-cache-default-was-worth-14--batching-the-experts-was-worth-nothing) The cache default was worth 14 %; batching the experts was worth nothing
- [M-033](#m-033-dropping-the-wait-on-cb2-is-not-a-scheduling-change-it-is-a-correctness-change) Dropping the wait on `cb2` is not a scheduling change, it is a correctness change
- [M-032](#m-032-the-shared-branch-overlap-paired-against-its-own-control-30-) The shared-branch overlap, paired against its own control: −30 %
- [M-031](#m-031-the-decode-bottleneck-is-dispatch-latency-and-one-attempt-at-it-failed) The decode bottleneck is dispatch latency, and one attempt at it failed
- [M-030](#m-030-gemma-4-at-4-bits-34x-decode-32x-less-read-same-answer) Gemma 4 at 4 bits: 3.4x decode, 3.2x less read, same answer
- [M-029](#m-029-batched-prefill-for-gemma-225-and-where-the-rest-of-the-time-is) Batched prefill for Gemma: 2.25×, and where the rest of the time is
- [M-028](#m-028-gemma-4-26b-a4b-on-real-weights-correct-and-slow-for-a-known-reason) Gemma 4 26B-A4B on real weights: correct, and slow for a known reason
- [M-001](#m-001-the-repacker-holds-the-memory-invariant) The repacker holds the memory invariant
- [M-002](#m-002-large-requests-beat-splitting-by-a-factor-of-64) Large requests beat splitting, by a factor of 6.4
- [M-003](#m-003-zero-copy-mapping-really-is-free) Zero-copy mapping really is free
- [M-004](#m-004-parallel-expert-reads-are-worth-a-factor-of-18-to-20) Parallel expert reads are worth a factor of 1.8 to 2.0
- [M-005](#m-005-the-gemv-kernel-reaches-52--of-memory-bandwidth) The GEMV kernel reaches 52 % of memory bandwidth
- [M-006](#m-006-the-measurement-error-45-s-of-synchronization-per-command-buffer) The measurement error: 45 µs of synchronization per command buffer
- [M-007](#m-007-two-plausible-optimizations-that-do-not-pay) Two plausible optimizations that do not pay
- [M-008](#m-008-extrapolating-the-moe-alone) Extrapolating the MoE alone
- [M-009](#m-009-the-complete-layer-matches-the-reference-on-first-assembly) The complete layer matches the reference on first assembly
- [M-010](#m-010-the-router-boundary-forces-two-command-buffers-per-layer) The router boundary forces two command buffers per layer
- [M-011](#m-011-prefill-campaign-180-s--56-s-and-four-wrong-hypotheses) Prefill campaign: 18.0 s → 5.6 s, and four wrong hypotheses
- [M-012](#m-012-io-overlap-does-not-pay) I/O overlap does not pay
- [M-013](#m-013-the-decoding-bottleneck-is-not-io) The decoding bottleneck is not I/O
- [M-014](#m-014-fusing-command-buffers-145) Fusing command buffers: ×1.45
- [M-015](#m-015-two-kernel-rewrites-with-no-effect) Two kernel rewrites with no effect
- [M-016](#m-016-top-p-sampling-cost-more-than-the-lm-head) Top-p sampling cost more than the LM head
- [M-017](#m-017-why-the-kv-cache-is-not-reused-across-turns) Why the KV cache is not reused across turns
- [M-018](#m-018-the-eight-slot-lead-was-the-lead-of-the-overheads-it-masked) The eight-slot lead was the lead of the overheads it masked
- [M-019](#m-019-the-prefill-on-the-other-hand-really-is-io-bound) The prefill, on the other hand, really is I/O-bound
- [M-020](#m-020-reusing-the-kv-cache-across-turns-time-to-first-token--6) Reusing the KV cache across turns: time to first token ÷ 6
- [M-021](#m-021-the-120b-is-in-the-inverse-regime-of-the-20b) The 120B is in the inverse regime of the 20B
- [M-022](#m-022-readcompute-overlap-has-nothing-to-overlap) Read/compute overlap has nothing to overlap
- [M-023](#m-023-where-the-headroom-stands-on-this-machine) Where the headroom stands on this machine
- [M-024](#m-024-compute-first-what-is-already-there) Compute first what is already there
- [M-025](#m-025-speculative-decoding-attacking-arithmetic-intensity) Speculative decoding: attacking arithmetic intensity
- [M-026](#m-026-q8-on-the-dense-weights-the-per-position-gate-passes-the-decision-does-not) Q8 on the dense weights: the per-position gate passes, the decision does not
- [M-027](#m-027-q8-on-the-dense-weights-built-measured-removed) Q8 on the dense weights: built, measured, removed

---

## M-083, Qwen 4 wants 32 slots a layer, because speculation turns hits into fewer copies
**2026-12-06, M4, 24 GiB, Qwen 4 35B-A3B Q4, greedy, MTP guesses, three tokens a verification, 8k context**

Found by a user, as M-079 was: in the app, 64 slots seemed faster than 96 and than the default
of 8. The prompts differed, and most of that was the prompts: a translation accepts more guesses
than a reasoned answer and runs near 13 tok/s at any count. Measured with the prompt fixed.

`hydra chat qwen4 <prompt> --slots N --temperature 0 --context 8192`, two rounds in opposite
orders, the same tokens in every run of a prompt.

Short answer, reasoning off, 213 tokens (the M-079 prompt):

| slots | tok/s, rounds 1, 2 | verification | hits | footprint |
| ---: | --- | ---: | ---: | ---: |
| 8 | 13.12, 13.25 | 172, 171 ms | 69 % | 1.5 GiB |
| 16 | 12.89, 13.66 | 176, 165 | 77 % | 2.1 GiB |
| 32 | 14.04, 13.82 | 160, 163 | 85 % | 3.2 GiB |
| 48 | 13.46, 13.85 | 168, 162 | 89 % | 4.3 GiB |
| 64 | 13.76, 13.03 | 164, 173 | 91 % | 5.4 GiB |
| 96 | 13.68, 13.21 | 165, 170 | 92 % | 6.2 GiB |
| 128 | 13.89, 13.98 | 162, 161 | 92 % | 6.2 GiB |

Longer answer, reasoning on, 600 tokens:

| slots | tok/s, rounds 1, 2 | verification | hits | footprint |
| ---: | --- | ---: | ---: | ---: |
| 8 | 10.74, 11.33 | 186, 176 ms | 77 % | 1.5 GiB |
| 32 | 10.85, 12.16 | 184, 163 | 91 % | 3.2 GiB |
| 64 | 11.49, 12.03 | 173, 165 | 95 % | 5.5 GiB |
| 128 | 12.08, 12.08 | 164, 164 | 97 % | 7.7 GiB |

The first round of the longer test rises with run order whatever the count, so it measures the
machine warming. The second ran in the opposite order: 32, 64 and 128 tie near 12.1, and 8 is
last although it ran last. In the short test 32 and 128 lead and 8 is near the bottom in both
rounds. At 128 the short run never filled its cache, which is why its footprint matches 96.

**Why Qwen 4 and not Qwen 3.6.** M-079 measured Qwen 3.6 without speculation, where a hit saves
a copy nobody was waiting long for. Since M-081 a verification borrows every expert the slot
cache holds and copies only the rest, and copies are what a verification costs (M-082). More
slots, fewer copies, until the hit rate flattens: 85 to 91 % at 32, 97 % at 128, while each
slot past that takes memory from the page cache that serves the misses.

**What changed.** `preferredSlotsPerLayer` is 32 for Qwen 4 and stays the minimum for Qwen 3.6.
The gain is modest, about 7 % over 8, for 1.7 GiB more memory.

---

## M-082, Reading the verification's next experts early does not pay: the copies and the GPU share one memory
**2026-12-06, M4, 24 GiB, Qwen 4 35B-A3B Q4, 8 slots a layer, greedy, MTP guesses, three tokens a verification, 97 tokens**

This retires the last paragraph of M-081, which named this as the next lever.

**What was built.** Decoding's guess (D-029), batched. Each layer's first half also applied the
next layer's router to every token of the batch, as a GEMV a token since Qwen 4's router is
BF16. After the wait, the union of those guesses started reading into a second staging bank
while the GPU ran this layer's experts and the next layer's mixer. The next layer took what was
already there and read only the rest. Output was unchanged and a unit test covered the two
banks.

**The guesses were good.** In chat, 59 % of the experts read early were then used, and they
supplied 57 % of the verification's reads. Reading only each token's best two: 83 % used, 22 %
of the reads.

**The time did not move, or got worse.** The M-080 prompt, every arm run back to back in the
same round, twice. The waits and I/O are inside the verification's layers, without the head:

| | tok/s | verification | GPU waits | expert I/O |
|---|---|---|---|---|
| no early reads | 10.72, 10.76 | 191 ms | 66 ms | 70 ms |
| early reads beside this layer's | 9.60, 10.16 | 203 ms | 73 ms | 75 ms |
| early reads after this layer's | 8.31, 8.93 | 231 ms | 109 ms | 52 ms |
| after, each token's best four | 9.02, 9.07 | 227 ms | 105 ms | 51 ms |

An earlier round seemed to favour the early reads, 94 ms of I/O against 102, with the
verification at 193 to 195 ms against 193 to 204: within drift (M-039). Varying the depth
(best two, best four, experts two tokens agreed on) gave the same picture.

**Why.** The verification's reads are mostly page-cache copies, about 30 MB a layer at roughly
12 GB/s, so they cost CPU time and memory bandwidth, not time spent waiting for the SSD. Started
beside this layer's own reads, the early reads compete with them. Started after them, they
overlap the GPU instead, and the GPU slows by more than the I/O saves: its waits go from 66 ms
to 108. The lesson resembles M-022's for a different reason. There the reads were too fast to
leave anything to hide; here they need the same memory as the compute they would hide behind.

**Decoding's own early reads**, checked while here: 8.87 and 9.73 tok/s with them against 9.24
and 9.81 without, and mixed under speculation. Neutral on Qwen 4, so D-029 stands as it is.

The code was removed. What would help is reading less, not reading earlier.

---

## M-081, A third of the GPU time was choosing eight experts out of 256
**2026-12-06, M4, 24 GiB, Qwen 4 35B-A3B Q4, 8 slots a layer, greedy, 97 to 128 tokens**

`HYDRA_PROFILE_KERNELS=1` now times every dispatch: each gets a compute encoder of its own with
a GPU timestamp at its start and end (Apple GPUs sample at encoder boundaries, not dispatch
boundaries, and a sample buffer holds at most 4096 samples). The first profile of a Qwen 4
decoding step, 70.8 ms of GPU a token:

| kernel | ms a token | calls | µs each |
|---|---|---|---|
| `mlx_affine_gemv_8` (resident weights) | 29.9 | 525 | 57 |
| `router_topk` | **23.4** | 79 | **296** |
| routed experts | 10.2 | 80 | |
| everything else | 7.3 | | |

**The router.** Top 8 of 256 logits, then a softmax over the eight, on a single thread: eight
passes over the logits in device memory, each scanning the chosen list for every expert. It
was written for GPT-OSS's 32 and 128 experts, and the cost is quadratic in what it skips. It
is now one simdgroup with the logits in registers, `simd_max` for the value and `simd_min` for
the smallest index holding it, so ties break as before and the selection is identical. 296 µs
became 5.8. The batched router and both of Gemma's had the same loop and now share the
selection; Gemma's decode router had been launched with one thread.

**The experts.** Decoding ran 27 dispatches a layer for the routed experts: eight gate GEMVs,
eight up, a SiLU, eight down, a scale and a sum, each 64 to 256 threadgroups and serialized by
the encoder though the experts are independent. Two kernels now do it, an expert being a grid
dimension: gate, up and SiLU for all eight, then down, routing weight, rank-ordered sum and the
shared expert. Each row's arithmetic is the GEMV's. Dispatches fell from 2408 to 1379 a token
and GPU time by only 2 ms: a dispatch costs 0.7 µs here, so the count was never the cost.
`HYDRA_NOFUSE` keeps the old path.

**The verification.** The same two kernels, batched: each (token, rank) pair finds its expert
through a table of GPU addresses, since a verification touches up to 32 distinct experts and a
kernel has 31 buffer slots. Before, each distinct expert was its own GEMM of 16 to 64
threadgroups plus a transpose and a chunk sum, 60 ms of GPU a verification. The verification
also copied every expert it used, including those already in the decoding cache; it now borrows
those, pinned, and copies only the rest.

| | before | after |
|---|---|---|
| one decoding step (`bench-verify`) | 119 ms (69 GPU) | 92 ms (43 GPU) |
| verification of 2 / 3 / 4 | 174 / 194 / 211 ms | 111 / 120 / 134 ms |
| decoding, no speculation | 7.8 to 8.6 tok/s | 9.7 tok/s |
| prediction layer, three tokens a verification | 9.4 tok/s | 10.75 tok/s |
| prediction layer, four | 8.2 tok/s | 8.7 to 9.6 tok/s |

Output is unchanged; all 552 tests pass, including the ones comparing a verification's rows
with plain decoding.

**What is left is reads.** A decoding step is now 43 ms of GPU and 39 ms waiting for experts.
In a real verification the expert wait is the larger part, 134 ms of a 237 ms step in one
sample, because varied text keeps choosing experts no cache holds. Decoding hides some of
that by guessing the next layer's experts and reading them during the current one (56 % right);
the batched pass does not guess yet, and that is the next lever.

---

## M-080, Qwen 4 speculates: the guesses are good, the expert reads set the price
**2026-12-06, M4, 24 GiB, Qwen 4 35B-A3B Q4, 8 slots a layer, greedy, 128 tokens**

**The verification.** `hydra bench-verify` after a 256-token prompt, medians: one decoding step
114 ms (70 ms of GPU), a verification of two tokens 162 ms, three 191 ms, four 205 ms. Those
were reached in three steps: merging each layer's expert groups and the next layer's mixer into
one command buffer, copying the batch's experts with parallel `pread` into a staging pool, and a
4-wide GEMM tile for batches of four or fewer. Mapping the expert files without copying was
tried twice: the whole file wired 6 GB and stalled, and per-blob mappings were slower than the
copy.

**N-gram guesses**, on a prompt that repeats itself: 13.5 tok/s against 9.8 without speculation,
81 % of guesses accepted, output identical. On ordinary text they rarely fire: 4 verifications
in 126 steps, 7.97 against 7.84 tok/s.

**The prediction layer**, one prompt (a short Python function and its explanation), the same
128 tokens in every run:

| tokens a verification | tok/s | verification | drafting a step | guesses accepted |
|---|---|---|---|---|
| none | 7.84, 8.55 | | | |
| 2 | 9.22 | 185 ms | 12 ms | 59 of 70 (84 %) |
| 3 | 9.40 | 228 ms | 23 ms | 74 of 108 (69 %) |
| 4 | 8.21 | 270 ms | 33 ms | 78 of 153 (51 %) |

The two runs without speculation are the drift between batches (thermal, M-039); the widths
were each run beside the second. Every guess after the first is right less often than the one
before, and on real text a verification costs more than in the benchmark (270 ms at four
against 205), because varied tokens choose more distinct experts and each is read once per
pass. At four the last guess no longer pays for its reads. Three is the default with the
drafter.

**Why not the published doubling.** On a machine that holds the model, a verification of four
costs little more than one token, so every accepted guess is nearly free. Here a verification's
cost grows with the distinct experts it reads, about 40 ms a token, so the gain is about 10 %.
The guesses are not the limit; the reads are.

---

## M-079, Slots do matter, for Gemma, and the default is now set per model
**2026-11-14, M4, 24 GiB, Gemma 4 26B-A4B Q4 and Qwen 3.6 35B-A3B Q4, 8k context, 300 tokens**

This retires the conclusion of M-055 for Gemma, and the README sentence built on it. It was
found by a user, not by this file: in the app, same prompt each time, Gemma went from 8.4 tok/s
at the recommended setting to 10.3 at 48 slots, 12.1 at 64 and 12.6 at 96.

M-055 interleaved only Qwen, 8 against 64, found nothing, and applied the finding to Gemma.
Gemma had only been measured unpaired, and that unpaired run showed 7.44 against 11.60 tok/s
with GPU busy going from 24 % to 54 %. A ratio measured inside a token is the drift-resistant
signal (M-053), and it was in the table and dismissed by analogy.

### The measurement

`hydra chat <model> "What are the ten cities with the highest population?" --slots N
--tokens 300 --context 8192 --seed 7`, three rounds in three different orders, one discarded
warm-up run first. The seed is fixed, so every run of a model generates the same tokens and
routes to the same experts; the slot count is the only thing that differs.

Gemma 4, Q4:

| slots | tok/s, rounds 1, 2, 3 | median | wall a token | GPU a token | hits | footprint |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 10.18, 11.49, 7.95 | 10.18 | 90.4 ms | 49.9 ms | 64 % | 2.69 GiB |
| 16 | 10.93, 12.16, 11.96 | 11.96 | 81.2 | 49.9 | 74 % | 3.43 GiB |
| 32 | 11.42, 12.80, 12.83 | 12.80 | 73.7 | 49.1 | 85 % | 4.93 GiB |
| 48 | 12.07, 13.08, 11.46 | 12.07 | 72.3 | 48.8 | 91 % | 6.45 GiB |
| 64 | 12.58, 13.06, 12.78 | 12.78 | 69.8 | 48.5 | 95 % | 7.96 GiB |
| 96 | 13.35, 13.23, 10.12 | 13.23 | 66.0 | 48.5 | 98 % | 10.9 GiB |
| 128 | 13.08, 13.09, 13.18 | 13.09 | 67.5 | 48.4 | 98 % | 11.9 GiB |

Eight slots came last in all three rounds. The time per token falls with every step up to 96,
in every round, and the GPU's share does not move.

Qwen 3.6, Q4:

| slots | tok/s, rounds 1, 2, 3 | median | wall a token | GPU a token | hits | footprint |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 12.92, 12.80, 12.56 | 12.80 | 54.8 ms | 42.8 ms | 63 % | 1.04 GiB |
| 16 | 13.09, 12.70, 11.92 | 12.70 | 55.2 | 42.7 | 70 % | 1.58 GiB |
| 32 | 12.71, 12.35, 12.77 | 12.71 | 58.5 | 45.3 | 78 % | 2.64 GiB |
| 64 | 11.79, 11.59, 11.98 | 11.79 | 58.3 | 45.7 | 87 % | 4.75 GiB |
| 128 | 11.28, 11.23, 11.37 | 11.28 | 66.6 | 52.0 | 95 % | 9.00 GiB |

The opposite sign. Nothing beats the minimum, and from 64 up it is slower in every round.

### Why Gemma pays for a miss

Between 8 and 96 slots a Gemma token gets 24 ms faster, and all but 1.4 ms of it is CPU. At 8 slots, 36 % of
240 expert lookups miss, about 86 a token, so a miss costs about 0.28 ms. M-056 timed a warm
`pread` of one expert at 0.26 to 0.38 ms. The figures agree.

So M-055's mechanism was right: a miss is served from the page cache, not the disk. Its
conclusion was not. A copy from page cache is cheap, but every one of them sits on the critical
path, between the router's choice coming back to the CPU and the GPU that waits for the
experts. Eighty-six of them are a quarter of the token. In August the other overheads were
larger and the spread between runs was wider, and this was inside the noise. After the dispatch
and attention work it is the largest CPU cost left in a Gemma token.

### Why Qwen does not

Its CPU share is 12 to 15 ms at every slot count, so the misses it avoids were not costing it
anything measurable. Its experts are about half Gemma's size, which would make each miss
cheaper, but not free, and why its misses disappear from the wall time is not established.
Neither is why its GPU time rises with the cache, 42.8 ms to 52.0 between 8 and 128 slots.
That has the look of the GPU reading from a larger, more scattered allocation, and it is a
guess, recorded as one.

### What changed

The recommended count belongs to the model now, `ModelDescriptor.preferredSlotsPerLayer`:
a quarter of the pool for Gemma, 32 of 128, and the minimum for everything else. Thirty-two is
where Gemma's curve bends, about 70 % of the gain for 2.2 GiB; 64 buys another 5 % for 3 GiB
more, and is one step of a stepper away for anyone who wants it. The policy, renamed from
`balanced` to `recommended`, caps the preference at half the room the machine has left, which
does not bind on 24 GiB and stops a smaller machine giving its page cache to the experts.

A second fault turned up on the way. With the app's "recommended" switch on, the label read
the minimum, 8, while the engine, handed no count, loaded `balanced`, 16. Both now read the
same policy, and the footprint shown is the footprint of what will load.

### What this retires

M-055 for Gemma, and the README's "doubling the cache buys about 3 %", which came from a
16-against-8 comparison when other costs dominated. M-054 stays retracted as it was: its own
data was 8 to 24 slots on Qwen, and Qwen still shows nothing there.

### The rule that generalizes

A null result on one model is a result about that model. This file says it after every
comparison and still let one model's flat curve stand for another model with half the experts
and twice the bytes in each.

---

## M-078, The key row was read eight times, and the chunk count that was right stopped being right
**2026-08-22, M4, 24 GiB, Qwen 3.6 35B-A3B Q4**

Qwen puts sixteen query heads over two key/value heads, so eight query heads share every row of
the cache. The decode kernel launched one threadgroup a query head, and each of those eight read
the same bytes for itself.

At 21,504 keys the split kernel delivered **8.4 GB/s of useful bytes** while the machine measured
**100 GB/s** in the same run. Multiply the useful figure by the eight-fold duplication and it is
moving about 67, so this was not a kernel that needed to be cleverer. It was a kernel reading the
same thing eight times.

### Reading a row once for four heads

The grid is now over groups of query heads that share a row. One threadgroup loads a key, uses it
for four dot products, loads the matching value, and accumulates it into four running sums. Four
rather than eight is a register budget: a lane already carries `headDim / 32` accumulators a head,
which is 8 at Qwen's 256-wide heads, so four heads cost 32 floats and eight would cost 64. Gemma's
512-wide global heads would cost 128, which is why the ungrouped kernel still exists and the
grouped one is used only where the group divides both the head count and the grouped-query ratio.
A group straddling two key/value heads would read one row for four queries that do not share it,
which is not slower, it is wrong.

The arithmetic per head is unchanged, online softmax and correction included, and the partials go
into the slots the merge already reads. `groupedMatchesUngrouped` compares the two kernels on the
same input at three shapes and both against the CPU reference, so they cannot have drifted
together.

### The result, and the parameter it moved

| | µs at 21,504 keys | useful GB/s |
| --- | ---: | ---: |
| one row a head | 5,272 | 8.4 |
| a row for four heads | 3,982 | 11.1 |

A 24 % cut, well short of the fourfold traffic reduction, because the kernel stops being
bandwidth-bound. The chunk sweep says what binds instead:

| chunks | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| before | **5,038** | 5,045 | 5,223 | 6,069 | 6,359 |
| after | 7,099 | 3,948 | 3,849 | 3,172 | **2,825** |

**The optimum moved from two chunks to thirty-two, in the opposite direction.** Grouping cuts the
threadgroup count fourfold along with the traffic, so the machine goes from short of bandwidth to
short of work. M-068 measured the floor at 8 against the kernel that read a row a head, and that
number had been sitting in the code as settled ever since. Shipping the new kernel with the old
rule would have looked like a 24 % win, been recorded as one, and left a third of the improvement
in place with a real measurement beside it saying the work was done.

Against the best configuration of each, 2,825 µs against 5,038, the kernel is **1.78 times
faster**. The sweep is still rising at 32, which is the cap the partial buffers allow, so 32 is a
floor on the right answer rather than the answer.

### End to end, which is the number a user feels

One 21,000-token prefill, six alternating pairs, the split enabled in both arms so this isolates
grouping rather than measuring it together with the split:

| | tok/s |
| --- | ---: |
| one row a head | 8.13 |
| a row for four heads | 10.17 |
| | **+25.0 %** |

Attention is roughly a third of Qwen's token at that length (M-067), and a 1.78-fold kernel
improvement on a third of the work arriving as 25 % of the token is about what that implies. The
per-round spread was 6.8 % to 48.3 %, which is this machine, and the median is what the harness
reports for that reason.

### Three instruments that had drifted

Recorded together because the pattern matters more than any one of them. Each was written to
answer one question and reused for the next without re-reading its own assumptions.

- `hydra search` priced the untrimmed URL and title after the block had begun trimming them,
  reporting a cost the model never paid.
- `bench-attention` compares two kernels and there are now three, so with grouping on, one of its
  column headings named a kernel that was not running.
- `bench-long-decode` was hard-wired to the split, which was the right question until a second
  change landed on the same kernel. It now takes the arm as an argument, and its summary lines are
  labelled from that arm rather than from the comparison it used to make.

---

## M-077, The loop was in the deliberation, not the sampler
**2026-08-21 and 2026-08-22, M4, 24 GiB, Qwen 3.6 35B-A3B Q4 and Q8**

> **Read this first.** Most of what follows is a sampler investigation that found a real effect
> and was not the answer. The answer is at the end: **every failure was inside `<think>`**, and a
> turn that is handed its facts and told not to deliberate does not fail at all: zero
> degeneration where the best sampler configuration still gave fifteen. The frequency penalty
> below is kept because thinking turns *without* search still degenerate, and it still helps
> them. It is not what fixed search.

Web search made a turn three to four times longer than any answer this project had measured, and
the repetition M-069 and M-072 closed came back with it. Reported as "he doesn't even consider my
prompt and is hallucinating all the way through", against an answer that produced 2,894 tokens of
reasoning and **two characters** of text.

M-072 measured 700-token generations and found no verbatim loop at the shipped settings. At 1,200
the same settings produce a 448-token single-word loop, `new new new …`, in the middle of a
sentence. **The card's recipe is not wrong. It was validated in a regime the product has left.**

### The instrument, before the result

M-072 lists six measurements that were wrong about their own method, so the detector proves
itself on known-bad and known-good text before any batch is believed, and `tools/degeneration.py
--self-test` is the first thing `tools/repetition-batch.sh` runs.

Its first version **failed that self-test**: it looked for an n-gram repeating exactly n words
later, which finds `multilingual support, multilingual support,` and is blind to `the previous
turn had a previous turn with …`, whose cycle is eight words long. The shipped detector is
period-agnostic. A second fault, found during analysis, was that it scored the harness's own
kernel dispatch tables along with the prose; stripping them changed **no** number, which is worth
recording precisely because the correction was null.

Interleaving, which every throughput measurement here needs, is **not** needed for this one:
output depends only on the seed and the configuration, so thermal state changes how fast a run
goes and not which tokens come out. Seeds are odd only, because `TokenSampler` seeds with
`seed | 1` and consecutive seeds are one stream (M-072).

### What does not work

| | 1001 | 1003 | 1005 | 1007 | 1009 | 1011 | worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped (`repeatWindow` 0) | 0 | 0 | 1 | **113** | n/a | n/a | **113** |
| `repeatWindow` 256 | 0 | 0 | 1 | **448** | 0 | 1 | **448** |

Bounding the window is a null, and its worst case is worse. The comment in `Sampling.repeatWindow`
predicted that an unbounded penalty pushes a model off words it legitimately needs; that is real,
but it is not what breaks a long answer, and the reason is the next table.

### What does, and why neither half works alone

A **flat** penalty is paid once. A token emitted four hundred times still owes the 1.5 it owed
after the first, so if the logit gap driving a loop was ever wider than the penalty, nothing in
the sampler closes it and the loop is stable **by construction**. A count-proportional term
escalates instead.

| frequency | window | 1001 | 1003 | 1005 | 1007 | 1009 | 1011 | worst |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 256 | 0 | 0 | 1 | 448 | 0 | 1 | **448** |
| 0.05 | 256 | 0 | 53 | 0 | 0 | 0 | 0 | **53** |
| 0.2 | **0** | 27 | 17 | 13 | 12 | 20 | 18 | **27** |
| 0.2 | 256 | 8 | 10 | 1 | 0 | 0 | 15 | **15** |
| 0.5 | 256 | 3 | 5 | 6 | 0 | 0 | 1 | **6** |

Monotonic in the dose, at constant output length. That is a mechanism rather than a seed
accident, which a two-arm comparison at this sample size could not have established.

**The window is a null on its own and necessary in combination.** With a flat penalty it bounds
something nothing reads; with a count-proportional one it is what stops the term charging words
the answer needs again. Unbounded at 0.2, every one of six seeds degrades; bounded, half are
clean.

### Where it stops being worth it

The residual repeats change kind as the dose rises, and the last step is visible in the prose:

| dose | what is left |
| ---: | --- |
| 0 | `new` × 448, a destroyed answer |
| 0.05 | `key` × 53, still destroyed |
| 0.2 | `under those exact names` × 8, a blemish |
| 0.5 | `whatever`, `whatsoever`, `ZE`, rare-token drift |

At 0.5: *"under Tongyi Lab/Qwen series includes many open-source models such as the base chat
assistants, vision-language assistants (e.g., Vision Language Models (VLMs) & VLMs
(Vision-Language Models), etc."*. The grammar has gone. **0.2 is the knee.**

### The control that makes it shippable

Short answers, 450 tokens, the regime M-069 and M-072 actually tuned:

| | worst repeat | average words |
| --- | ---: | ---: |
| frequency 0 | 0 | 329 |
| frequency 0.2 | 0 | 329 |

No difference, and the prose reads the same. The change costs nothing where the old settings
were measured and pays where they were not.

### Amended the same day: the regime was not held constant, and the default seed is bad

The tables above were run **without web search**, and the failure being fixed had search in it.
That is M-072's fourth fault, one failure measured and another reasoned about, committed on the
page that catalogues it. The first end-to-end check at the new defaults, with search on, produced
three cascading loops (`to them` × 17, `for OpenAI releases` × 5, `cutoff` × 23) and drifted from
Qwen to OpenAI mid-sentence. So the claim was re-run rather than argued.

Same four seeds, same settings, the one variable changed:

| seed | 1001 | 1003 | 1005 | 1007 | worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| no search | 8 | 10 | 1 | 0 | **10** |
| with search | 8 | 0 | 10 | 4 | **10** |

**Search is not the differentiator.** The trajectory moves between seeds, as any prompt change
does, and the magnitude does not. The fix holds in the regime that motivated it.

What the end-to-end run had instead was the **default seed**, `0x5EED1234`, which is not in the
sample above and is a bad draw: 23 repeats where these six give 0 to 10.

That is a product fault rather than a sampling one. `TokenSampler` reads `Sampling.seed` only
when its stream has not yet started, so the constant decides the **first generation after every
model load**: every user's first answer on a fresh model was the same draw, and this one
degenerates. It is also why the application reproduced a CLI run word for word, which was
convenient for debugging and hid the problem in plain sight.

The engine now draws a seed per load. The CLI keeps the constant: `hydra chat` is an instrument
and its value is that two runs agree.

### What actually fixed it, the next day

The sampler was already at its best measured setting and the answers were still wrong. Five
configurations, six seeds, 1,200 tokens, worst single-word or phrase loop:

| configuration | worst |
| --- | ---: |
| Qwen's own thinking recipe (`presence_penalty` 0) | 321 |
| `presence` 1.5 alone, as shipped before this | 448 |
| `presence` 1.5 + `frequency` 0.2 + window 256 | 15 |
| **thinking off** | **0** |

Every failure recorded all day, `multilingual support` × 43, `new` × 448, `key` × 321, `Tong`
× 113, corrupted names like `QwW-max` and `QwO`, a mid-sentence drift from Qwen to OpenAI, was
inside the reasoning block. The answers, whenever the model reached one, were fine.

So search stopped asking the model to deliberate. **The turn is split**: it is asked for a
search query directly, with thinking closed and a 64-token bound; the recurrence is rewound to
the checkpoint `prefill` leaves at the end of the conversation, so nothing is reprocessed; the
results are fed; and the answer is written with thinking closed as well. The tool declaration is
gone, which also returns the 317 tokens it cost at the head of every prompt: the prompt for a
searching turn fell from 448 tokens to 36.

Three things were needed on top of the split, each found by a case that broke:

- **The date must not be tied to the tool declaration.** It was, so deleting tools deleted the
  date and the model went back to answering from its training cutoff and calling the results
  fabricated. It now has its own flag.
- **The trust instruction must sit after the results, not only in the system turn.** Handed a
  result whose URL was `huggingface.co/Qwen/Qwen3.8-27B`, the model wrote that no such model
  existed and cited that result in the next sentence. The same words a thousand tokens earlier
  did nothing.
- **It must permit synthesis.** The first wording said "report what the sources say", which is
  right for a lookup and makes the model refuse every comparison no single source answers. It
  now says to combine what several say and not to refuse.

### The instrument, corrected twice more

The web is not a fixed input. Two identical queries a minute apart returned 990 and 996 tokens,
which is enough to move a generation onto another trajectory, so a prompt A/B against a live
endpoint is not an A/B. One conclusion in the first draft of this entry ("trimming the preamble
caused a loop, measured on the same seed") was drawn that way and is **withdrawn**: the trim and
six tokens of different web page are indistinguishable in it. The trim stays reverted on the
trade rather than on the evidence.

`hydra search --save` records a response and `hydra chat --search-from` replays one, so the
comparison can be made on a fixed input.

The equivalence tests were also found to verify their central invariant at **four and ten
tokens** while the product runs at three thousand. Chunked prefill against token-by-token now
runs at 512 across dozens of chunk boundaries, and greedy output at 4,488 tokens is byte
identical between chunk sizes of 512 and 64. The recurrence is sound; this was not the cause.

### What this does not establish

Six seeds, one prompt, one model, thinking on. The **magnitude** column carries the claim, as
M-072 argued: 448 against 15 is a magnitude, and the flagged-rate column (1, 1, 3, 3 across the
dose) carries no information at this sample size and is not quoted as if it did. Gemma and
GPT-OSS are untouched: the frequency penalty is off unless a model's own defaults ask for it,
and only Qwen's do.

---

## M-076, After the matrix kernel the tower is not the cost any more
**2026-08-20, M4, 24 GiB, Gemma 4 26B-A4B Q4**

Asked whether the vision path could go faster still. It can, a little, and the answer to where the
time now sits is somewhere else entirely.

### Time to the first token, Gemma at 560 soft tokens

| | seconds | share |
| --- | ---: | ---: |
| the vision tower | 7.4 | 33 % |
| the language model's prefill of 540 image tokens | 14.7 | **67 %** |

The image path prefills at the same rate as ordinary text, 42 tok/s against 42 for a
913-token paragraph, so there is nothing image-specific in that half. It is simply what this
model costs per token.

### What is left inside the tower

| removed | blocks |
| --- | ---: |
| nothing | 6.45 s |
| the MLP | 3.38 s |
| attention | 3.92 s |
| the qkv pack | 6.15 s |
| the per-layer wait | 6.43 s |

So **the MLP is now 48 % and attention 39 %**, the reverse of before the matrix kernel. The MLP is
three GEMMs a layer, 1.95 TMAC over the tower, and it runs at **636 GMAC/s** against the roughly
800 this machine reaches on a projection: there is almost nothing left in it. Attention is at 22
GMAC/s, so it still has room, but taking it all would save 2.4 s of a 22 s wait.

The command buffer a layer, and its wait, cost nothing measurable. The qkv pack costs 0.3 s.

### A dispatch reduction that bought nothing

Gemma's prefill issued **881 dispatches a token against Qwen's 83** on the same prompt, because
its expert path copied one row in and scattered one row out per (token, expert) in Swift loops,
and Gemma routes to eight experts over thirty layers. Qwen's prefill has always used the batched
`gather_rows` and `scatter_expert_scaled` for this; Gemma's was written with the loops.

Replacing them halved the dispatches, 881 to 421 a token, and **changed the time by nothing at
all**: 42 tok/s before, 42 after. Dispatch count was not the constraint. The change is kept
because it is strictly less work and matches the sibling implementation, not because it was worth
anything.

What prefill is actually made of, for both models on a 913-token prompt:

| | Gemma | Qwen |
| --- | ---: | ---: |
| attention, router, dense branch | 9.8 s | 10.0 s |
| the expert GEMMs | 6.7 s | 4.3 s |
| reading experts from SSD | 4.6 s | 2.9 s |
| bytes read | 27.5 GiB | 17.9 GiB |

No pathology, and nearly the same shape for both. Gemma reads half again as many expert bytes,
which is what its slower rate is made of.

### So the honest ranking

1. **The resolution.** 280 soft tokens instead of 560 halves everything, tower and prefill
   together, and is one line. It is by far the cheapest lever and the only large one.
2. **Prefill itself**, which is two thirds of the wait and is the same problem for every long
   prompt, image or not. M-061 and M-062 already attacked it once.
3. **The tower's attention**, worth about 2.4 s of 22 if it reached GEMM rates, which would mean
   amortizing the softmax round trip and the diagonal rescale over more than eight keys a step.

---

## M-075, Matrix instructions halve the vision towers, and Gemma outgrows Qwen
**2026-08-20, M4, 24 GiB, both towers, real weights**

M-073 templated the patch attention on its head width and took Qwen's tower 2.4x faster, leaving
it at roughly 5 GMAC/s where the projections in the same tower reach 800. This closes more of
that gap and answers what the extra speed buys.

### The tiled kernel was already at its own optimum

Every shape parameter swept before touching the algorithm:

| | measured |
| --- | --- |
| key tile 16 / 32 / 64 | 14.47 s / 15.19 s / exceeds threadgroup memory |
| queries a threadgroup 8 / 16 / 32 | 8 is best |
| removing the per-head norms | no effect |
| removing attention | **74 % of block time** |

So the parameters were finished and the structure was the problem. Not the cross-lane reduction,
which M-073 measured as free, and not the exponentials: every lane re-reads K and V from
threadgroup memory for each key, about four useful multiply-accumulates against six loads and the
address arithmetic around them.

### simdgroup_float8x8

A matrix is loaded once into registers and reused across an entire 8x8 tile, so one load feeds
eight rows. A simdgroup owns eight queries and walks the keys eight at a time, holding the output
as `HEAD_DIM / 8` accumulators; each step is `Q·Kᵀ`, a diagonal rescale of the accumulator when
the running maximum moves, and `P·V`.

The softmax cannot stay in the matrices, because a row maximum and a row sum are reductions across
a matrix's columns and have no simdgroup-matrix form. The score tile goes out to threadgroup
memory, is normalized there by eight lanes, and comes back as `P`: 64 floats a step against the
1152 multiply-accumulates it enables.

| tower | tiled | matrix | |
| --- | ---: | ---: | ---: |
| Gemma, 280 tokens | 4.76 s | 2.54 s | **-47 %** |
| Gemma, 560 tokens | 14.53 s | 6.31 s | **-57 %** |
| Qwen, 1024 patches | 1.8 s | 0.9 s | -50 % |
| Qwen, 4096 patches | 11.4 s | 4.5 s | **-61 %** |

Both towers, one kernel: their heads are both 72 wide.

Falsified by injection against the double-precision reference: no rescale of the accumulator, 22
failures; keys loaded untransposed, 25; the final normalization dropped, 25. Two threadgroup
arrays were also sized for one simdgroup's state while being indexed for two, which is silent
corruption of a neighbour's numbers rather than a fault, and was caught by reading rather than by
running.

### What it buys, and the resolution it pays for

Gemma's processor accepts `(70, 140, 280, 560, 1120)` and nothing else, so this is a choice among
five. Time to the first token on one 3072x2304 photograph, tower plus prefill, model load
excluded:

| | image | tokens | to first token |
| --- | --- | ---: | ---: |
| Qwen, as 0.5.0 shipped | 1152x864 | 972 | 31.2 s |
| Qwen, matrix kernel | 1152x864 | 972 | 26.9 s |
| Gemma 140 | 624x480 | 130 | 6.2 s |
| Gemma 280 | 912x672 | 266 | 11.3 s |
| **Gemma 560** | **1296x960** | 540 | **22.2 s** |
| Gemma 1120 | 1824x1344 | 1064 | 48.6 s |

**Gemma at 560 is the most resolution that still beats Qwen**: 1.25 megapixels against 0.99, and
nine seconds sooner than what 0.5.0 ships. 1120 is 2.5x Qwen's pixels for 1.6x its wait, which is
a real option and not the default.

Qwen's own budget stays at 1024. Its tower is now 4.7 s of a 26.9 s wait, so the text prefill is
what its number is made of, and raising the budget would raise both halves.

---

## M-074, Gemma reads images, and the bug was in the one stage nothing tested
**2026-08-20, M4, 24 GiB, Gemma 4 26B-A4B Q4**

The second vision tower. It shares a depth and a width with Qwen's and almost nothing else, and
the differences were written down as a table before any code was written rather than discovered
one at a time. Four of them were settled against the checkpoint or the reference rather than
assumed:

| | settled by | failing form |
| --- | --- | --- |
| grid rule | the checkpoint's own image processor | a divisor search, wrong in kind |
| RMSNorm is `w`, not `1 + w` | weights averaging **+2.65**, not ~0 | every activation inflated with depth |
| the value is normalized, by a norm with no weight | the reference; **no tensor exists** for it | 8 assertions |
| attention scale is 1, not `1/sqrt(72)` | the reference sets it outright | every logit shrunk 8.5x |

### What cost the day

The tower agreed with its double-precision reference at three grid shapes, and the model still
described a French tricolour as *"overlapping text and scrambled letters"*.

**The projection was unstaged.** The batched MLX kernel reads its activations transposed and needs
the per-group sums of them, because `q · scale + bias` carries a `bias · Σx` term that cannot be
recovered from the quantized product. It was handed row-major activations and an all-zero sums
buffer. Every test upstream passed because **every test stopped before the projector**: a
synthetic fixture has no quantized weights, so the comparison was written to end there.

Staged, the model answers *"the national flag of France, three equal vertical bands of blue,
white and red"*, and names a red disc on white correctly.

### The test for it caught nothing, twice

Worth recording because the failure repeated within one hour.

The first version asked that the output be varied and non-zero. **Both defects satisfied it**: a
wrong projection is still a spread of different numbers. Checking against `MLXAffine.dequantize`
fixed that and caught the transpose.

It still could not see the missing sums. The fixture used groups of 16 to fit a 144-wide tower,
and the kernel has a **narrow-group path that cannot use the sums at all** and says so in its own
comment. With groups of 64, as the checkpoint packs them, the deviation without sums is **0.77
against 1.8e-7**.

So a test can be wrong about its numbers, and then wrong about which code path it reaches, and
look identical from the outside both times.

### One claim retracted

"Removing `chunk_sums` changes the real model's answer" was a single sample. **The model is not
deterministic run to run**: two identical commands give differently worded, both correct,
answers. What settles that the sums are required is the kernel's own comment and the 0.77, not
that observation.

### What an image costs

| image | resized | grid | soft tokens | tower |
| --- | --- | --- | ---: | ---: |
| 960x624 | 960x624 | 60x39 | 260 | 5.1 s |
| 1024x1024 | 768x768 | 48x48 | 256 | |
| 320x240 | 912x672 | 57x42 | 266 | |

**The count varies with the shape and a small image is scaled up**, both unlike Qwen, whose budget
is a fixed ceiling. Around 260 tokens against Qwen's 1024, so Gemma is the cheaper of the two to
ask about a picture.

### Also

Bidirectional attention within an image block on the windowed layers, which is Gemma's
`AND(sliding_window, OR(causal, blockwise))`; its global layers stay causal, the one thing it
changed from Gemma 3 here. A block is contiguous and contains the token, so extending the key
range to the block's end is the whole mask.

That change touches the attention every model shares, so the buffer carrying it is now allocated
through a `zeroedScratch` that memsets rather than the ordinary one, whose private storage Metal
does not promise to zero. Read as garbage it would have given every text model a nonsense key
range.

---

## M-073, The vision attention was slow because its loops could not unroll
**2026-08-18, M4, Qwen 3.6 vision tower, real weights**

M-070 left this kernel at 1.8 GMAC/s against 800 for the projections in the same tower, with
three explanations measured and all three wrong. This is the fourth, found by removal rather than
by reasoning.

### Isolation by removal, at 4096 patches

| variant | time | |
| --- | ---: | --- |
| baseline | 22.9 s | |
| without `simd_sum` | 22.6 s | **no effect** |
| without the exponentials | 22.5 s | **no effect** |
| without the value accumulation | 14.8 s | a third of the time |

So it is neither the cross-lane reduction nor the transcendentals, which is what the previous
three attempts assumed between them. It is the per-element loops themselves.

### The cause, and it is a compiler one

`slice`, the number of components a lane owns, was computed from a runtime `headDim`. So the trip
count was unknown at compile time, the loops could not unroll, and every element carried an
`if (i < headDim)` bounds branch. Two such loops run per key, and there are sixteen million
key-query pairs a layer.

Templating the kernel on the head width makes the trip count a constant, unrolls both loops and
deletes the branch. `mlx_affine_gemv_t` is templated on its bit width for exactly this reason;
this kernel was written without that lesson applied.

| patches | before | after | |
| ---: | ---: | ---: | ---: |
| 1024 | 2.6 s | 1.4 s | -46 % |
| 2304 | 7.4 s | 4.0 s | -46 % |
| 4096 | 22.9 s | **9.7 s** | **-58 %** |
| 16384 | 589 s projected | **161 s** | |

Cumulatively with M-070's threadgroup staging, the tower at 4096 patches is 37.2 s to 9.7 s.

### The tests were checking the wrong kernel

The tiny tower the suite runs had a head width of 8, which has no specialization, so all 417
tests exercised the generic fallback and `vision_attention_72`, the one that ships, was untested.
The fixture is now Qwen's own width of 72 and a separate case covers the fallback. Perturbing the
specialized kernel by 5 % fails 8 assertions; before, it failed none.

### What the image budget costs now

| cap | phone photo | tower | text prefill | first token |
| ---: | --- | ---: | ---: | ---: |
| 512 | 836x627 | 2 s | 11 s | 13 s |
| **1024**, shipped | 1182x886 | 9.7 s | 21 s | **31 s** |
| 2048 | 1672x1254 | 37.5 s | 43 s | 82 s |
| 4096 | 2364x1773 | 161 s | 85 s | 246 s |

The budget stays at 1024 and the speedup is taken as speed rather than as resolution. Doubling it
costs two and a half times the wait for an image 1.4x wider on a side, and the reported problem it
would address, confident invented detail, is a 4-bit model's priors more than it is a resolution
limit: 1672 pixels does not read an inscription either. The row above is there so the trade can be
made deliberately rather than inherited.

---

## M-072, The loop and the duplicate are two ends of one axis, and no setting wins both
**2026-08-18, M4, Qwen 3.6 35B-A3B Q4, 12 seeds a configuration**

M-069 changed Qwen's sampling defaults to stop verbatim loops and declared the matter closed. A
user then reported the model still repeating itself, in a different way, and every attempt to
reproduce it failed until the harness itself was checked.

### Six measurement faults before a usable number

Worth listing, because the bugs were all in the instrument and none in the thing measured:

| fault | effect |
| --- | --- |
| two points fitted to two parameters | attention's share read 64 %, actually 99 % (M-070) |
| the sampler seeds with `seed \| 1` | six seeds were four distinct streams |
| the detector matched only numbered lists | the reported failure was in bulleted lists, so "cannot reproduce" |
| one failure measured, another reasoned about | loops and duplicates conflated throughout |
| thinking mode not held constant | M-069's regime never compared against the user's |
| **the harness discarded stderr** | **the reasoning trace lives there, so thinking mode was measured with the thinking thrown away** |

The last one produced a clean, confident, entirely fictitious table showing neither configuration
ever loops. The batch now re-runs a known-bad case first and prints the detector's answer, so a
blind harness announces itself before twelve numbers are read off it.

### What is actually true

Thinking on, where both failures appear, twelve seeds each:

| temperature / top-p | top-k | penalty | duplicate item | verbatim loop | worst run |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.7 / 0.9 (before M-069) | none | 0 | 7/12 | 1/12 | **88** |
| 0.7 / 0.9 | 20 | 1.5 | 9/12 | 1/12 | 18 |
| 1.0 / 0.95 | 20 | 0 | 11/12 | 1/12 | 31 |
| 1.0 / 0.95 (shipped) | 20 | 1.5 | **11/12** | **0/12** | **0** |

Thinking off, sixteen seeds, where there is no reasoning trace to lose: 0/16 duplicates before,
2/16 after, no loops either way.

**Every change that reduces the loops increases the duplication, monotonically.** That is not a
coincidence of this prompt: both knobs push the model away from what it has just written. Pushed
gently it repeats itself word for word; pushed hard it avoids the exact tokens and re-derives the
same idea in different words, which is a list with Strasbourg in it twice.

### What the sample size will and will not support

At twelve seeds **none of the rate differences are significant**: 7/12 against 11/12 is p ≈ 0.09,
and 1/12 against 0/12 is nothing at all. The column that carries real information is the last one,
because it is a magnitude rather than a rate: 88 against 0 is not a statistical claim.

So the defensible statement is narrow. The shipped configuration is the only one measured that
never produced a catastrophic loop, and it is also the one the model's own card specifies. It
costs some duplication, and how much is not resolved at this sample size.

### The judgement, stated as a judgement

An eighty-eight token loop destroys an answer. A city named twice in a list is a blemish on one
that is otherwise fine. Trading the first for the second is worth it, and the defaults stay. But
the user who reported this is worse off on the failure they actually see, which is a real cost and
not one to be argued away: the temperature slider is the other end of the axis and is one move
away.

---

## M-071, Three bugs a user found in an hour, and what they have in common
**2026-08-18, reported against 0.4.0 and 0.4.1**

Not a measurement. Three defects found by using the app, each of which every test and every
benchmark had passed over, recorded because the reason they were missed is the same reason each
time and it is a property of how this project tests rather than of the bugs.

### Emoji arrived as black diamonds

`QwenParser` accumulated a `String` and did `pending += tokenizer.decode([token])`, decoding each
token's bytes on their own. Byte-level BPE splits a character across tokens whenever it has no
merge for it, and every emoji Qwen writes is four bytes, so each fragment decoded alone became
`U+FFFD` and the bytes were gone. A replacement character is not reversible.

**Harmony's and Gemma's parsers have always accumulated bytes** and decoded at a character
boundary; `BPETokenizer.bytes(for:)` exists and is documented "for safe incremental decoding".
Qwen's parser was written later and did not use it. The suite had no test that streamed a
multi-byte character through any parser, so the two correct ones were correct by inheritance and
the third was wrong in silence.

### A picture attached to a text-only model became fifty thousand tokens

Only Qwen reads images. A picture attached while Gemma was loaded fell through to the document
path, which decodes a file as UTF-8 and truncates at 60,000 characters. `String(decoding:as:
UTF8.self)` never fails: it substitutes a replacement character per unreadable byte. So a PNG
became sixty thousand characters of noise, tokenized into about fifty thousand tokens, and the
model was asked about it.

The comment on that branch, written an hour earlier in the same session, described it as
"falls back to being read as a document" as though that were a design. Images are now recognised
as images whatever the loaded model can do with them, and refused out loud; any file that is not
valid UTF-8 is refused the same way.

### The presence penalty never forgot anything

The worst of the three, and the one no test could have caught as the suite is built.

`TokenSampler.reset()` restarts the pseudo-random stream, and is **deliberately never called
between turns**: a regeneration that reused the stream would return the same text, and the
comment saying so predates this by months. M-069 then added the presence penalty's history to
that same sampler and cleared it in that same `reset()`. Nothing calls `resetSampling()` anywhere
in the app or the CLI.

So `emitted` accumulated for the life of the loaded model. By the fifth turn of a conversation
every ordinary word, "the", "is", the subject under discussion, carried a permanent 1.5 penalty,
and each answer pushed the model a little further off its own vocabulary.

**Every measurement missed it because every measurement runs one generation in a fresh process**,
where the history starts empty and the fault cannot occur. It appears only across turns, which is
the only place a user ever is. The random stream belongs to the session and the penalty's history
belongs to one answer; they are now separate calls.

### What the three share

Each sits at a boundary the tests do not cross. The parser suite checks markers and never streams
a character split across tokens. The attachment path has no tests at all. The sampler tests
construct a sampler, draw from it, and discard it, so a lifetime spanning turns is not
representable in them.

This project measures kernels against a double-precision oracle and retracts results for
insufficient sampling, and all three of these went out anyway. The gap is not rigour applied
badly, it is rigour applied to the arithmetic and not to the seams between components, and to
single operations rather than to sessions.

---

## M-070, The vision tower is entirely attention, and the naive kernel makes it unusable
**2026-08-17, M4, 24 GiB, Qwen 3.6 vision tower, BF16, real weights**

First execution of the tower that has been installed and unrun since D-021. It is correct: it
agrees with the double-precision reference. This is what it costs.

| patches | tokens | measured |
| ---: | ---: | ---: |
| 320 | 80 | 1.2 s |
| 1024 | 256 | 2.9 s |
| 2304 | 576 | 11.1 s |
| 4096 | 1024 | 37.2 s |

Fitting `t = a·N + b·N²` over the four points gives **0.070 ms a patch** and **2.19 µs a patch
squared**. The two terms are the two halves of a block: the projections are linear in the patch
count, attention is quadratic.

| patches | linear | quadratic | attention's share |
| ---: | ---: | ---: | ---: |
| 320 | 0.0 s | 0.2 s | 91 % |
| 4096 | 0.3 s | 36.7 s | **99 %** |
| 16384 | 1.1 s | 587.8 s | 100 % |

**Attention is not part of the cost, it is the cost.** Two points would have fitted two
parameters exactly and told me nothing; four make the residual meaningful, and an earlier
two-point estimate put attention at 64 % rather than 99 %.

### And it is not bandwidth, it is the kernel

The kernel gives one threadgroup to each (head, query) and splits the keys across its eight
simdgroups. That is a wide launch, tens of thousands of threadgroups, so the M-068 defect is not
this one.

At 4096 patches the arithmetic is `2 · 16 heads · 72 · N²` = 77 GFLOP, done in 36.7 s: **2.1
GFLOP/s**, against a machine that does thousands. The traffic, every threadgroup reading its
head's whole key and value set, is 154 GB, which at 90 GB/s would be 1.7 s. So it is neither
compute-bound nor bandwidth-bound: it is bound by doing one `simd_sum` per key per simdgroup,
33 million of them, each a reduction whose latency nothing hides.

### Staging the keys is worth 42 %, and three follow-ups were worth nothing

The first change works. A threadgroup now owns **eight queries, one to a simdgroup**, and pulls
the keys into threadgroup memory a tile at a time so the same bytes serve eight queries instead
of one. Device traffic falls from 154 GB to 19 GB.

| patches | before | after | |
| ---: | ---: | ---: | ---: |
| 1024 | 2.9 s | 2.0 s | -31 % |
| 2304 | 11.1 s | 7.8 s | -30 % |
| 4096 | 37.2 s | 22.9 s | **-38 %** |

**Eight times less traffic bought 1.6x, so traffic was not the binding constraint.** Three
further attempts, each aimed at a specific hypothesis, each measured, all rejected:

| change | hypothesis | 4096 patches |
| --- | --- | ---: |
| keys staged in threadgroup memory | device traffic | **22.9 s**, kept |
| query held in registers | 295k redundant device loads a query | 22.9 s |
| key loop unrolled four ways | a 4096-long chain of high-latency reductions | 26.1 s |

The query is read inside the key loop, which is 72 device loads a key for a vector that never
changes, and hoisting it into registers changed nothing: the compiler was already doing it.
Unrolling gave the scheduler four independent reductions to overlap and made it slower.

### Where the cost actually is, isolated rather than fitted

Removing the attention dispatch entirely, one variable, same image:

| | 4096 patches |
| --- | ---: |
| whole tower | 24.4 s |
| attention removed | **2.8 s** |

So attention is 89 %, now measured rather than inferred from a curve fit. And the comparison that
matters is inside the same tower: those 2.8 s of projections are 2.23 TMAC, **800 GMAC/s**, while
attention's 38.7 GMAC take 21.6 s, **1.8 GMAC/s**. A 440x gap between two kernels on the same
hardware in the same command buffers. Neither the machine nor the algorithm explains it, and
neither do the three hypotheses above.

What has not been tried is the thing the reference implementations actually use: `simdgroup_float8x8`
matrix operations for both products. `headDim` is 72, which is nine of them exactly. That is the
next attempt, and on this evidence it should be treated as an attempt rather than as the answer.

### What this does to the image budget

M-069's cap of 4096 tokens an image was chosen against text prefill speed alone, **before the
tower had ever been run**, and the tower was not in that arithmetic at all. At 4096 tokens the
tower alone projects to ten minutes, which is not a slow feature but an unusable one.

Until the kernel is rewritten the budget is 1024 tokens, where the tower is 37 s. That is a
placeholder standing on this measurement, not a considered ceiling; the rewrite is what decides
the real one.

---

## M-069, The model was not broken, the sampler was missing the parameter that stops loops
**2026-08-17, M4, 24 GiB, Qwen 3.6 35B-A3B Q4**

Reported as "it seems dumber than what I would expect": three long answers from the app, each
degenerating into repetition. One listed Bordeaux twice and Lyon three times as separate
candidates; one repeated `**Lyon** has strong historical, economic, and cultural weight.` twelve
times verbatim.

### First, it is not the attention split

M-068 had shipped a new attention kernel hours earlier, which made it the obvious suspect and the
first thing to eliminate. 800 tokens, greedy, with and without the split, on the real model:
**byte-identical output**, with the split active for the majority of them. No path in the codebase
uses `MTLDispatchType.concurrent`, so the split-then-merge ordering holds. Cleared.

It is also not the app's conversation reuse: the loop reproduces in the CLI, which does a fresh
prefill and never rewinds.

### A retracted comparison, and why it was worth retracting

The next step compared the app's defaults (`temperature 0.7, top_p 0.9`) against the model's own
`generation_config.json` (`temperature 1.0, top_k 20, top_p 0.95`). The first looped, the second
did not, and that looked like the answer.

**It was one draw against one draw.** `Sampling.seed` is hard-coded at `0x5EED1234` and nothing
overrode it, so every run at a given setting produced the same text. Four seeds later, neither
setting looped, and the comparison meant nothing. Adding `--seed` was the prerequisite for
measuring anything here at all.

A second trap surfaced immediately: the sampler seeds itself with `seed | 1`, so consecutive
seeds are the same stream. Six seeds turned out to be four.

### The rate, once it could be measured

Four distinct streams, 700 tokens, longest run of one repeated word:

| setting | 997 | 999 | 7 | 9 |
| --- | ---: | ---: | ---: | ---: |
| `0.7 / 0.9` (the app's default) | **88** | **4** | 0 | 0 |
| `1.0 / 0.95` (the model's own) | 0 | 0 | 0 | 0 |
| `1.0 / 1.0` | 0 | 0 | 0 | 0 |

Half the streams degrade at the app's settings. Temperature **below** 1.0 sharpens the
distribution rather than flattening it, and that is the direction that walks a model into a
repetition attractor.

### Which part of the fix does the work, which is not the part expected

| | 997 | 999 | 7 | 9 |
| --- | ---: | ---: | ---: | ---: |
| the app's defaults, as shipped | 88 | 4 | 0 | 0 |
| + `top_k = 20` | **88** | **4** | 0 | 0 |
| + `presence_penalty = 1.5` | **0** | **0** | 0 | 0 |
| Qwen's published recipe, the new default | **0** | **0** | 0 | 0 |

**Top-k 20 changes nothing.** It is what the model publishes and it is right to implement, but it
is not a loop control: once the distribution has collapsed onto one token, keeping the twenty most
probable keeps that token.

> **Corrected on 2026-08-18.** The line that stood here, "the presence penalty is the only thing
> that can break a loop and it fixes all of it", was drawn from four seeds and a binary outcome,
> and it is wrong twice over. At twelve seeds the penalty alone still loops, and the two changes
> both contribute rather than one carrying it. Worse, the fix has a cost this table could not see
> because it measured one failure. See M-072.

### What was actually wrong, and it was three things at once

`TokenSampler` implemented temperature and top-p. **There was no top-k and no repetition,
presence or frequency penalty anywhere in the codebase.** Qwen asks for two of the three.

The defaults were also inherited rather than read. `Sampling` documented its 1.0 / 1.0 as
OpenAI's recommendation for GPT-OSS and kept it "rather than imposing habits formed elsewhere",
which is the right instinct applied to only one model; the app then layered 0.7 / 0.9 on top,
chosen because GPT-OSS at 1.0 on a short prompt can wander into another language. Three different
answers, none of them per model, and every model after the first got the first one's.

Each checkpoint publishes its own recipe and it now lives in `ModelDescriptor.samplingDefaults`:

| model | temperature | top-p | top-k | presence penalty |
| --- | ---: | ---: | ---: | ---: |
| Qwen 3.6 35B-A3B | 1.0 | 0.95 | 20 | **1.5** |
| Gemma 4 26B-A4B | 1.0 | 0.95 | 64 | 0 |
| GPT-OSS 20B / 120B | 1.0 | 1.0 | none | 0 |

GPT-OSS's row is not a fallback: its `generation_config.json` carries no sampling fields at all,
which is a statement that the raw distribution is what OpenAI wants.

### Two things the tests caught that review did not

`samplingDefaults` was first added only as a protocol **extension**. A default that exists solely
in an extension is statically dispatched, so every call through `any ModelDescriptor` would have
taken the fallback and no model's own recipe would ever have been read, while compiling cleanly
and returning plausible numbers. Declaring it in the protocol is the fix; removing that
declaration again fails 7 assertions.

The penalty's own unit test was asserted wrongly first, expecting `0, 1, 2, 3` from a penalty of
1.5 over logits one apart. A presence penalty is **flat**: token 0 drops to -1.5 once and stays
there, so it legitimately wins again at the third draw and the true sequence is `0, 1, 0, 0`. A
cumulative penalty is a *frequency* penalty, a different parameter that none of these models asks
for. Both behaviours are now pinned.

### Order of operations

Penalty, then top-k, then top-p, which is HuggingFace's order and therefore the one the published
recipes describe. Top-p is relative to the mass surviving top-k, not to the vocabulary. Applying
the penalty after truncation would leave a looping token at the top of the candidate set and
achieve nothing, which is its own test.

---

## M-068, Decode attention was 12x off because it launched 16 threadgroups, and 8x off again for a different reason
**2026-08-16, M4, 24 GiB, 4-bit builds**

M-067 ended on the first identified kernel inefficiency with a large measured cost: at 21k tokens
Qwen's ten unbounded attention layers add 128 ms a token, and `attention_decode` was running about
twelve times off the rate the weight projections achieve. This is the follow-up, and it finds two
separate causes stacked on each other.

### The launch was 16 threadgroups wide, whatever the conversation

`attention_decode` dispatches **one threadgroup a query head**: sixteen for Qwen, on a ten-core
GPU, at every context length. Split-K existed inside the kernel but only across the eight
simdgroups of that one threadgroup. This is the same defect M-061 found in the router, a launch
too narrow to fill the machine, and it is the whole of the first factor.

The fix is proper flash-decoding: the grid becomes `(head, chunk)`, each threadgroup runs the
online softmax over its own slice of the keys and writes a partial `(max, denominator,
accumulator)`, and a second kernel merges them.

Paired and interleaved inside one process, order flipped every pair, GPU-busy time, median of
five pairs, one dispatch = one layer:

| keys | Qwen (16q, 2kv, 256) | | Gemma global (16q, 2kv, 512) | | GPT-OSS (64q, 8kv, 64) | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| | before | change | before | change | before | change |
| 512 | 148 µs | **+24 %** | 298 µs | **+29 %** | 120 µs | +2 % |
| 1024 | 307 µs | **+36 %** | 750 µs | **+45 %** | 240 µs | +9 % |
| 2048 | 756 µs | **+47 %** | 1883 µs | **+50 %** | 476 µs | +13 % |
| 4096 | 1874 µs | **+51 %** | 3779 µs | **+43 %** | 1079 µs | +22 % |
| 8192 | 3810 µs | **+44 %** | 7544 µs | **+40 %** | 2307 µs | +26 % |
| 16384 | 7619 µs | **+41 %** | 15065 µs | **+38 %** | 4983 µs | +24 % |
| 21504 | 10009 µs | **+39 %** | 19870 µs | **+37 %** | 7418 µs | **+27 %** |

### End to end, which is the number that matters

The kernel is a fraction of a token, so the isolated 39 % is an upper bound on what a user sees.
Measured on the real model, one 21000-token prefill shared by both arms so they interleave over
the same context, order flipped every round, 4 tokens a sample:

| round | position | one threadgroup a head | keys split across eight | change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 21016 | 5.65 tok/s | 8.13 | +44.0 % |
| 2 | 21024 | 6.23 | 8.26 | +32.7 % |
| 3 | 21032 | 6.38 | 9.27 | +45.2 % |
| 4 | 21040 | 6.44 | 9.18 | +42.7 % |
| 5 | 21048 | 6.58 | 9.13 | +38.8 % |
| 6 | 21056 | 6.52 | 9.40 | +44.1 % |
| **median** | | **6.41 tok/s** | **9.16** | **+42.9 %** |

The other two, at 8000 tokens because their prefills are cheaper, same protocol:

| model | before | after | change |
| --- | ---: | ---: | ---: |
| Qwen 3.6 35B-A3B Q4, 21000 tokens | 6.41 tok/s | 9.16 | **+42.9 %** |
| the same, replicated at 10 rounds of 8 | 6.48 | 9.21 | **+42.1 %** |
| Gemma 4 26B-A4B Q4, 8000 tokens | 9.13 | 11.45 | **+25.3 %** |
| GPT-OSS 20B, 8000 tokens | 13.97 | 15.21 | **+8.8 %** |

The ordering is the one the layer counts predict. Qwen has ten unbounded attention layers and
nothing to bound them; Gemma has five unbounded and 25 held at 1024 keys, which is still above the
split's threshold so they gain too; GPT-OSS holds half its layers at 128 keys, below the threshold,
so only twelve layers change and its rounds are the noisiest of the three (+4 % to +18 %).

Every round agrees on the sign and roughly on the size, and the first round is the one that
differs, in the direction cold hardware would give. These are not comparable with M-067's absolute
figures, which ran a different slot policy; the comparison here is within the run, which is the
only comparison this project trusts.

Short conversations are not hurt. Below 512 keys the split is not chosen at all and the dispatch is
byte-for-byte the one that shipped; at 1400 tokens, where it is chosen, Qwen reads **14.76 to
15.62 tok/s, +5.8 %**, with nine of ten rounds positive.

That last figure took two attempts and the first one is the caveat worth keeping. At four tokens a
sample the same measurement returned **-12.8 %**, from rounds that ran +8, -17, +2, +15, -10, +18:
a token is 80 ms at short context, four of them is a third of a second, and the expert reads swing
more than that. Eight tokens a sample and ten rounds put every round but one on the same side. A
median over samples that are individually noise is still noise, and this project has retracted four
results for less.

Putting the two matched runs together, Qwen's decay from 1.4k to 21k is **56 % without the split
and 41 % with it**. M-067 measured 48 % under a different slot policy and a real prompt, so that
number and these are not the same experiment; the 56 to 41 comparison is within one protocol and
is the one to quote.

### Eight chunks, and the rule that divided by the head count was wrong

The first version aimed at a fixed 256 threadgroups and therefore divided by `qHeads`, reasoning
that a model with many heads already fills the machine. Swept properly, 2 through 32 chunks
against all three shipped attention shapes, that reasoning is wrong exactly where it bites:
GPT-OSS has 64 query heads, the rule gave it 4 chunks, and it is **17 % faster at 21k with 16**.

The measured surface is flat and its broad floor is at **8 chunks for every shape**, within 7 % of
each shape's own optimum everywhere. So the head count came out of the rule entirely. This is the
third time a plausible mechanism has been contradicted by the sweep that was supposed to confirm
it (M-063, M-055), and the pattern is always the same: the theory names a resource, the
measurement does not care.

### The remaining 12x is not the kernel at all, it is grouped-query attention

The GB/s column looked terrible after the fix too, 7 GB/s of key/value against a machine that
reads at 90. That number counts each key **once**. Every one of the eight query heads sharing a
key/value head reads the same bytes, so the kernel's actual load traffic is eight times larger.

Decisive test, same bench with `kvHeads` raised to `qHeads` so nothing is shared:

| | unique bytes read | time at 21504 keys | unique GB/s |
| --- | ---: | ---: | ---: |
| 16 q heads over 2 kv heads (shipped) | 44 MB | 3757 µs | 5.9 |
| 16 q heads over 16 kv heads | 352 MB | 3637 µs | **48.4** |

**Eight times the bytes in the same time.** Counting the redundant reads, the split kernel runs at
56 to 69 GB/s against ~90 measured, so it is now within 1.5x of the machine and the launch shape
is no longer what limits it.

What limits it is that a decode step reads each key/value eight times. Removing that means one
threadgroup serving every query head that shares a key/value head, holding K and V in registers
and computing all eight dot products against them. That is worth up to another 8x on this kernel
and it is the largest remaining identified inefficiency in the codebase. It is not done here:
the register budget makes it a specialized kernel per head width, which is a real piece of work
rather than a parameter change.

### Correctness

The suite was green through the first version of the split kernel while testing none of it: the
kernel harness dispatches `attention_decode` by name and never went through
`ForwardEncoder.attention`, so it could not see which kernel production had chosen. That is the
same gap the harness already carried a comment about, one layer up. Five tests were added against
the production encoder, and falsified:

| injected defect | checks failed |
| --- | ---: |
| the sink counted once a chunk instead of once | 118 |
| the merge drops the per-chunk rescale | 118 |
| an empty chunk seeded with -infinity | **0** |

The third one failing nothing is the useful result: with at least 128 keys a chunk, an empty
chunk is arithmetically unreachable, so the defensive seeding is defence and not a tested path.
That is now a test of the invariant rather than a claim in a comment.

---

## M-067, Long context: Qwen is the fastest model short and the slowest long
**2026-08-15, M4, 24 GiB, 8 slots, 32k context allocated, 4-bit builds**

Never measured before on any model but Gemma. The prediction going in was that Qwen would hold up
best, because three of its four layers are a recurrence with a fixed state and no key/value cache
at all. **It holds up worst.**

| model | ~1.4k | ~5.4k | ~10.6k | ~21k | change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.6 35B-A3B Q4 | **7.20** | 6.95 | 5.82 | **3.74** | **-48 %** |
| Gemma 4 26B-A4B Q4 | 6.09 | 6.59 | 6.18 | 4.38 | -28 % |
| GPT-OSS 20B | 7.61 | 7.21 | 6.29 | **5.52** | **-27 %** |

Qwen is the fastest of the three at short context and the slowest at long. The second prediction
was wrong too: GPT-OSS, which has the most unbounded layers, decays **least**.

### What decides it is the sliding window, not the recurrence

| model | layers scanning the whole history | the rest |
| --- | --- | --- |
| Qwen | **10 of 40, unbounded** | 30 recurrent, fixed state |
| Gemma | 5 of 30 | 25 bounded at 1024 keys |
| GPT-OSS | 12 of 24 | 12 bounded at **128** keys |

`sliding_window` is **absent from Qwen's config**: every one of its ten attention layers reads
the entire history every token. Gemma bounds 25 layers of 30 and GPT-OSS bounds half of its at a
very tight 128.

So the recurrence buys **memory and nothing else**. The fixed 63 MB state means the model does
not grow with the conversation, and the ten attention layers still scan all of it. Saying Qwen is
"structurally best at long context", which this file nearly did, confuses the two.

In added milliseconds a token, 1.4k to 21k: **Qwen +128 ms**, Gemma +64, GPT-OSS +50.

### The kernel that does it, and it is 12x off

At 21k, Qwen's ten attention layers read 10 x 21000 x 512 x 2 x 2 = **430 MB of key/value a
token**, against 1619 MB of weights. At the ~40 GB/s the weight GEMVs achieve that would be
10.8 ms. The measured cost of the context is **128 ms**.

`attention_decode` is running about **12x off** the rate the rest of the model gets. The
standalone bench says the same thing from the other side: 486 µs for 16 heads over 1024 keys is
about 4 GB/s.

**This is the first identified kernel inefficiency with a large measured cost**, after a session
of finding none. Unlike the expert GEMVs, which are at the machine's limit, this one is nowhere
near it.

### Caveat on the numbers

Each decode figure is 8 generated tokens, 24 to 32 for GPT-OSS, because the prompt asks for one
sentence. Gemma reads 6.09, 6.59, 6.18 across the first three lengths, so there is about
±0.5 tok/s of noise and the small differences below 10k mean nothing. The drops at 21k are far
outside it. Prefill degrades on the same curve and more steeply: Qwen 46 to 23 tokens/s, Gemma 36
to 21, GPT-OSS 65 to 29.

---

## M-066, Decode's expert reads are real I/O, and two attempts to remove them failed
**2026-08-14, M4, 24 GiB, Qwen 3.6 35B-A3B Q4, 300 tokens, 4k context**

M-065 left decode's gap unexplained: 1619 MB of weights a token, which at the machine's 88 GB/s
would be 54 tok/s, against 12 measured, with the kernels already at bandwidth and the dispatches
costing 1.5 ms. The remaining suspect was `expert I/O`, 25 to 33 ms of an 80 ms token.

### Slots raise the hit rate and do not raise throughput

Order alternated, three pairs:

| slots | cache hits | expert I/O | decode |
| ---: | ---: | ---: | ---: |
| 8 | 68 % | 30.5 ms | 12.35 tok/s |
| 64 | **94 %** | 25.6 ms | 12.50 tok/s |

Hits go from 68 % to 94 %, the I/O bucket falls 5 ms, and throughput moves **0.15 tok/s**. This
is M-055 again from a different angle, and this time with the hit rate visible: the misses are
genuinely cheaper than they look, because most of them are served by the OS file cache rather
than the SSD.

### `concurrentPerform` was not the overhead, and assuming it was cost 10 %

25 ms a token at a 94 % hit rate looked impossible for reads that mostly hit, so the suspicion
fell on `load`, which sends every expert through `DispatchQueue.concurrentPerform`: eight
thread-pool handoffs to do eight dictionary lookups, forty times a token.

Filtering to the actually-missing experts first, and pinning the rest serially, is **9.6 % slower
and lost all six pairs**: 12.09 tok/s against 10.93.

The filter added a residency check per expert, each taking the cache's lock, and then a second
serial pass to pin, taking it again. **The lock traffic doubled.** `concurrentPerform` was not
the cost; the change that was supposed to remove overhead added more of it than it saved.

Reverted.

### What the two results leave

The I/O bucket is real reading, not bookkeeping: at 68 % hits a token misses about 100 experts
and moves 177 MB. But raising the hit rate to 94 % does not pay, which means the bucket is
substantially overlapped with GPU work already, or the misses it removes were the cheap ones.

**Nothing further should be attempted here without a measurement that separates a hit's cost
from a miss's.** Three sessions have now guessed at this bucket and been wrong each time.

---

## M-065, Decode's dispatches are not the cost, and the GEMV is already at bandwidth
**2026-08-14, M4, 24 GiB, Qwen 3.6 35B-A3B Q4, 8 slots, 4k context**

M-059 counted 2491 dispatches a token and named the routed experts, about 1600 of them, as the
target. This is what happened when that was tested.

### The dispatch widths, which M-061 says are the number to watch

| kernel | a token | threadgroups |
| --- | ---: | ---: |
| `mlx_affine_gemv_4` | 1236 | 187 |
| `qwen_silu_multiply` | 350 | **1** |
| `write_expert_scaled` | 311 | **2** |
| `add_inplace` | 117 | **2** |
| `rms_norm` | 79 | **1** |

About **900 dispatches a token at one or two threadgroups**, exactly the shape that cost prefill
30 %. Apple's guidance agrees: batch small work into one kernel, because a launch stalls the GPU.

### Batching them changed nothing

The expert path was restructured to run phase by phase rather than expert by expert: all eight
gates, all eight ups, **one** activation over the whole set, all eight downs, **one** scaling.
`qwen_silu_multiply` went from 350 dispatches a token to 78 and `write_expert_scaled` from 311 to
39, a total of 2491 to 1946.

Six pairs, warm, **with the order alternated so position could not bias it**: 11.69 tok/s against
11.87. Nothing. And the binary that ran *second* in a pair usually won, whichever it was.

### Nor does consolidating the expert GEMVs

Eight separate `[512 x 2048]` dispatches against one `[4096 x 2048]`, the same arithmetic and the
same bytes: **0.257 ms against 0.262 ms**. Consolidating the eight is worth **minus two percent**.

### Why, and the number that was already in the repository

`hydra bench-gemv` has measured this all along and was not consulted before the session spent a
day on dispatch counts:

**A dispatch costs 0.6 microseconds on this machine.** A command buffer costs 0.9. At 2491
dispatches a token that is 1.5 ms of an 83 ms token, under two percent. Apple's published figure
of "as much as 10 microseconds" is an upper bound for a different situation, and taking it as the
local cost is what made this look promising.

So M-061's router win was **not** launch overhead. It was 62,400 one-threadgroup dispatches in a
serial chain with nothing to overlap them, which is underutilization. In decode the narrow
kernels sit between wide GEMVs that fill the machine, and the GPU covers them.

### And the same bench says the GEMV is already at the ceiling

| shape | GB/s | share of the machine's 88 GB/s |
| --- | ---: | ---: |
| `q_proj` 4096 x 2816 | 99 | 113 % |
| head 262144 x 2816 | 94 | 107 % |
| `expert.gate` 704 x 2816 | 87 | 100 % |
| **`expert.down` 2816 x 704** | **45** | **52 %** |

Over 100 % is cache. These kernels are not slow; they are streaming at the machine's limit.

### The one real inefficiency, and it is narrow matrices

The kernel strides `uint4` chunks across a 32-lane simdgroup, so a row needs 32 chunks, meaning
1024 columns at 4 bits, to occupy the simdgroup:

| matrix | columns | chunks a row | simdgroup busy |
| --- | ---: | ---: | ---: |
| Qwen `expert.gate` / `up` | 2048 | 64 | 100 % |
| Gemma `expert.down` | 704 | 22 | 69 % |
| **Qwen `expert.down`** | **512** | **16** | **50 %** |

Qwen's `down` projection leaves **half the simdgroup idle**, and it is a third of the expert
bytes. That is the first identified inefficiency in decode that is neither dispatch count nor
bandwidth, and it is not yet fixed.

### The byte budget, for whatever comes next

| | MB a token | share |
| --- | ---: | ---: |
| linear-attention projections, 30 layers | 568 | 35 % |
| routed experts, 8 of 256, 40 layers | 566 | 35 % |
| LM head | 286 | 18 % |
| full-attention projections, 10 layers | 106 | 7 % |
| shared expert, 40 layers | 71 | 4 % |
| **total** | **1619** | |

At the machine's 88 GB/s that is 18.4 ms a token, or **54 tok/s**. Decoding runs at 12. The gap
is not the kernels and not the launches, so it is the expert reads and the time the GPU spends
idle waiting for them, which is where the next measurement belongs.

---

## M-064, Prefill is at a plateau, and the two remaining costs trade against each other
**2026-08-14, M4, 24 GiB, Qwen 3.6 35B-A3B Q4, 1560-token prompt**

After M-061 and M-062, prefill is **34.5 s with GPU busy 24.6 s**. Four candidates were measured
and none of them moves it.

| candidate | result |
| --- | --- |
| 24 expert slots instead of 8 | 34.2 s to 32.9 s, for 3x the cache memory (553 MiB to 1.66 GiB) |
| chunk 1024 instead of 512 | 34.6 s to 34.9 s |
| tile `RB 2, TB 16` instead of `4 x 8` | 34.6 s to 34.1 s, **GPU busy identical** |
| deeper prefetch | not built: needs a third of the slots a batch, so batches of 2 |

### The two costs trade

Chunk 1024 halves the expert I/O wait, 7.17 s to 3.52, and **raises GPU busy by 5 s**, 24.6 to
29.6. The activation tile is re-read `rows / RB` times by the batched projection, and at 512
tokens it is 4 MiB and stays in cache while at 1024 it is 8 MiB and does not. Buying back the
I/O wait costs more GPU than it saves.

512 is not a tuned optimum, it is where the two curves cross.

### An isolated kernel time is not a production budget

`bench-delta` times one linear layer's kernels alone and reports **107 ms of projections against
20 ms of recurrence**, which over 30 layers and 3 chunks would be about 9.8 s of the 24.6 s the
GPU is busy. A tile measured **1.9x faster in that bench**, 60.8 ms against 113.3, changed GPU
busy by nothing at all: 24.7 s against 25.0.

So the bench overstates. A kernel run alone pays its own ramp-up and drain; the same kernel in a
stream of hundreds has both hidden by its neighbours. **Per-kernel timings do not sum to a
production profile**, and this file has now been wrong about that in both directions: M-040
warned that an aggregate hides the kernels, and this is the converse.

What survived from the bench is the *ordering*, which is worth something: the recurrence is not
the cost, the projections are. What did not survive is the size.

### Where that leaves prefill

The floor for this architecture is around 34 s, at 71 % GPU busy. Below it needs less GPU work
rather than better scheduling, which means the projections themselves, and the tile is not the
lever. Nothing further was attempted, because every remaining idea is in the class this session
has been wrong about five times.

---

## M-063, The GEMM tile does not matter, and three measurements said it did
**2026-08-14, M4, 24 GiB, Qwen 3.6 35B-A3B Q4 and Gemma 4 26B-A4B Q4**

After M-062, prefill's remaining GPU cost is the projections. Benchmarked alone at Qwen's shape
and chunk, one linear layer is **107 ms of projections against 20 ms of recurrence**:

| | ms a layer, 512 tokens |
| --- | ---: |
| `in_proj_qkv`, 8192 x 2048 | 55.1 |
| `out_proj`, 2048 x 4096 | 28.2 |
| `in_proj_z`, 4096 x 2048 | 21.9 |
| the delta rule | 19.1 |
| `in_proj_a` and `_b`, 32 x 2048 | 2.2 |
| staging, conv, gated norm | 1.8 |

M-045 tuned the tile to `RB = 4, TB = 8` by sweeping at **128 tokens on Gemma's narrower
matrices**. Qwen runs 512 tokens against an 8192-row projection, so the sweep was worth redoing.

**It was worth redoing three times, and only the third was measuring anything.**

### Attempt one: 3.6x, from a kernel reading out of bounds

Changing `kBatchTile` in the shader reported `RB = 2, TB = 16` at 30.5 ms against 110.4. The tile
is **two constants in two languages**: `ForwardEncoder.batchTile` sizes the transposed activation
buffer, and it was still 8. The kernel read 16 tokens at a time from a buffer padded for 8, past
the end of every column. The 3.6x was undefined behaviour.

`MLXAffineKernelTests`, which compares the batched projection against the per-token one **bit for
bit**, failed immediately once both constants moved. That test is the only reason this was caught
before it reached a measurement anyone believed.

### Attempt two: 2x slower, from interleaving across two models

With both constants moved, alternating 4 x 8 and 2 x 16 gave Qwen 13.9 s against 29.0 and Gemma
23.7 against 42.6. Clear, consistent over three pairs, and wrong.

The loop ran Qwen, Qwen, Gemma, Gemma per iteration. **The two models evict each other's pages**,
so the arm that ran first in each iteration met a different cache than the arm that ran second,
and the position in the loop, not the tile, decided the result. The same 4 x 8 binary read
**13.8 s in that loop and 35.4 s in a sweep**, a factor of 2.5 on identical code.

### Attempt three: no difference

Alternating the two tiles on **one model only**, four pairs:

| | 1 | 2 | 3 | 4 | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| RB 4, TB 8 | 34.6 | 34.4 | 33.8 | 34.1 | **34.2 s** |
| RB 2, TB 16 | 34.4 | 34.0 | 33.7 | 33.9 | **34.0 s** |

**0.2 s.** The tile does not matter end to end at these shapes, and 4 x 8 stays because it is the
tested, committed value.

### What this costs and what it teaches

Interleaving is not sufficient. It removes drift that is *independent* of the arms, and does
nothing about **arms that interact through shared state**. Two models sharing a page cache
interact; so would two configurations sharing anything else warmed by use.

The protocol that survived all three attempts: **one model, one variable, alternating, and read
the column down**. A byte count beside the time is worth more than another repetition, and here
it was flat at 39.92 GiB throughout, which by itself said the tile was not changing the work.

---

## M-062, Reading the next batch while the GPU runs this one: another 18 %
**2026-08-14, M4, 24 GiB, 1560/1579-token prompts, 8 slots, 8k context**

After M-061 the buckets moved again. Qwen's prefill was 41.9 s with **GPU busy 59 %**, and
`expert I/O` was 14.7 s of it: the CPU blocked in `pread` with the GPU holding nothing.

The loop was: load a batch, encode it, commit, **wait**, release, load the next. The read and the
execution never overlapped although they need nothing from each other.

Now the read for batch N+1 is issued between committing N and waiting on it. Two things had to
change to allow it:

- **Half the slots a batch**, so two batches are resident at once. `load`'s parallel `pread`
  issues four at a time instead of eight, and M-058 measured that width to make no difference
  on this machine.
- **A per-expert release.** `release(layer:)` unpins everything, which would unpin the batch the
  prefetch had just filled and let the batch after it evict a slot the GPU had not yet read.
  `release(layer:experts:)` unpins the finished batch alone.

| | pair 1 | 2 | 3 | mean |
| --- | ---: | ---: | ---: | ---: |
| Qwen, blocking | 42.0 | 41.4 | 41.7 | **41.7 s** |
| Qwen, overlapped | 33.9 | 34.0 | 34.1 | **34.0 s** |
| Gemma, blocking | 54.0 | 53.4 | 53.5 | **53.6 s** |
| Gemma, overlapped | 43.5 | 43.4 | 43.4 | **43.4 s** |

**Qwen -18.5 %, Gemma -19.0 %**, every pair, spread under 0.7 s. `expert I/O` fell from 14.7 s to
7.2 and GPU busy rose from 59 % to 71 %.

### The session, end to end

| | before | after | |
| --- | ---: | ---: | ---: |
| Qwen 3.6 35B-A3B Q4 | 59.7 s | **34.0 s** | **-43 %** |
| Gemma 4 26B-A4B Q4 | 61.5 s | **43.4 s** | **-29 %** |

Two changes, both structural, neither touching a kernel's arithmetic: put the token on the grid
where a dispatch had one threadgroup, and stop waiting for a read that nothing depends on yet.

### What is left in prefill

Qwen at 34 s: GPU busy 24.4 s, so 10 s of CPU remains, of which `expert I/O` is 7.2. The reads
are now hidden behind GPU work only to the extent the GPU has work; when the batch is small the
read is longer than the execution and the wait reappears. Prefetching **two** batches ahead needs
a third of the slots each and is the obvious next step, with the same caveat M-055 raises: the
slots cost memory and this is the first thing that has made them buy anything.

---

## M-061, One dispatch a token for the router cost 30 % of Qwen's time to first token
**2026-08-14, M4, 24 GiB, 1560-token prompt, 8 slots, 8k context**

M-060 attributed prefill's 60 s to three buckets and found the token mixer, not the experts,
carried 36 s of it. Splitting that bucket further, with the phase committed separately so the GPU
time could be read off each half:

| | GPU seconds |
| --- | ---: |
| the token mixer | 16.9 s |
| **the router and the shared branch** | **19.4 s** |

The recurrence, benchmarked alone at prefill's shape (`hydra bench-delta`), is 17.7 ms a layer a
chunk, 94 % of a recurrent layer's kernels and **2.3 s over the whole prompt**. So the mixer's 17 s
is projections, and the router's 19.4 s was the surprise.

`router_topk` dispatches **one threadgroup**. Prefill called it once a token a layer: **62,400
dispatches**, each a point where the GPU has a single threadgroup of work in flight. The batched
kernel, one threadgroup a token, already existed for GPT-OSS and this path had never used it.

**The router bucket went from 19.4 s to 1.2 s.**

### Paired

| | pair 1 | 2 | 3 | mean |
| --- | ---: | ---: | ---: | ---: |
| Qwen, per token | 60.2 | 59.7 | 59.2 | **59.7 s** |
| Qwen, batched | 41.4 | 41.4 | 41.7 | **41.5 s** |
| Gemma, per token | 61.5 | 61.6 | 61.4 | **61.5 s** |
| Gemma, batched | 53.1 | 53.3 | 53.6 | **53.3 s** |

**Qwen -30.5 %, Gemma -13.3 %**, every pair, spread under 1 s. Gemma gains less: 128 experts
against 256 makes each top-k cheaper, and it has 30 layers to Qwen's 40.

Gemma's result is bit-identical, which its own test asserts: "Staged prefill matches
token-by-token decoding exactly" compares the staged path against sequential decoding without a
tolerance, and the batched kernel is the single-token one with the token on the grid.

### Why this one worked when the other four did not

M-060 removed 950,000 dispatches and changed nothing. This removed 62,400 and took a third off the
prompt. The difference is not the count, it is **what the GPU can do while the dispatch runs**.
The 950,000 were `copy_buffer` over 2048 elements, wide enough to fill the machine and to
pipeline behind each other. A one-threadgroup dispatch cannot be filled by anything, and 62,400
of them in sequence is 62,400 opportunities for the GPU to be almost idle.

**The number to watch is not dispatches, it is threadgroups a dispatch.** A grep for dispatches
that issue one threadgroup is a better optimization list than a profile sorted by count, and
nothing in this project was looking at it.

---

## M-060, Prefill issued 1.18 million dispatches; removing 950,000 of them changed nothing
**2026-08-14, M4, 24 GiB, Qwen 3.6 35B-A3B Q4, 1560-token prompt, 8 slots, 8k context**

Prefill had no instrumentation at all, which made it the one part of the system where the wait a
user actually notices was unaccounted for. Counting:

**1,176,851 dispatches for 1560 tokens, 754 a token.** Two kernels were 85 % of them:

| kernel | count |
| --- | ---: |
| `copy_buffer` | 499,361 |
| `write_expert_scaled` | 499,200 |
| `mlx_affine_gemm_4` | 73,906 |
| `router_topk` | 62,400 |

Both are the grouped expert path gathering its members' rows and scattering the results, **one
dispatch a member**, 8 KiB of work behind each launch. `gather_rows` and `scatter_expert_scaled`
do each in one dispatch for the whole group.

**1,176,851 to 226,895, an 81 % cut. Prefill went from 61.3 s to 60.6 s.**

That is inside the run-to-run spread, and GPU busy did not move either, 72 % to 71 %. Nine
hundred and fifty thousand dispatches were worth about one percent.

The dispatches were nearly free because they are encoded into shared command buffers and the GPU
pipelines them; the cost of a launch is not the launch. This is the fourth idea in a row that
looked structural and measured empty, after the expert slots (M-055), the mapped reads (M-058),
and the merged command buffers whose throughput claim did not survive pairing (M-053).

**The change is kept anyway**, on the same grounds M-052 used: a million dispatches to move 8 KiB
each is work that does not need doing, and the batched form is simpler to read. It is not
presented as a speed-up.

### Where prefill's time actually goes

The buckets were in the output the whole time and say something the dispatch count does not:

| phase | seconds | share |
| --- | ---: | ---: |
| `cb1`, the token mixer and the router | **36.3 s** | 60 % |
| expert I/O, the CPU's `pread` | 14.6 s | 24 % |
| the experts themselves | 10.1 s | 17 % |

**The experts are not the problem. The token mixer is**, and three layers in four of this model
are the recurrence. `qwen_delta_rule_chunk` dispatches 32 threadgroups of 128 threads and loops
512 tokens inside the kernel, which is 4096 threads on a 10-core GPU carrying a sequential loop.
That is the next thing to measure, and this time in isolation before anything is changed.

---

## M-059, 2491 dispatches a token, and two thirds of them are the routed experts
**2026-08-14, M4, 24 GiB, Qwen 3.6 35B-A3B Q4, 8 slots, 4k context**

M-053 measured the GPU idle for a quarter to a half of every token and named dispatch count as
the next target without ever counting them. `ForwardEncoder` now counts, at the one point every
dispatch passes through.

**2491 a token**, 89,670 over 36 tokens:

| kernel | a token | what it is |
| --- | ---: | --- |
| `mlx_affine_gemv_4` | 1236 | every 4-bit projection |
| `qwen_silu_multiply` | 350 | 8 routed experts + 1 shared, 40 layers |
| `write_expert_scaled` | 311 | one a routed expert a layer |
| `add_inplace` | 117 | residuals |
| `rms_norm` | 79 | two a layer |
| `mlx_affine_gemv_8` | 78 | the router and the shared gate, 8-bit |

The 1236 quantized projections decompose as **960 routed experts** (8 experts x 3 matrices x 40
layers), 120 shared expert, 150 linear-attention projections, 40 attention. So the routed
experts alone are 960 + 350 + 311, near enough **1600 of 2491, about two thirds**.

### What follows

Every one of those 1600 is a separate launch that computes one expert's one matrix against one
token. They are independent, identically shaped, and issued back to back. **One dispatch per
matrix over all eight experts** would take that 1600 to roughly 200, a 56 % cut in total
dispatches, and would raise the threadgroup count per launch eightfold on kernels that are
currently narrow.

The ceiling on it: GPU busy is 69 % here, so the whole CPU share is about 20 ms of a 63 ms
token, and not all of that is encoding. This is worth single-digit milliseconds a token, not a
factor. It is still the largest identified item, and unlike the expert cache and the mapped
reads it has not yet been measured and found empty.

---

## M-058, Cold, mapping is 17x slower, and the prefetch does not rescue it
**2026-08-14, M4, 24 GiB, Qwen 3.6 35B-A3B Q8, `hydra bench-cold`**

M-056 measured warm and found mapping 31 % faster with no copy, and proposed a hybrid: map for
the read, keep an explicit `madvise(MADV_WILLNEED)` so the faulting is batched the way
`load(layer:experts:)` batches its reads. This is that experiment. **The hybrid does not work
and the rewrite it was pointing at should not happen.**

32 blobs of 3.2 MiB, 102 MiB a sample, each sample on its own layer file:

| scheme | cold | GB/s |
| --- | ---: | ---: |
| `pread`, serial | 30 ms | **3.54** |
| `pread`, 8 at once | 32 ms | 3.38 |
| mapped, faulting | 529 ms | 0.20 |
| mapped + `MADV_WILLNEED` | 512 ms | 0.21 |

**17x.** And `MADV_WILLNEED` moves it by 3 %, which is nothing: the advice is advisory, and the
GPU still faults synchronously when it touches a page. This reproduces the inherited ratio,
0.50 tok/s against 3.97, from the other end and confirms it.

### Coldness was verified, not hoped for

`mincore` reports which pages of a mapping are resident, and a layer was used only if under 10 %
of the span it would touch already was. **20 of 32 candidate layers were rejected as warm.**
Without that check this would have quietly become a second warm benchmark, which is the confound
that has produced four retracted results in this file.

### What it means for the memory question

Mapping is only viable where residency is guaranteed, and guaranteed residency is pinning. So
the shape that survives is not "map instead of copy" but **map the part the user chooses to pin,
`pread` the rest**, which is a much larger change for a warm-path saving of 0.12 ms an expert.

The arithmetic that decides it: 320 expert fetches a token, so the warm saving is worth about
38 ms a token if every fetch hits. One cold fetch costs 15 ms extra. **At 5 % cold the mapped
path is already 6x behind.** A design whose advantage evaporates at a 5 % miss rate is not one to
build on a machine whose file cache holds 7 GiB of a 53 GiB working set.

`ExpertSlotCache` keeps `pread`. The decision at the top of that file was inherited and is now
measured here, at both temperatures.

### A second inherited claim that did not reproduce

The same comment credits parallelism: 3.0 GB/s for a single read against 5.5 for four or more.
Here **serial and eight-at-once are the same**, 3.54 against 3.38 GB/s, with serial marginally
ahead. At 3.2 MiB a read one stream already saturates this SSD.

That does not make the parallel path wrong, and it is not being removed on one measurement at
one blob size. It does mean the reason written beside it no longer describes this machine, and
the 8-wide batching in `load(layer:experts:)` is buying nothing measurable here.

---

## M-057, Qwen's prefill chunk was Gemma's, and it cost 41 % of the bytes
**2026-08-14, M4, 24 GiB, Qwen 3.6 35B-A3B Q4, 1560-token prompt, 8 slots, 8k context**

`QwenPrefillRunner.chunk` was 256, taken from Gemma's measured optimum (M-046) with a comment
saying it had not been measured here. It had no reason to transfer: Gemma has 128 experts a
layer and Qwen has **256**, so a chunk of 256 tokens does not saturate the union and the pool is
re-read on every chunk.

| chunk | prefill | read from SSD | prefill arena |
| ---: | ---: | ---: | ---: |
| 256 | 67.8 s | 67.62 GiB | 92 MiB |
| **512** | **59.9 s** | **39.92 GiB** | 184 MiB |
| 1024 | 60.5 s | 25.57 GiB | 368 MiB |

Interleaved, three pairs of 256 against 512: 68.4/59.8, 67.4/59.9, 67.6/60.1. Every pair favours
512 and the spread is under 0.5 s. Prefill resolves what decode cannot, because the run is long
and dominated by bulk work rather than by per-token overhead.

**The bytes and the clock stop agreeing after 512.** 1024 halves the reads again and buys no
time, because the reads it saves come from the OS file cache and not from disk (M-055, M-056).
So the byte count keeps falling past the point where it matters, and the arena doubles with it.
512 takes the whole time saving at half the memory of 1024.

### The bug underneath, which the byte count found

The first attempt measured **67.62 GiB at all three chunk sizes, identical to the last digit**.
That is the signature of a number that does not depend on the run, and it was:
`Qwen35MoeRunner` accepted a `prefillChunk` parameter and constructed `QwenPrefillRunner`
without passing it. Ignored since the day it was added.

**The boundary test passed throughout.** "Chunked prefill matches token-by-token decoding across
chunk boundaries" asked for a chunk of 4 against 10 tokens and got 256, so it never crossed a
boundary, and it agreed anyway, because one chunk and three chunks produce the same answer by
construction. A test whose whole subject is a boundary, never reaching one, and green.

It now asserts `prefillChunkTokens == 4` before running, which is the cheapest possible check
that the thing under test is the thing configured.

### The constant that could not stay a constant

`InferenceEngine` slices prefill into 256-token pieces so the stop button works during a long
prompt, with a comment: *it must not be below the prefill runner's own chunk, or the batching
never sees a full one and the expert reads are paid twice*. True, and unenforceable while both
were constants that happened to match. Qwen at 512 would have been sliced back to 256 by the
application and none of this would have reached a user.

Runners now report `prefillChunkTokens` and the engine takes the larger of the two.

---

## M-056, Mapping the experts beats copying them, warm, by 31 % and all the memory
**2026-08-13, M4, 24 GiB, Qwen 3.6 35B-A3B Q4, `hydra bench-map`**

`ExpertSlotCache` copies: `pread` from the layer file into a preallocated slot, then the GPU
reads the slot. The decision is recorded at the top of that file and was **inherited**, not
measured here: `mmap` at 0.50 tok/s against `pread` at 3.97, because demand paging gives no
control over when reads happen or how many run at once.

That is a claim about **cold** reads, and M-055 found this machine no longer reads cold.

32 experts of one layer, read both ways, interleaved, each forced through a real projection so
the GPU actually touches the bytes:

| pair | pread + GPU | of which pread | mapped GPU |
| ---: | ---: | ---: | ---: |
| 1 | 16.5 ms | 5.0 | 10.0 |
| 2 | 12.7 | 4.0 | 8.9 |
| 3 | 11.4 | 3.4 | 8.1 |
| 4 | 10.7 | 3.1 | 7.9 |
| 5 | 10.7 | 3.1 | 7.3 |
| 6 | 10.4 | 3.0 | 7.6 |
| **mean** | **12.1 ms** | 3.6 | **8.3 ms** |

**Mapped is 31 % faster**, 0.26 ms an expert against 0.38. Both columns fall together as the
pairs go on, which is the page cache warming, and interleaving is what keeps that from being
mistaken for the result.

Two things beside the time:

**The `pread` runs at 18 GB/s.** 55 MiB in 3.0 ms is RAM bandwidth, not storage. There is no
disk in this measurement at all, which is the direct confirmation of M-055's mechanism.

**The process footprint is 18 MiB.** The mapped form holds no copy: the pages it reads are the
OS file cache's own, shared rather than duplicated. The copying form needs a slot per expert it
wants to keep.

### What this does not say

It is **warm only**. Cold is exactly where the inherited measurement applies, a fault being
serial and one page wide against eight `pread`s issued at once, and nothing here tests it. A
design that took this result and dropped `pread` would be fast on a second run and slow on the
first, which is the run a user notices.

The shape that follows from both results is a hybrid: map for the read, and keep the explicit
parallel prefetch as `madvise(MADV_WILLNEED)` on the selected blobs, so the faulting is batched
the way `load(layer:experts:)` batches its reads. That is not built and not measured.

---

## M-055, The expert cache is a cache on top of a cache, and that is why slots do nothing
**2026-08-13, M4, 24 GiB, Qwen 3.6 35B-A3B Q4 and Gemma 4 26B-A4B Q4, 4k context**

The question that prompted this: if the whole expert pool fits in memory, there is no SSD read
left, so decoding should reach the compute ceiling, 48 tok/s for Qwen and 39 for Gemma. It does
not come close. Why?

### First, what unpaired runs said

| model | slots | cache hits | decode | GPU busy |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 8 | 69 % | 9.50 tok/s | 76 % |
| Qwen | 64 | 92 % | 14.48 tok/s | 62 % |
| Qwen | 200 | 94 % | 11.16 tok/s | 56 % |
| Gemma | 8 | 69 % | 7.44 tok/s | 24 % |
| Gemma | 128 (whole pool) | 97 % | 11.60 tok/s | 54 % |

Which reads as a clean story: more slots, more hits, faster, with an interior optimum near 64.

**It is an artifact for the third time today.** Interleaved, 8 against 64 on Qwen:

| pair | 8 slots | 64 slots |
| ---: | ---: | ---: |
| 1 | 9.55 | 10.52 |
| 2 | 9.52 | 12.34 |
| 3 | **14.32** | 12.45 |
| 4 | **13.67** | 12.63 |
| mean | 11.77 | 11.99 |

**+0.22 tok/s, two pairs each way.** And look down the 8-slot column: 9.55, 9.52, 14.32, 13.67.
It got faster as the session went on, which no slot count explains and page-cache warming does.
The first table compared a cold configuration against a warm one, run in that order, twice.

### The mechanism, confirmed directly

`vm_stat` during these runs: **8.2 GiB of file-backed pages resident**, against 4.8 GiB free.
macOS is holding most of the expert files in its own page cache.

So the expert slot cache is **a cache in front of a cache**. A miss does not cost a disk seek; it
costs a `pread` served from the page cache, which is a copy through RAM. Buying more slots buys
skipping a memcpy, and pays for it in GiB of duplicated data, which is why the curve is flat from
8 to 200 and why the footprint triples for nothing.

This retires the intuition behind the whole slot setting, which is worth stating plainly: **on a
machine whose RAM is comparable to the model, the OS is already doing the caching.** D-012's
"minimize memory, do not fill the ceiling" turns out to be right for a reason nobody wrote down.

### Why full residency still does not reach the ceiling

Gemma with all 128 experts resident and 97 % hits: **GPU busy 54 %**. Nearly half of every token
is spent with the GPU idle, and no amount of expert caching touches that half. The remaining
share is CPU: encoding the dispatches, and the one synchronization a layer where the router's
choice has to come back before the experts can be fetched.

So the ceiling figure of 39 or 48 tok/s is a bandwidth bound on the GPU alone, and this
implementation is nowhere near being bandwidth-bound. **The next thing to attack is dispatch
count and the per-layer round trip, not the storage path.**

### The rule, restated for the third time

Cold-to-warm is as strong a confound here as thermal drift, and it runs the same direction as
the hypothesis whenever the cheap configuration is tested first. Interleave, and read the column
down as well as across: a monotone trend inside one configuration is the tell.

---

## M-054, **Retracted**: the expert-slot effect was thermal drift
**2026-08-13, retracted the same day it was written**

This entry claimed 16 slots a layer beat the app's 8 by **+40 %** on Qwen, from 891 MiB to
1.44 GiB, and the README quoted it. It was wrong, and wrong in the way this file exists to
prevent: the two figures came from batches of runs taken minutes apart.

Interleaved in one thermal window, three runs each:

| slots | run 1 | 2 | 3 | mean |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 11.45 | 12.13 | 8.21 | 10.60 |
| 16 | 12.90 | 8.33 | 8.81 | 10.01 |
| 24 | 10.49 | 9.23 | 10.13 | 9.95 |

**There is no effect.** The spread inside one setting, 8.21 to 12.13 at eight slots, is larger
than any gap between settings. Cache hits do rise with slots, 66 % to 75 % to 78 %, and it buys
nothing measurable: the reads it saves are served from page cache, which M-018 and M-027 both
found on other models and this entry managed to forget.

The README's own preamble says throughput here moves 20 % with thermal state alone and that
every comparison in this file is run against a control timed beside it. The claim was published
anyway, against unpaired data, within an hour of writing that sentence down.

**The correction that generalizes**: on this machine, an unpaired throughput comparison of two
configurations is not evidence, whatever the gap. Interleave or do not publish.

The default stays at eight slots, now for a better reason than before: nothing measurable is
lost, and it is 550 MiB cheaper.

---

## M-053, Qwen decodes at 8 to 14 tok/s, and the round trips were the first thing wrong
**2026-08-13, M4, 24 GiB, Qwen 3.6 35B-A3B MLX 4-bit, 16 slots, short prompt**

The first working numbers from the real checkpoint, and the first structural fix, which was
found by measuring rather than by reasoning about the architecture.

### What the model does

19.00 GiB installed in 352 s at 58 MB/s, peak process memory **55.5 MiB**: the checkpoint never
exists in memory. Running, the footprint is **1.44 GiB** at 16 slots a layer, against 18.2 GiB on
disk. That is the thesis stated as a ratio: **8 % of the model resident**, and it is a better one
than Gemma 4 Q4's 1.83 of 14.6.

### The prediction was wrong in an instructive way

D-026 predicted 10 to 12 tok/s from bytes a token alone. The first measurement read **6.8 tok/s**
(one run, and single runs here are worth little, see below), with

```
GPU busy 83.8 ms of 190.0 ms wall (44 %), the rest is CPU
```

**The GPU was idle more than half the time.** No amount of thinking about 1.55 GiB a token
predicts that, and the bandwidth model cannot even express it. The instrumentation that says so
is four lines and should have been there before the first number was quoted, which is the same
conclusion M-031 to M-034 reached on the 20B and it did not carry over.

### The fix, which Gemma had already made

`QwenLayerRunner` committed and waited **twice a layer**: once for the mixer and the router,
once for the experts. Eighty round trips a token. Only the first wait earns its place, because
the router picks the experts and the CPU cannot `pread` them until it has read that choice back.
The second synchronizes nothing the GPU needs: layer N's experts and layer N+1's mixer are
sequentially dependent, and nothing between them touches the CPU, so they belong in one buffer
where the shared serial encoder already orders them.

Merging them is M-042 applied to a second architecture, and the layer runner had to give the
command buffers back to the caller to allow it.

### The throughput claim, corrected

This entry first reported **+31 %**, from four runs of one build followed by four of the other.
That is the unpaired comparison M-054 was retracted for, and it does not survive interleaving.

Twelve pairs, alternating the two binaries, same prompt, same slots, same thermal window:

| | mean | pairs won |
| --- | ---: | ---: |
| two buffers a layer | 10.67 tok/s | 4 of 12 |
| one buffer a layer | **11.75 tok/s** | 8 of 12 |

**+1.08 tok/s, about 10 %, and it does not clear the noise**: the paired differences have a
standard deviation of 2.6, giving t = 1.4 on 11 degrees of freedom, p ≈ 0.19. Four pairs go the
other way, one of them by 3.5 tok/s.

So the throughput number is **not a result**, and the change is not kept on it.

### What the change is kept on

Two things that are not throughput measurements.

**The round trips are a fact about the code**, not an inference: eighty commit-and-wait pairs a
token became forty-one. Only one wait a layer can matter, because only the router's choice has
to reach the CPU.

**GPU busy went from 44 % to 76 % of wall.** That is a ratio measured inside a token rather than
across a run, so it is far less exposed to thermal drift than tok/s, and a 32-point move is not
drift. It says the GPU was idle waiting for the CPU and now is much less so.

Both binaries built from a clean `swift build -c release` and alternated run by run.

### A build failure read as a result, again

The first attempt at the control stashed the runner but not the CLI that printed its timings, so
the release build **failed and the stale binary ran**. It produced 9.4, 14.7 and 15.5 tok/s,
which is the change measured against itself and would have been reported as "the merge does
nothing". Caught only because the command grepped for `error:` and printed the count.

M-050 recorded this exact failure four days ago and the harness built then covers the test suite,
not benchmark runs. **The rule that generalizes: never read a number from a binary you did not
watch build.**

### What is left

At 76 % busy the remaining CPU share is the expert `pread` (23 ms a token) and the encoding. The
next question is whether the delta rule's own kernel is efficient: it dispatches 32 threadgroups
of 128 threads, which is thin for a 10-core GPU, and nothing has measured it in isolation yet.
That is a guess, and it is exactly the kind this entry exists to stop being acted on.

---

## M-052, The prefill's expert slots never needed clearing, and the saving is 45 ms of 25 s
**2026-08-13, M4, 24 GiB, Gemma 4 26B-A4B MLX 4-bit, 740-token prompt, 8 slots, 8k context**

Phase B of `Gemma4PrefillRunner` zeroed `expertSlices` before the expert groups ran, in a
command buffer of its own that was committed and waited on, once per layer per chunk. The
groups built just above it enumerate every `(token, rank)` pair exactly once, every group is
processed, and `write_expert_scaled` **assigns** the whole slot rather than accumulating into
it, so every slot `sum_expert_slices` reads is written first. The fill was dead.

Removed, and replaced by the invariant checked in Swift: each slot claimed once, and all of
them claimed. Reproduce with
`hydra chat gemma-q4 "<740 tokens>" --tokens 1 --slots 8 --context 8192`.

### End to end, alternating control and change

| pair | 1 | 2 | 3 | 4 | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| with the fill | 25.6 s | 25.4 s | 26.0 s | 26.2 s | 25.80 s |
| without | 25.4 s | 25.5 s | 25.7 s | 25.6 s | 25.55 s |

0.25 s, or 1 %, in the expected direction in three pairs of four. **That is not a result**: the
run-to-run spread of the control alone is 0.8 s, and prefill is reported to a tenth of a
second. Taken by itself this table says the change is not measurable end to end.

### What the removed work actually cost

So it was timed where it was, with an instrumented build that kept the fill and accumulated
`commit` + `wait` around it. Over the same prompt, three runs:

| | total | sites | per site |
| --- | ---: | ---: | ---: |
| the zero fill | **0.044 to 0.048 s** | 90 | ~0.5 ms |
| the precondition that replaces it | **0.001 s** | 90 | ~11 µs |

90 is 30 layers × 3 chunks. The fill moved 22 MiB a layer, 660 MiB a chunk, **1.90 GiB** over
the prompt. Net saving **~45 ms of a 25.7 s prefill, 0.18 %**, which is a quarter of the
control's own drift. The paired table above cannot resolve it, and now does not have to.

**The saving was not observable, and the removal does not rest on it.** It rests on the fill
being dead: 1.9 GiB written and overwritten before anything read it, plus 90 round trips to do
it. The number's job here was to stop the change being sold as a prefill optimization.

### Reasoning in bytes, again

650 MiB a chunk sounds like it must be worth something. It is a blit fill on unified memory,
and the round trip costs more than the bytes. M-027 recorded the same error with the opposite
sign, 66 % of the bytes read turning out to be 13 % of the time; this is the small version of
it, and the correction is the same one: **a byte count is a hypothesis, not a measurement.**

### What the same-looking zero fill elsewhere is doing

`PrefillRunner.encodeMixtureStart`, the GPT-OSS path, clears `mixture` and **must**:
`scatter_expert` there does `mixture[...] += ...`, accumulating every expert into one row per
token. There are no per-slot writes to make the clear redundant. The two paths differ in the
one property this entry turns on, so the argument does not carry across, and nobody should
carry it.

**Written against a base where Qwen had no prefill runner**, which it now has. `QwenPrefillRunner`
reached the same conclusion independently, from a falsification pass whose one survivor was that
same fill, and dropped it for the same reason. The two arrived at it from opposite directions,
one from a byte count and one from a deliberate error nothing caught, and both had to be checked
against the same property: the groups partition the slots. Qwen's precondition now matches this
one, which is the stronger of the two, because counting the members can be satisfied by a slot
claimed twice beside a slot claimed never.

Full suite, 346 tests, passes, including "Staged prefill matches token-by-token decoding
exactly", which is the test a slot left stale would fail: it compares the staged path against
sequential decoding bit for bit, and a stale slot is a finite, plausible number in the sum.

---

## M-051, A quantization kernel that was wrong at every group size but the one we ship
**2026-08-13, from putting the Qwen model together**

`mlx_affine_gemv` hoisted the per-group scale and bias out of its inner loop, once per `uint4`
chunk, with a comment giving the reason: *a chunk never straddles a group, 32 values at 4 bits
against a group of 64*. True for the published checkpoints. False for a group of **16**, where
one chunk spans two groups and the first group's scale is applied to all 32 values.

The error is about **ten percent** on a projection. Finite, plausible, and it survives every
test that asks whether a model behaves like a model.

### Why nothing caught it

Both tiny fixtures, Gemma's and Qwen's, use a group of 16, because a group of 64 does not
divide a 16-wide `down_proj`. So every small-scale GPU test ran through the broken path, and
none of them compared against a CPU decoding:

- `MLXAffineKernelTests` compares the **batched kernel against the per-token one**. Both hoist
  per chunk, so both were wrong together and agreed to the bit.
- `GemmaMLXModelTests` compares **staged prefill against sequential decoding**. Same two
  kernels, same agreement.
- The end-to-end tests assert the distribution is finite and spread. It was.

Every one of those is a self-consistency check. The suite had no answer computed by anything
other than itself, at any shape where the bug was live.

### What found it

The Qwen oracle: the whole model on the CPU in double precision, decoded from the very bytes
the installation contains. It disagreed at layer 0 by 6.0 in a logit, which narrowed to one
projection, which narrowed to one row.

### The fix, and its shape

The wide-group path is kept **instruction for instruction**, so the published models neither
slow down nor change a bit; the narrow path looks the group up per word. The batched kernel
gets the same treatment, structured in the same order, because `GemmaMLXModelTests` asserts
staged and sequential are identical and a correct path that summed in a different order would
fail it for no fault. `ForwardEncoder` now refuses a group that is not a power-of-two multiple
of the values in a word, which rejects nothing MLX produces.

### What to take from it

An agreement between two things you wrote is worth less than it feels, and the feeling scales
with how much machinery is involved. Both kernels came from the same reasoning, so they
inherited the same false premise, and comparing them measured the reasoning against itself.

The Gemma 4-bit build shipped through three releases with this in it. It was never wrong in
production, because production uses group 64. That is luck, not design, and the tests could not
have told the difference.

---

## M-050, Two ways a falsification can lie to you
**2026-08-12, from building the Qwen mixture**

Deliberate errors are injected and the failing tests counted. Zero failures means the suite is
blind. That inference is wrong twice over, and both showed up in one afternoon.

**A build failure counts as zero failures.** The harness was `swift test | grep -c "✘ Test "`.
A test that does not compile produces no failing tests, so an injected error that happens to
break the build reads exactly like an error the suite could not see. Three results were reported
that way before the pattern was noticed, all of them a Swift string concatenation that
`#expect` will not take as a comment. The harness now checks for `error:` first and says
**BUILD FAILED (not a result)**.

**A test can be blind to the thing it was written for.** The zeroing of the expert slots was
checked by running the mixture twice with the same subset of ranks and comparing. Both runs
share the same stale slots, so they agree whether or not the zeroing happens. The comparison has
to be against a run with *more* ranks: without the zeroing those two are equal, because the
unused slots still hold the earlier contributions.

Both failures have the same shape as the thing this project keeps meeting in the models
themselves: a result that is finite, plausible, and not measuring what it claims to.

---

## M-049, Property tests do not catch bookkeeping, in either block
**2026-08-12, from falsifying the Qwen reference layers**

Both Qwen blocks were first tested with properties: statements about what the block *means*,
written without a fixture. Each block then had deliberate errors injected. The pattern repeated
exactly.

| block | injected | caught by properties |
| --- | ---: | ---: |
| linear | 4 | 2 |
| attention | 4 | 1 |

The five that escaped were all bookkeeping or a numeric constant:

- every head gated by the first slice of `z`
- value heads mapped to key heads by `%` instead of `/`
- Gemma's attention scale of 1.0 in place of `1/sqrt(headDim)`
- the head norms moved after the rotary instead of before

**None of them changes what the block means.** A head reading another head's gate still
produces a gated output; a differently grouped head still attends. And the scale is invisible
under a single token, because a softmax over one key is 1 however it is scaled, which is exactly
the shape a minimal property test takes.

What caught all five, in both blocks, was **composing the block a second time inside the test
and comparing**. It is duplication, and it is the same discipline as the Python transcription
that guards the operators: written twice, compared, on the theory that the two transcriptions
will not fail identically.

The conclusion for the blocks still to be written, the mixture and the model runner: **the
independent composition is the test, and the properties are the supplement.** Writing the
properties first was not wasted, they are cheap and they read as documentation, but they are not
evidence that a block is wired correctly.

---

## M-048, Time to first token is not a function of context length
**2026-08-12, M4, 24 GiB, reported from the app in use**

Four turns, in order:

| context | time to first token | |
| ---: | ---: | --- |
| 800 | 31 s | fresh paste, all 800 new |
| 1500 | 19 s | partly continuing |
| 2400 | 30 s | continuing, large new part |
| ~2500 | **6.5 s** | continuing, only the question new |

A 2400-token turn beats a fresh 800-token one. **The wait is proportional to the tokens that
are not already in the cache**, not to the conversation's length, because the rest is reused.
The scatter on top of that is expert paging: a 3.3 MiB blob read cold against one the OS still
has in page cache, ~128 of them a layer.

This makes the headline figures in M-047 the worst case rather than the typical one, and it is
worth stating that way, a benchmark that always pastes a fresh prompt measures the case a
conversation only pays once.

The app now shows the new-token count beside the time, because the behaviour is legible only
when that number is visible: without it the wait looks arbitrary, and the reasonable
conclusion from the outside is that the measurements are noise.

**A flaky failure, investigated.** "The quantized model produces a usable distribution"
failed once with flat logits, the same symptom, and the same test, that caught the
out-of-bounds attention accumulator in M-044.

**Second occurrence, 2026-08-13**, on a full-suite run during the Qwen work, and again not
reproduced: 13 further runs, 5 of the suite alone and 8 full-suite. So it is not a once-off, and
the twice-in-two-days rate is not consistent with the 41 clean runs either side of it being the
whole story.

The diagnosis the test prints, which says whether the logits are all zero or merely flat, **was
not captured**, because the run was filtered with a `head` that cut the message. That is the one
thing this occurrence could have contributed and it was thrown away by how the output was read.
The next occurrence should be captured whole before anything else is done with it.

Not reproduced: **28 runs** (10 full-suite, 12 of that suite alone, 6 more with the GPU under
load from a bench loop, which is the condition it appeared under). So the cause is not
established. What the investigation did establish is worth more than the reproduction would
have been.

The failure printed a spread of **exactly 0.0**, and the finite and softcap assertions beside
it passed. Identical *and* finite points at zero, and a Metal buffer starts zeroed, which
raised the question of whether some work had simply not run. It could have:

**No command buffer's completion was ever checked.** `.error` and `.status` appeared nowhere in
`HydraMetal`, across 22 `waitUntilCompleted()` sites. A command buffer that fails, timeout,
resource limit, memory pressure, leaves the buffers it was going to write untouched, and the
forward pass then runs to completion on zeros and produces a finite, plausible, wrong answer.
Every wait in the inference paths is checked now, and a GPU failure raises instead of
returning zeros.

Two more silent paths came out of the same sweep. `readEmbedding` on the MLX build returned
early when the embedding tensors were missing, leaving the destination holding the previous
token's row; it stops loudly now. And `ModelRunner`'s asynchronous expert prefetch discards its
error with `try?`, left alone, because the synchronous `expert()` that follows retries the
read and does throw.

The assertion itself could not distinguish an all-zero head output (work that never ran) from a
flat non-zero one (work that ran on a degenerate input). It reports which now. That is the
point of this entry: the next occurrence will say something.

---

## M-047, Prefill, end to end: 41 s to 25 s, and where the rest of it is
**2026-08-11, M4, 24 GiB, 800 prompt tokens, the app's settings (8 slots, 8k)**

| phase | before | after |
| --- | ---: | ---: |
| cb1 (attention, dense, router) | 21.8 s | 13.3 s |
| experts | 12.4 s | 6.8 s |
| expert I/O | 6.5 s | 3.5 s |
| **total** | **40.8 s** | **~25 s** |
| prompt tokens/s | 14 | 34 |

Measured through the app's own engine rather than the CLI, which is the number a user sees:
**25.4 s to first token, and 4.2 s on a follow-up turn**, cache reuse works, so the cost is
paid by a fresh long paste and not by continuing a conversation.

What remains is cb1, and it is quadratic in context because attention is. The expert side is
near its floor: sweeping the chunk bottoms the I/O out around 3 s.

**A reporting lesson.** The user reported 27 s and 40 s; I read a UI label showing total time
and generation rate, back-computed that generation must account for most of it, and told them
prefill was fine. It was not, they had watched it. Separately I quoted 16 s at them, measured
at 16 slots on a warm page cache, which is not what the app runs. **Reproduce the reported
configuration before answering a report with a number.**

---

## M-046, The prefill chunk has an interior optimum, and the app was below it
**2026-08-11, M4, 24 GiB, 800 prompt tokens**

| chunk | 128 | **256** | 384 | 512 |
| --- | ---: | ---: | ---: | ---: |
| total | 27.7 s | **25.4 s** | 25.7 s | 27.8 s |
| expert I/O | 4.5 | 3.4 | 3.0 | 3.9 |
| cb1 | 15.3 | 15.2 | 16.2 | 17.5 |

Two costs pull against each other. A larger chunk shares each expert's read across more
tokens, the I/O column keeps improving. But the batched projections re-read the *activations*
far more than the weights (M-045), and past 256 the transposed activation buffer stops fitting
in cache: 16.8 MiB at 512 against 4.2 at 128. That is cb1 climbing.

The app also capped prefill at 128 tokens a call for its stop button, **below** the runner's
own chunk, so the batching never saw a full one.

Raising the expert cache from 8 slots to `balanced`'s 16 was tried and **reverted**: 758 MiB
for 3 % of decoding. That policy was measured before prefill was batched and the gap has since
closed; the trade is now the wrong side for an app whose point is a small footprint.

---

## M-045, The batched projection is bound by activations, not weights
**2026-08-11, M4, 24 GiB, a layer's seven projections over 128 tokens**

The first batched GEMM was 1.2× against the per-token loop it replaced, after an hour of
sweeping the token tile. Counting the traffic explains why, for `q_proj` over a chunk:

    weights      (tokens / TB) × 6.2 MiB       =  50 MiB at TB = 16
    activations  rows × cols × tokens × 4 / RB = 5.9 GB at RB = 1

**The activations are read 120× more than the weights**, and the tile only divides the weight
traffic. Blocking the rows so one activation tile serves `RB` of them, plus hoisting `Σx`,
row-independent, and being recomputed in all 4096 rows, took it to 2.5×.

The register budget is the constraint and it is the *area* that matters. Every pair with
`RB × TB = 32` lands in the same place:

    RB × TB    2×4   2×8  2×16   4×4   4×8  4×16   8×4   8×8  8×16
    ms          82    42    28    47    26    49    28    59    78

**Two benches were wrong before this one was right.** Benching one matrix 128 times measures
cache, not prefill: 6 MiB stays resident, so the per-token loop never paid the re-read the
batched kernel exists to remove. The bench must run a whole layer, 36.6 MiB of distinct
weights, past this machine's cache, which is what production does.

And the projections were not even the main cost: measured by phase, they were ~8 s of 41. The
real cost was ~334,000 tiny per-token dispatches, and moving the token loop from Swift onto
the grid is what took cb1 from 21.8 s to 9.2.

---

## M-044, Attention was the whole remaining budget, and hid a correctness bug
**2026-08-11, M4, 24 GiB, `hydra bench-gemv`, paired at two context lengths**

The projections account for ~20 ms of a token's 60 on the GPU. The rest was in kernels nobody
had timed. Timed:

| kernel | shape | µs |
| --- | --- | ---: |
| **attention_decode** | 16h × 1024 keys | **4030** |
| rms_norm_heads | 16 × 256 | 2 |
| rms_norm | 2816 | 4 |
| fused_norm_add_copy | 2816 | 4 |
| apply_rope | 16 × 256 | 1 |
| gelu_mul | 2112 | 1 |
| add_in_place / copy | 2816 | 1 |

Three orders of magnitude between attention and everything it shares a layer with. **The
elementwise kernels M-038 and M-039 spent two commits fusing are 1 µs each**, those results
were real and they were rounding error, and this table would have said so in one run for the
cost of an afternoon's instrumentation.

Split-K flash-decoding, each simdgroup takes a stride of the window, partials merged by
rescaling to the common maximum, takes it to 520 µs.

| | short (~60 keys) | long (~1200 keys) |
| --- | ---: | ---: |
| GPU busy, control | 60.1 ms | 192 ms |
| GPU busy, split | 48.2 ms | 65.3 ms |
| tok/s, control | 9.15 | 4.43 |
| tok/s, split | 9.36 | **8.45** |

Throughput used to halve as context grew. It now barely moves. Everything this session
reported before this entry is a short-context number.

**The correctness finding matters more than the speed.** The per-lane accumulator was sized
`[8]`, correct for a 256-wide head, out of bounds for a 512-wide one. Gemma's full-attention
layers are 512 wide, one in six. It produced visibly corrupted tokens in real generations and
had been there all along.

It survived because the bound was asserted in the *test harness*, which rejected
`headDim > 256`, while the production encoder had no check and passed 512 through. The one
geometry that needed testing was the one the tests refused to run. Compounding it, the harness
dispatched 32 threads where production dispatches 256, so every attention test ever run
validated a configuration the model does not use.

Fixed: the bound is a shared constant, asserted where production dispatches; the harness
dispatches production's shape; and the suite now covers both head widths over a 600-key window
and windows shorter than the split. Reverting the accumulator size fails the 512 case at
deviation 1.8 against a 1e-4 tolerance and leaves 256 passing, the check was confirmed to
fail before it was trusted to pass.

**Method note.** Two diagnoses were wrong before this one. First that the NaN came from
seeding idle simdgroups with -INFINITY: plausible, and the suite passes with it reintroduced,
so it was not the cause. Second, and worse, `git checkout` on the uncommitted kernel to undo a
temporary edit destroyed the draft that had actually failed, so it could no longer be diffed.
What resolved it was reading the generated text, which was corrupted in a way no aggregate
metric showed.

---

## M-043, Overlapping the expert read with the resident experts: −4 %, reverted
**2026-08-11, M4, 24 GiB, seven interleaved pairs**

The `pread` for a layer's missing experts is the largest block of CPU time left in a token
(~20 ms against ~60 ms of GPU), and the GPU is idle throughout it. At a 74 % hit rate three
experts in four are already resident, so they were committed as their own buffer to give the
GPU something to do while the fourth was read, the shape `ModelRunner` already uses for
GPT-OSS, minus its wait on the warm buffer, which queue ordering makes unnecessary.

| | control | treatment |
| --- | ---: | ---: |
| tok/s, seven pairs | 8.60 9.41 9.19 7.88 9.37 8.80 9.20 | 7.95 8.91 9.54 7.29 8.37 8.41 8.31 |
| mean | **9.06** | 8.40 |

Control ahead in six pairs of seven. Reverted.

Output was byte-identical to the control across three repeats, so this is a performance
result and not a correctness one, the pinning discipline `ModelRunner` documents (encode
before launching the reads, or the reads evict the slots about to be used) does hold.

The likely cause, untested: splitting the layer into two command buffers reinstates a
boundary the GPU has to drain at. The buffer holding the resident experts must complete
before the one holding the sum and the next layer's attention begins, where a single buffer
lets the whole layer pipeline. That is the same lesson as M-041 one level up, the ordering
was already free inside a buffer, and paying a buffer boundary to express it costs more than
the overlap returns.

**Three attempts at CPU/GPU overlap have now failed** (M-036 twice, this once). The pattern
is consistent: on this machine, work removed from the critical path is worth less than the
structure needed to remove it. Not a proof it cannot pay, but the next attempt should be
expected to lose, and needs a mechanism argument before it is worth the measurement.

A reporting note: the "cache hits %" line counts `expert()` calls, so it moves when the
number of calls changes, not only when residency does. It read 73 % against 67 % here for
structural reasons. It is not comparable across changes that alter the call pattern; bytes
read is.

---

## M-042, Halving the round trips: +8 %, and GPU busy scores it zero
**2026-08-11, M4, 24 GiB, five interleaved pairs**

The decode loop committed and waited twice a layer, 60 round trips a token. Only the first
wait is real: the CPU must read the router's choice before it can `pread` the experts. Layer
N's experts and layer N+1's attention need no CPU between them, so they now share a buffer.

| | control | treatment |
| --- | ---: | ---: |
| GPU busy | 60.4 ms | 60.0 ms |
| tok/s | 8.55 | **9.27** |

GPU busy is flat because no GPU work was removed. The whole gain is round-trip latency, and
that is the warning: **GPU busy, the low-variance instrument M-038 established, is blind to
this entire class of change.** It would have scored the best result of the session as zero.
Use it for kernel work; use paired tok/s for anything that touches the CPU/GPU boundary.

Generation is byte-identical to the control across the sample. The test suite does not cover
this: no test runs thirty real layers on real weights, and a buffer merged one layer early
still produces plausible text.

---

## M-041, One compute encoder per buffer instead of 660
**2026-08-11, M4, 24 GiB, five interleaved pairs**

Every dispatch created and ended its own encoder. A compute encoder defaults to serial
dispatch, which already orders the commands inside it, so the boundaries synchronized nothing.

| | control | treatment |
| --- | ---: | ---: |
| GPU busy | 64.0 ms | 60.4 ms |
| tok/s | 8.36 | 8.79 |

660 boundaries for 3.6 ms, about 5 µs each, matching the per-dispatch cost measured in M-040.
Committing with an encoder open is a Metal abort rather than a wrong answer, which is how the
four test helpers that commit their own buffers were found.

---

## M-040, The GEMV is bound by values unpacked, not bytes moved
**2026-08-11, M4, 24 GiB, `hydra bench-gemv`**

Two changes aimed at bandwidth failed first, one of them 40 % *worse*, both reasoning from
cb1's aggregate 20 GB/s against a 95 GB/s ceiling. cb1 is not one kernel: it is the
projections plus the norms, the rotary, the attention and the router, and the last four move
almost no bytes while being charged into the same average.

Measured alone, at the real shapes:

| shape | bits | MiB | µs | GB/s |
| --- | ---: | ---: | ---: | ---: |
| q_proj 4096 × 2816 | 4 | 6.2 | 144 | 45 |
| mlp.gate 2112 × 2816 | 8 | 6.0 | 81 | 78 |

Same kernel, same bytes, twice the time. Per *value* they are identical, 12.5 ps at 4 bits,
14 at 8. **The kernel is bound by values unpacked.** 4-bit runs at half the bandwidth of 8-bit
for exactly the reason it is worth using.

This retires M-031's "4-bit unpack is free", which compared these kernels to a ceiling they
cannot reach.

The fix follows from it: `bits` arrived at runtime in the dims buffer, making `perWord` a
dynamic loop bound and `slot * bits` a computed shift, so the innermost loop in the model
could not be unrolled. Instantiated as a template per width:

| shape | before | after |
| --- | ---: | ---: |
| q_proj | 144 µs | 62 µs |
| o_proj | 142 µs | 67 µs |
| mlp.gate | 81 µs | 47 µs |
| head 262144 × 2816 | 8272 µs | 4315 µs |

End to end, four interleaved pairs: GPU busy 82.1 → 62.3 ms (−24 %), tok/s 7.30 → 8.26.

The lesson is the bench, not the fix. Two failures came from optimizing against an aggregate;
the isolated bench took twenty minutes and answered it in one run.

---

## M-039, Per-head norms, and an estimate wrong by 4.5×
**2026-08-11, M4, 24 GiB, five interleaved pairs**

Q, K and V are normalized per head, the norm is not separable (D-022), and that was a Swift
loop issuing one dispatch a head: 32 a layer, 960 a token, each over 256 floats.

Predicted 27 ms saved, reasoning from M-038's 28 µs a dispatch. Actual: 6 ms. So that 28 µs
does not generalize, consecutive small dispatches inside one encoder cost about 6 µs, and
what made the M-038 ops expensive was not their place in the chain.

| | control | treatment |
| --- | ---: | ---: |
| GPU busy (median) | 88.3 ms | 82.3 ms |
| tok/s (median) | 7.05 | 7.43 |

**Method note.** The first two attempts ran A-then-B, and the machine drifted from 87 to 109 ms
mid-run as it heated, read as a result, it flattered the change. Interleaving the two builds
and alternating is now the only design used here. M-038's claim that GPU-busy variance is
0.5 % holds only within a thermally steady run; across one it is 20 %.

---

## M-038, Fusing the chain works, and GPU-busy time makes it measurable
**2026-08-11, M4, 24 GiB, Low Power Mode off, paired**

Three dispatches a layer removed, post-attention norm, residual add and the shared copy fused
into one kernel; the router's unscaled norm and per-channel scale into another.

| | GPU busy, four runs | median |
| --- | --- | ---: |
| unfused | 85.8 86.7 87.1 126.7 | 86.9 ms |
| **fused** | 84.2 84.2 84.3 84.6 | **84.3 ms** |

**2.6 ms, about 3 %**, for 90 fewer dispatches a token, roughly 28 µs of chain latency each.

### The measurement is the real result

Look at the spreads. GPU busy varies **0.5 %** across runs; end-to-end `tok/s` varies **20 %**
on this same machine (M-037). Every "neutral" verdict in M-031 to M-036 was taken in tok/s,
where a 3 % effect is invisible, **several of them were unresolvable rather than genuinely
zero**, and at least the batched expert dispatch deserves re-measuring this way.

### What it implies about the ceiling

The chain is about 22 dispatches a layer. Fusing everything fusable might reach 10, saving
~12 × 30 × 28 µs ≈ 10 ms, so **GPU work bottoms out near 75 ms**, against 84 now.

With the CPU's ~60 ms of `pread` and encoding still serialized behind it, that is ~135 ms a
token, or **7.4 tok/s**. The target range needs 88 to 119 ms.

**So fusion alone cannot reach it.** The arithmetic has said the same thing three times now:
the CPU and GPU halves have to overlap, and the two attempts at that cost 30 % and 45 %
(M-032, M-036). That remains the one open problem, and it is now the *only* one, every other
candidate has a measured ceiling that rules it out.

---

## M-037, The bandwidth ceiling, and what the seven failures actually meant
**2026-08-11, M4, 24 GiB, from a Metal System Trace and a microbenchmark**

### Low Power Mode was capping the GPU clock. It was not the bottleneck.

The trace settles it. Aggregating `gpu-performance-state-intervals` by duration:

| | Minimum | Medium | Maximum |
| --- | ---: | ---: | ---: |
| Low Power Mode **on** | 79.9 % | 16.2 % | 3.9 % |
| Low Power Mode **off** | 6.5 % | 14.1 % | **79.4 %** |

The clock state inverts completely, and throughput moves **7.2 to 7.8 → 7.98 tok/s**. About 5 %.

More telling: **GPU busy time barely changed**, 81 ms against 83 to 96 ms, while the clock went
from minimum to maximum. Work that does not speed up when the clock triples is not
compute-bound.

**Every measurement in M-031 through M-036 was taken with the clock capped.** The cap turned
out not to matter, so those results are unlikely to change, but they were taken under a
confound nobody had noticed and should be re-run before anyone leans on them.

### The ceiling, measured

A microbenchmark shaped exactly like our GEMV, one simdgroup a row, eight rows a threadgroup,
`uint4` loads, over 512 MiB:

| row length | stream only | with 4-bit unpack and `fma` |
| --- | ---: | ---: |
| 65,536 B | 92.9 GB/s | 95.2 GB/s |
| 8,192 B | 95.4 GB/s | 97.0 GB/s |
| **1,408 B** (a real Gemma row) | 97.0 GB/s | **94.2 GB/s** |
| 352 B (`down_proj`) | 98.9 GB/s | 37.0 GB/s |

Two things fall out. **The machine gives ~95 GB/s for our exact access pattern**, and **the
unpacking is free**, 4-bit decode plus the affine arithmetic costs nothing against a plain
streaming read. Neither the kernel shape nor the quantization maths was ever the problem.

### What we actually achieve, per bucket

| bucket | bytes/token | time | achieved |
| --- | ---: | ---: | ---: |
| head, **one** dispatch of 32,768 threadgroups | 415 MB | 8.7 ms | **48 GB/s** |
| `cb1`, ~660 small dependent dispatches | 1.16 GB | 59 ms | 20 GB/s |
| experts, ~240 small dispatches | 803 MB | 42 ms | 19 GB/s |

The one bucket that is a single large dispatch runs 2.4× faster per byte than the two made of
many small dependent ones. **That is the shape of the remaining problem**, and it is the first
statement in this whole effort with a measured ceiling behind it rather than an analogy.

It also explains the seven results at last: none of them changed bytes moved or the length of
the dependency chain. Reducing dispatch *count* while keeping the chain serial does not help,
which is why batching the experts was neutral.

### And the other half is the CPU

GPU busy is 81 ms of a 157 ms token. The remaining 76 ms is `pread` (47 ms) and encoding
(~29 ms). Even a perfect GPU, 50 ms at the head's rate, would leave 126 ms and 7.9 tok/s.
**Both halves have to move**, which is why every single-sided attempt has been marginal.

### A methodology finding, which matters more than any of the above

Re-running the cache-size sweep with the clock unlocked gives 16 slots at both **6.57 and
7.99 tok/s**. Run-to-run variance is around 20 %, larger than most of the effects being
chased. End-to-end `tok/s` cannot resolve a 10 % change without many repetitions.

`lastGPUSeconds` is far quieter, because it excludes CPU scheduling noise. **GPU work should be
optimized against GPU busy time, and only the final result reported in tok/s.**

---

## M-036, Overlapping CPU with GPU costs 45 %, on a cold machine, twice tried
**2026-08-11, M4, 24 GiB, rebooted and idle overnight, page cache warmed**

The premise from M-035 is sound and unchanged: at 16 slots the GPU is busy **82 to 96 ms of a
140 to 156 ms token, 57 to 62 %**. Fully hiding the CPU's ~60 ms would give ~10.7 tok/s, which is
inside the competitive range. Everything about the arithmetic says overlap is the whole
remaining game.

Two ways of reaching it have now been measured, and both are worse:

| attempt | result |
| --- | ---: |
| shared branch in its own buffer, run during the `pread` (M-032) | −30 % |
| **encode layer L+1's `cb1` while layer L's mixture executes** | **−45 %** |

The second is the one M-033 recommended as the safe form, and its correctness is not in
question, 254 tests pass, the oracle included. It is simply slower: **4.3 tok/s against 7.6**,
paired on a cold machine.

Both share a shape. Doing CPU work *while a command buffer is in flight on the same queue* is
apparently not free on this driver, and costs more than the idle time it fills. Building a
command buffer while another executes is the specific operation both attempts have in common,
and it is the thing to measure directly before a third attempt.

### Two costs measured directly, so they stop being suspects

- **Command buffer round trips**: 60 empty commit-and-wait pairs cost **1.25 ms**, 0.021 ms
  each. Submission latency is not a factor.
- **`concurrentPerform` when everything is resident**: skipping it entirely for the ~78 % of
  layers that need no read changed nothing. GCD dispatch is not a factor either.

### The tally

Seven structural changes attempted against decode; one helped.

| change | result |
| --- | ---: |
| expert cache 8 → 16 slots | **+14 %, shipped** |
| shared-branch overlap | −30 % |
| dropping the `cb2` wait | wrong logits |
| batched expert dispatch | none |
| simdgroup-per-row GEMV | none |
| resident fast path in `load` | none |
| encode-ahead | −45 % |

Every one after the first was reasoned from a model of the bottleneck, and the models were
wrong in a way that reading the code could not reveal. **What is needed next is not another
hypothesis but a GPU trace**, Metal System Trace or a frame capture, which shows kernel
occupancy and where the gaps actually are, and which cannot be run from this environment.
Anyone continuing should start there rather than from this list.

---

## M-035, The GPU is idle 46 % of decode. That is the number, and it took five failures to find
**2026-08-10, M4, 24 GiB, Gemma 4 MLX 4-bit, 16 slots**

```
GPU busy 147.1 ms of 270.2 ms wall (54 %), the rest is CPU
cb1 104.7 ms · expert I/O 74.0 ms · experts 71.9 ms · head 19.6 ms
```

Measured with `MTLCommandBuffer.gpuStartTime/gpuEndTime` summed across a token's buffers, which
separates GPU execution from wall time. **This should have been the first measurement taken.**

### What it retires

Five structural changes were tried before it, and the reason each was expected to help was a
guess about the bottleneck. In order:

| change | expected | measured |
| --- | --- | --- |
| shared-branch overlap (M-032) | hide I/O | **−30 %** |
| stop waiting on `cb2` (M-033) | halve syncs | **wrong logits** |
| bigger expert cache (M-034) | fewer reads | **+14 %, shipped** |
| batch expert dispatches (M-034) | 8× fewer launches | **nothing** |
| simdgroup-per-row GEMV | amortize the reduction | **nothing** |

And two costs measured directly rather than assumed:

- **Command buffer round trips are free.** 60 empty commit-and-wait pairs cost **1.25 ms**,
  0.021 ms each. Submission latency was never the problem, which retires the theory behind two
  of the failures above.
- **Dispatch count is not the problem either**, 1,200 launches became 150 with no effect.

### What it points at

Forty-six per cent of decode is CPU, and the largest identified block is the 74 ms of `pread`
during which the GPU has nothing to do. **The shared-branch overlap is therefore the right
idea**, it is what TurboFieldfare uses that window for, and M-032's 30 % loss is evidence
against *that implementation*, not against the approach. Splitting `cb1` in two was the wrong
way to reach it.

The other CPU work worth accounting for before the next attempt: encoding ~22 dispatches a
layer, and the embedding row, which for the MLX build is 2,816 four-bit values unpacked and
dequantized **on the CPU** every token.

**The rule this establishes:** measure whether the GPU is busy before changing anything that
assumes it is. Four of the five changes above were aimed at making GPU work cheaper, and the
GPU was not the constraint.

---

## M-034, The cache default was worth 14 %; batching the experts was worth nothing
**2026-08-10, M4, 24 GiB, Gemma 4 MLX 4-bit, interleaved**

### The cache size, interleaved across three rounds

| slots | runs | median |
| ---: | --- | ---: |
| 8 (the old default) | 6.62 6.94 6.90 | 6.90 |
| **16** | 7.23 7.90 8.00 | **7.90** |
| 32 | 7.32 6.97 7.85 | 7.32 |

**Shipped**, as `ExpertCachePolicy.balanced`, twice the minimum, and it is now what the app
and the CLI use. About 800 MB for 14 %, and the curve turns over after that. TurboFieldfare
settled on sixteen independently.

`minimal` is what demonstrates the thesis and stays available; it is no longer what people run
by default, because running the configuration that proves a point is not the same as running
the one that works best.

### Batching the expert dispatches: neutral

Done correctly this time, eight **separate** blob bindings, so none of M-031's residency
collapse, the mixture went from 40 dispatches a layer to 5, or 1,200 a token to 150.

| | @8 slots, median |
| --- | ---: |
| per-expert | 7.23 |
| batched | 7.25 |

Nothing. **Reverted**, because a second implementation of the mixture that has to agree with
the first forever is not worth zero (D-023).

### What that costs the model of the bottleneck

M-031 concluded decode was bound by dispatch count. **Cutting the mixture's dispatches by 8×
changed nothing, so that conclusion was wrong**, or at least dispatch count is not the
dominant term.

What the three experiments now rule out, at 16 slots:

- **not I/O**, the cache curve turns over at 16;
- **not the inner loop**, vectorizing and hoisting the bias changed nothing (M-031);
- **not dispatch count**, 8× fewer changed nothing.

What is left is the **shape of the GEMV itself**: one threadgroup per output row, each doing a
`simd_sum` and a threadgroup barrier to produce a single scalar. At 704 rows × 352 words a lane
handles about eleven values, so the reduction plausibly costs as much as the arithmetic, and
the total threadgroup count is identical whether the work arrives in one dispatch or eight,
which is exactly why batching changed nothing.

The next experiment is a GEMV where one threadgroup covers **several rows** and each thread
accumulates across them, so the per-row reduction is amortized. That is a kernel rewrite with a
clear hypothesis, which is more than the last three had.

---

## M-033, Dropping the wait on `cb2` is not a scheduling change, it is a correctness change
**2026-08-10, reverted before measuring**

D-025 listed "stop waiting on `cb2`" as the cheapest remaining win: only the router readback
needs a CPU synchronization, so the other thirty waits a token look like pure serialization
between CPU encode and GPU execution.

Committing `cb2` without awaiting it, and releasing the expert slots from a completion handler,
**produces wrong logits**. The batched-prefill-versus-sequential tests caught it at once, and
the failure is not float noise: the sequential path's first logit moved from −0.4784 to −0.4594
and the divergence grows from there.

The reason is that the scratch buffers are reused by every layer. `cb2` of layer *L* writes
`scratch.hidden`; `cb1` of layer *L+1* reads it and overwrites `normed`, `query` and the rest.
Metal tracks hazards **within** a command buffer, and the assumption that committing to one
queue also serializes execution **across** buffers is what this disproves. Nothing in the
runtime expressed the dependency, so the wait was carrying it silently.

**So the wait is not overhead, it is the synchronization.** Removing it needs the dependency
stated some other way, and there are two honest options:

- an `MTLEvent` signalled at the end of `cb2` and waited on at the start of the next `cb1`,
  which keeps the ordering on the GPU and off the CPU; or
- **encode-ahead**: build the next layer's `cb1` *before* awaiting `cb2`, then wait, then
  commit. Encoding only records commands and reads no results, so the CPU work overlaps the
  GPU's while the ordering stays exactly as it is today. This is the smaller change and needs
  no new synchronization primitive.

Neither was attempted here. Reverted at the point the tests failed, because a throughput
measurement of an incorrect decode is worth nothing.

**Two of D-025's four items have now been tried and neither shipped**, the shared-branch
overlap cost 30 % (M-032), and this one is a correctness change wearing a scheduling change's
clothes. Both failures were found by tests or paired measurement rather than by reading, which
is the argument for keeping both.

---

## M-032, The shared-branch overlap, paired against its own control: −30 %
**2026-08-10, M4, 24 GiB, Gemma 4 MLX 4-bit, 8 slots**

| order | dense inside `cb1` | dense overlapping the reads |
| --- | ---: | ---: |
| control first | 6.59 6.67 7.01 7.95 | 5.07 5.25 5.30 5.69 |
| candidate first | 7.30 7.73 7.99 | 5.23 5.71 6.02 |

Run in both orders because the first result was the opposite. Measured against a baseline taken
an hour earlier, 4.47 to 4.72, the change looked like a **+16 % improvement**, with the two
distributions cleanly separated and no overlap. It was the machine cooling down.

**That is the whole lesson.** M-031 warned that throughput drifts 3.5 to 8 tok/s with thermal
state, and the warning was not enough: two non-overlapping distributions taken an hour apart
still read as a clean win. Only the paired control, built and run back to back, showed the
change was a 30 % loss. Every comparison from here needs its control rebuilt and rerun beside
it, which is the discipline `Bench.swift` already enforces for kernels and which nothing was
enforcing for end-to-end throughput.

**Why it loses.** Decode is bound by submission latency (M-031). The split adds a command
buffer per layer, thirty more submissions a token, to cover reads that the unified memory bus
is already contending for: `expertIO` rose from ~28 to 40 ms to ~60 to 86 ms once the GPU had work
running during them. On Apple Silicon, overlapping I/O with compute is not free; both go
through the same bus.

Reverted. D-025 reorders the remaining work accordingly: submissions first, overlap last.

---

## M-031, The decode bottleneck is dispatch latency, and one attempt at it failed
**2026-08-09, M4, 24 GiB, Gemma 4 MLX 4-bit**

A decode step, at 128 slots: **cb1 65 ms · expert I/O 28 ms · experts 102 ms · head 9 ms.**
That 102 ms moves 802 MB, about 8 GB/s against the M4's ~120, because the mixture is 8
experts × 3 GEMVs × 30 layers = **1,200 kernel launches a token**, each threadgroup reading a
few hundred bytes. Bound by launch latency, not bandwidth.

**Two hypotheses eliminated first, both wrong.**

*Not I/O.* Raising the cache from 8 to 128 slots takes hits from 59 % to 91 % and leaves
throughput flat. The 12.85 GB pool fits in 24 GB, so the obvious answer was available and buys
nothing.

*Not the inner loop.* The affine kernel now reads `uint4` chunks and hoists the bias out of the
per-weight path, `Σ(q·s + b)·x` factors into `s·Σ(q·x) + b·Σx`, distributivity rather than
approximation, held exactly by the oracle. No measurable change. **Kept**, because it is
strictly less work for identical results.

**The attempt that failed, and why it is worth recording.** Batching the mixture into one
dispatch per projection role needs a kernel that can index across experts, which needs a
layer's slots to share one allocation. Both were built. The mixture bucket fell from ~102 ms to
~50 to 75 ms, roughly the predicted 2×.

At 128 slots the same change collapsed to **0.29 tok/s**, a 17× regression. Binding a buffer
makes *all* of it resident, and a layer's pool is 430 MB at 128 slots against 26.9 MB at 8. The
cliff is in the shared allocation alone; it does not need the batched kernel to appear.

Both are reverted. The idea is sound and the implementation is not: batching needs the eight
selected slots bound as **separate** buffers, or residency managed explicitly through a Metal
heap, so that only what is read becomes resident. That belongs to the performance audit, not to
a patch.

**A caution for that audit.** Throughput varies 3.5 to 6.5 tok/s across identical runs after hours
of sustained GPU load. Every single-run comparison in this session was inside that band and
none of them should be trusted; the numbers above are from repeated runs, and the two that
matter, the 17× cliff and the flat cache curve, are far outside it.

---

## M-030, Gemma 4 at 4 bits: 3.4x decode, 3.2x less read, same answer
**2026-08-09, M4, 24 GiB, identical prompt, same session, minimum slots**

| | BF16 | MLX 4-bit | |
| --- | ---: | ---: | ---: |
| Install | 48 GB | **15 GB** | 3.2× |
| Prefill, 25 tokens | 11.4 s | **5.8 s** | 2.0× |
| SSD read for that prefill | 17.31 GiB | **5.42 GiB** | 3.2× |
| Decode | 1.31 tok/s | **4.41 tok/s** | **3.4×** |
| Process footprint | 3,320 MiB | **1,377 MiB** | 2.4× |

Both answered *"The capital of France is Paris."* Asked for the token after
`<|turn>model`, both rank «The» then «Paris», the 4-bit build with more confidence
(25.1 / 18.9 against 18.7 / 11.9), which is a QAT checkpoint behaving as one should.

The install itself: 14.54 GiB in 587 s, **peak process footprint 46.1 MiB**.

**The ratio predicted from the arithmetic was 3.55×, and decode came in at 3.4×.** That is
close enough to be worth stating and not close enough to have been safe to assume, M-027 is
the standing reminder. Prefill gains only 2.0× because it is not purely I/O bound: with the
experts already grouped per chunk (M-029), the attention and dense MLP are a third of its time
and quantization does not make a `GEMV` faster, only smaller.

**A retracted measurement, recorded because the error is instructive.** The first Q4 run
reported 4.55 tok/s on an 83-token prompt, and it was GPT-OSS 20B. `chat gemma-q4 "…"` matched
no case in the argument loop, so the model name fell through into the *prompt*, the command
loaded the default model, and it answered correctly and quickly from the wrong weights. Nothing
in the output said so, the throughput was plausible for either model. The tokenizer dump
showed «gem»«ma»«-q»«4» at the head of the prompt, which is the only reason it was caught.

The accepted names are one set now, beside the resolver, so adding a model to one without the
other stops being possible. The general lesson is the one M-028 already recorded from a
different direction: **a plausible number from an unverified path is worse than no number**,
because it does not invite checking.

---

## M-029, Batched prefill for Gemma: 2.25×, and where the rest of the time is
**2026-08-09, M4, 24 GiB, 25-token prompt**

| | before | after |
| --- | ---: | ---: |
| Prefill | 24.5 s | **10.9 s** |
| SSD read | 46.7 GiB | **17.3 GiB** |
| attention + router |, | 3.28 s |
| expert I/O |, | 6.04 s |
| expert compute |, | 1.55 s |

**The reordering is about I/O, not arithmetic.** Token-major prefill reads a layer's experts,
moves on, and by the time it returns for the next token the slots hold someone else's. Every
token paid for its own eight reads at every layer. Layer-major with the experts grouped reads
each distinct expert once per chunk, for 25 tokens the union is about 50 of 128 per layer
instead of 200 reads.

Three findings, in the order they were measured:

1. **Grouping alone: 24.5 → 14.5 s.** The I/O fell by 2.7×.
2. **Batching the attention phase into one command buffer per layer: 14.5 → 13.7 s.** Almost
   nothing. 750 command buffers were not the cost; the arithmetic was. Worth recording as a
   negative result, the obvious optimization was the wrong one.
3. **Loading experts in slot-sized batches instead of one at a time: 13.7 → 10.9 s.** The first
   version asked for one expert per call, which quietly turned `ExpertSlotCache`'s concurrent
   `pread`s into a serial read. The largest single win, from deleting a mistake rather than
   adding anything.

**What it cost to get right.** The first version encoded a whole chunk's attention into one
command buffer while writing the rotary tables from the CPU per token, so every token used
whichever table was written last. The output stayed finite and plausible and was wrong by about
one part in fifty. The test that caught it asserts batched prefill is **bit-identical** to
feeding the same tokens one at a time, which is the only assertion strong enough: a tolerance
would have passed.

**Where the remaining time is.** Expert I/O at 6.04 s is 17.3 GiB at 2.9 GB/s, and a chunk
cannot avoid reading the experts it uses, though the union saturates at 128 per layer, so the
per-token cost keeps falling as prompts get longer. The 3.28 s of attention and dense MLP is
`GEMV` per token where a batch could use `GEMM`; that is the next lever and it is a real piece
of work, not a patch.

Decode is untouched at 1.2 to 1.4 tok/s. Nothing here was aimed at it.

---

## M-028, Gemma 4 26B-A4B on real weights: correct, and slow for a known reason
**2026-08-09, M4, 24 GiB**

The first correct sentence: *"The capital of France is Paris."* Installed 48.07 GiB in
1500 s at 35 MB/s, **peak process footprint 61.4 MiB**, the streaming repacker held its
invariant on a checkpoint four times the 20B's.

| Quantity | Measurement |
| --- | ---: |
| Install on disk | 51.61 GB (1013 of 1013 tensors) |
| `resident.bin` | 4,790,321,152 B, D-021's 4.46 GiB floor, to the byte |
| `vision.bin` | 1,145,602,048 B, 356 tensors described |
| Expert blob stride | 11,894,784 B |

Throughput, 25 to 28 token prompts, reasoning off:

| Slots / layer | Cache hits | SSD read (prefill) | Decode | Footprint |
| ---: | ---: | ---: | ---: | ---: |
| 8 (minimum) | 65 % | 46.7 GiB | **1.42 tok/s** | 3.08 GiB |
| 32 | 86 % | 15.4 GiB | **1.05 tok/s** | 11.26 GiB |

**More cache bought a better hit rate and less throughput.** Two single runs on different
prompts is not a curve, so the size of the effect is not established, but the direction is
the opposite of the assumption, and it is the second time this project has been wrong about
cache size (M-027 was the first). It goes on the list to measure properly, not to explain
away.

D-021 estimated 2 to 2.5 tok/s; we are at 1.0 to 1.4. The gap is not mysterious. `Gemma4ModelRunner`
was written deliberately without the three optimizations `ModelRunner` earned by measurement,
batched prefill, read/compute overlap, speculative decoding, on the grounds that optimizing
an engine that had never produced a correct token would be optimizing something unproven. It
also commits and waits **twice per layer**, sixty synchronization points per token, where the
GPT-OSS path fuses. That condition has now expired: the engine is correct, so the
optimizations are justified work rather than speculation.

**Two bugs stood in the way, and both produced plausible output rather than an error.**

*Every logit NaN.* Metal compiles with fast math, where `tanh` is evaluated through
`exp(2x)`. Above a gate of ≈10.1 that overflows and `inf / inf` is NaN. Real Gemma reaches
gates of 11 at layer 26 of 30. The kernel test scaled its gate by **nine**, under the cliff
by a hair, so every operator test, the layer test and the whole-model test passed while the
first real run returned 262,144 NaNs. **A test configuration 64 wide cannot reach the range a
2816-wide model produces**; the fixtures have to be chosen against the real dynamic range, not
against a convenient one.

*Wrong tokenizer conventions.* A convenience initializer defaulted to `.gptOss`, so Gemma's
vocabulary loaded with GPT-2 byte-level encoding: every space became `Ġ` instead of `▁`,
`▁capital` never formed, and the model was handed a sequence no Gemma has ever seen. It
answered fluently, apostrophes and hyphens where *Paris* belonged. Removing the default made
the compiler name all five call sites.

**What the diagnosis cost, and why the tools were committed.** Throughput reported 6 tok/s at
99 % cache hits while every logit was NaN: the performance numbers were not merely unhelpful,
they were reassuring. `hydra logits --trace` narrowed it from "the model is broken" to
"`gelu_mul`, layer 26, five elements of 2112" in two runs, and `hydra weights` ruled out
misplacement in one. Both are commits rather than scratch prints for that reason.

---

## M-001, The repacker holds the memory invariant
**Milestone 1.1, ✔**

| Quantity | Measurement |
| --- | ---: |
| Installed | 12.82 GiB in 778 s |
| Peak throughput | 44 MB/s |
| **Process footprint** | **50.9 MiB** |
| Largest network block received | 3.6 MiB |
| Share of checkpoint size | **0.39 %** |

The footprint stayed at 50.9 MiB from 0 % to 100 %: it does not depend on the volume
transferred, which is exactly the property the project has to demonstrate.

Verification: 200 windows drawn at random from the installed files, re-requested from
Hugging Face, compared byte for byte, all match (6.78 MB).

---

## M-002, Large requests beat splitting, by a factor of 6.4
**A result that invalidated a design choice**

| Pattern | Throughput |
| --- | ---: |
| one 64 MiB `Range` request | 33.5 MB/s |
| eight 4 MiB `Range` requests in series | 5.2 MB/s |

Cause: Hugging Face answers with a 302 to a signed CDN; every request pays the redirect and
a TLS handshake again. The resolved URL is not reusable, its policy carries a `ByteRange`
condition tied to the range requested.

**Adopted:** one request per contiguous region, response consumed as it streams. The memory
bound becomes a measured property rather than one guaranteed by construction, trade-off
documented in D-013.

---

## M-003, Zero-copy mapping really is free

| Step | Process footprint |
| --- | ---: |
| before mapping | 557.9 MiB |
| after mapping 3.35 GiB | 558.7 MiB |

`mmap` + `makeBuffer(bytesNoCopy:)` over 2.27 GiB of `resident.bin` and 1.08 GiB of
`embed.bin` cost **0.8 MiB**. Pages only become resident on access.

---

## M-004, Parallel expert reads are worth a factor of 1.8 to 2.0

Four experts (52.9 MB), a fresh cache each round, a layer never read before, median over 5
rounds.

| Configuration | Serial | Parallel | Gain |
| --- | ---: | ---: | ---: |
| `F_NOCACHE` | 7.3 ms, 7.3 GB/s | **4.1 ms, 12.8 GB/s** | **×1.76** |
| page cache allowed | 7.6 ms, 7.0 GB/s | 4.0 ms, 13.3 GB/s | ×1.91 |

**Adopted:** a layer's missing reads are issued in parallel. It is the only I/O lever that
has paid off so far.

**An honesty caveat on the absolute figure.** 13 GB/s exceeds what an Apple SSD is expected
to deliver. `F_NOCACHE` bypasses the system page cache but not the controller's, and those
layers had been read earlier in the session. **The 1.8 to 2.0 ratio is solid; the absolute
bandwidth is not.** A genuinely cold measurement needs `sudo purge`, to be done before
freezing any throughput model.

For the record, a dedicated C benchmark over a 24 GiB file never read before, at random
offsets, gave 3.0 GB/s on one thread and 5.3 to 5.7 GB/s from four upwards.

---

## M-005, The GEMV kernel reaches 52 % of memory bandwidth
**After fixing a measurement error that had made it look five times slower**

`gate_up` of a real expert, [5760 × 2880] MXFP4, median over 7 rounds of 50 passes.

| Variant | ms | GB/s | deviation vs CPU reference |
| --- | ---: | ---: | ---: |
| `mxfp4_gemv` (reference) | 0.20 | 44.6 | 1.15e-07 |
| **`mxfp4_gemv_vectorized`** | **0.19** | **46.5** | 1.14e-07 |
| `mxfp4_gemv_simd` | 0.23 | 38.3 | 1.00e-07 |
| `mxfp4_gemv_tiled` | 0.24 | 37.1 | 1.00e-07 |

The machine's memory bandwidth: 89 to 98 GB/s depending on the measurement. The best kernel
uses **52 %** of it.

All four variants are numerically correct: deviation on the order of 1e-7 against the CPU
decoder, itself validated bit for bit, summed in double precision.

---

## M-006, The measurement error: 45 µs of synchronization per command buffer
**The most instructive negative result of the series**

A first campaign gave 0.95 ms for **every** variant, indistinguishably. A perfectly flat
plateau across four very different kernels is not a result, it is a symptom.

Cause: each measurement encoded **one** pass into a command buffer, committed it and
waited. An empty CPU-GPU round trip costs **45 µs**, and the measured time was dominated by
synchronization, not by the kernel.

Encoding 50 passes per buffer reveals the real time: **0.19 ms**, five times less. The
differences between variants become visible again.

**A design consequence, not only a measurement one.** One 20B token requires
4 experts × 24 layers × 2 GEMVs = 192 dispatches. At 45 µs of synchronization per buffer,
issuing them separately would cost 8.6 ms of pure latency. The execution graph must
therefore encode **a whole layer, or even a whole token, per command buffer**, which
justifies TurboFieldfare's `cb1` / `io` / `cb2` split after the fact.

---

## M-007, Two plausible optimizations that do not pay
**Negative results**

**Tiling activations in threadgroup memory.** Hypothesis: with one threadgroup per row, the
activation vector is re-read 5,760 times, i.e. 66 MB of traffic against 8.3 MB of weights.
Putting `x` in shared memory should divide that traffic.

Measurement: **0.24 ms against 0.19**, 21 % slower. The hypothesis was wrong, the 11.5 KiB
of activations fit comfortably in the GPU cache, which already serves them without going to
main memory. The explicit copy and the threadgroup barrier cost more than they save.

**One SIMD group per row.** Hypothesis: remove the shared memory and the barrier of the
two-stage reduction. Measurement: **0.23 ms against 0.19**, 18 % slower. With 32 lanes for
90 blocks, each lane handles three blocks and parallelism is lacking.

**Adopted:** neither becomes the default. Vectorizing loads (`uint4` instead of 16 `uchar`)
gains ×1.04, a small but reproducible margin with no change in output, so it is kept.

---

## M-008, Extrapolating the MoE alone

Based on the best kernel and the 20B's architecture:

```
0.19 ms × 1.5 (gate_up then down) × 4 experts × 24 layers ≈ 27 ms/token
```

That is **~37 tok/s for the MoE alone**, excluding attention, LM head and I/O. It is an
**optimistic upper bound**: it ignores the rest of the graph and assumes zero cache misses.

Compare with the theoretical floor computed in phase 0, 39.4 ms/token for the 20B across
all components. The two are consistent.

---

## What these measurements changed in the code

1. The repacker downloads by contiguous regions, ×8.5.
2. A layer's expert reads are issued in parallel, ×1.8.
3. The vectorized GEMV becomes the default, ×1.04.
4. Tiling and the SIMD variant are rejected, and documented as such.
5. The future execution graph will have to group dispatches by layer at minimum.

## Method

- Control and candidate **alternate** within a single campaign.
- We report the **median**, not the mean nor the best time.
- Every candidate is compared numerically against the CPU reference **before** being judged
  on time; a gain that changes outputs is not a gain.
- A difference within the noise leaves the default unchanged.

---

## M-009, The complete layer matches the reference on first assembly
**Milestone 1.3 extended, ✔**

Integration test on a miniature model installed by the **real repacker**: 4 layers, 6
experts, top-2, `hidden` 64, GQA group 2, sliding window of 8. Twelve tokens decoded in a
row, KV cache and window in play.

Maximum relative deviation against `ReferenceLayer`: **< 2e-3** at every position.

What this test covers and no unit test did:

- the **order** of operations within the layer;
- the **offsets** of every tensor in `resident.bin`;
- the **KV cache** layout and the circular indexing of the sliding window;
- the **router** wiring, the identifiers the GPU produces do drive the SSD load and then
  the compute;
- the **interleaving** of `gate_up` consumed by SwiGLU, and RoPE's split into halves, in
  the same graph.

It passed without correction, which was not a given: it is the first point where the
repacker, the format, zero-copy mapping, the expert cache and seven Metal kernels meet on
the same bytes.

---

## M-010, The router boundary forces two command buffers per layer

The router produces expert identifiers **on the GPU**, and the CPU must read them to know
which blobs to load from SSD. No reordering escapes this dependency: it cuts the layer in
two.

```
cb1: norm → QKV → RoPE → KV write → attention → O projection → residual
     → post-attention norm → router logits → top-k
I/O: read the identifiers, load the missing experts in parallel
cb2: per expert, gate_up → SwiGLU → down → weighted accumulation → residual
```

At 45 µs per round trip (M-006), that costs **2.2 ms per token on the 20B**, 24 layers × 2
buffers, before any compute at all. It is the structural price of having no shared expert:
in TurboFieldfare, the dense branch runs during the reads; here there is nothing to do
meanwhile.

---

## M-011, Prefill campaign: 18.0 s → 5.6 s, and four wrong hypotheses

78-token prompt, GPT-OSS 20B, 4 expert slots per layer.

| Step | Prefill |
| --- | ---: |
| Token by token (start) | 18.0 s |
| Chunked, naive GEMM | 6.5 s |
| + kernel selection by token count | 4.4 s |
| **Final state** | **5.6 s, 14 tok/s** |

**What I announced: 10 to 30×. Delivered: 3.2×.** The estimate counted only traffic on the
**weights** (92.9 GiB → 1.2 GiB, that factor of 78 is real) while ignoring traffic on the
**activations**, which turned out to be the dominant term.

### Hypotheses tested and rejected

1. **Threadgroup barriers dominate the reduction.** Going from 32 barriers per tile to one:
   *no change*.
2. **Bank conflicts in shared memory.** Offsetting by one float per row to make the stride
   coprime with 32 banks: *no change*.
3. **The `float weights[32]` array spills to registers.** Replaced by eight `float4`: *no
   change*.
4. **Grouping four rows per threadgroup amortizes the activations.** *+10 %.*

Four plausible fixes, one marginally useful. The common thread: all started from an
intuition about the kernel, none from a measurement of the kernel.

### What actually paid off

**An isolated bench, pass by pass.** It should have come first. It showed that a layer's
kernels total **10.9 ms**, 0.26 s for 24 layers, while the end-to-end measurement
attributed 2.09 s to the same portion. The 1.8 s gap was not compute.

**Prefaulting the pages.** The gap came from page faults: the first pass brought in the
2.27 GiB of `resident.bin` one page at a time. A sequential read at load time takes `cb1`
from **2.09 s to 0.88 s**. The cost moves to load time, so it is neutral for a single
prompt and a win across a whole session.

**Choosing the kernel by token count.** The tiled GEMM (`TILE_ROWS = 128`) launches only
`rows/128` threadgroups, 45 for `gate_up`, far short of what ten cores need. And in prefill
an expert serves only about eight tokens out of seventy. Below 32 tokens, the one-row-per-
SIMD-group variant launches thirty times more threadgroups and wins. **The right kernel
depends on the token count, not on the kind of operation.**

### The tiled GEMM, isolated

`q_proj` [4096 × 2880] BF16, median over 5 rounds of 20 passes:

| Tokens | Repeated GEMV | Tiled GEMM | Gain |
| ---: | ---: | ---: | ---: |
| 1 | **0.24 ms, 99 GB/s** | 1.21 ms | ×0.20 |
| 16 | 3.63 ms | 1.67 ms | ×2.18 |
| 68 | 15.66 ms | 3.57 ms | ×4.47 |
| 128 | 31.19 ms | 3.80 ms | **×8.22** |

The GEMV reaches 99 GB/s on a single token, the machine's bandwidth: it is optimal, and it
remains the right choice for decoding. The traffic model governing the tiled GEMM is
`cols × rows × tokens × (2/TILE_TOKENS + 4/TILE_ROWS)`.

---

## M-012, I/O overlap does not pay
**Negative result, reproducible, consistent with TurboFieldfare**

Expert reads launched in the background, each expert's compute submitted as soon as it
arrives. Alternating measurements:

| Round | With overlap | Without |
| --- | ---: | ---: |
| 1 | 5.21 tok/s | **7.27 tok/s** |
| 2 | 5.26 tok/s | **7.28 tok/s** |

**Overlap costs 28 %.** The cause is identified: submitting one command buffer per expert
instead of one per layer adds four synchronizations at 45 µs, and above all serializes the
GPU on shorter buffers. The I/O gain sought is more than cancelled out.

No better is possible without lifting the ordering constraint: the four experts share the
scratch and all accumulate into the same mixture buffer, so their command buffers cannot
overlap without corrupting each other.

TurboFieldfare measured exactly the same effect, 4.799 → 4.648 tok/s. The code is kept
behind `overlapExpertIO`, **disabled by default**, so the measurement stays reproducible.

---

## M-013, The decoding bottleneck is not I/O

Measured on GPT-OSS 20B, 32 tokens, M4 24 GiB. Four cache configurations:

| Slots/layer | Throughput | Hit rate | Cache memory | I/O share |
|---|---|---|---|---|
| 4 (minimum) | 4.58 tok/s | 86.2 % | 1.18 GiB | 19 % |
| 8 | 6.50 tok/s | 93.4 % | 2.37 GiB | 9 % |
| 16 | 5.29 tok/s | 95.2 % | 4.73 GiB | 14 % |
| 32 (the whole pool) | 4.66 tok/s | 95.5 % | 9.47 GiB | 13 % |

Two counter-intuitive conclusions.

**The hit rate was already good at the minimum.** 86 % with four slots for four active
experts: routing has enough temporal locality for the cache to work even at its floor size.
The literature on expert offloading (HOBBIT, arXiv 2411.01433) starts from a regime where
loading takes 94.5 % of the time; here it takes only 9 to 19 %. Predictive prefetching,
transition graphs or mixed precision would therefore optimize a marginal fraction of the
time.

**More memory does not buy speed.** Thirty-two slots, the whole pool resident, eight times
the footprint, are *slower* than eight. The hit gain (93.4 → 95.5 %) does not offset the
memory pressure. That is a direct argument for the project's thesis: the minimal footprint
is not merely sufficient, it is close to optimal.

Eight slots per layer are adopted as the default: better on both axes at once.

## M-014, Fusing command buffers: ×1.45

Decoding made seven CPU-GPU round trips per layer: attention, mixture start, one per
selected expert, end. Over twenty-four layers, **168 waits per token**.

The only genuinely necessary synchronization point is reading the router, the CPU must
know which experts were chosen before reading their weights. Everything else fits in the
same buffer, including the *next* layer's attention, encoded behind the current layer's
mixture. Since encoders within a buffer run in creation order, the dependency on the
residual is respected. That leaves **one wait per layer**.

Overlapping reads with compute was removed in the same move: it imposed one wait per expert
to hide an I/O that accounts for only 9 % of the time.

Paired measurement, 48 tokens, 8 slots, median of three runs:

| | before | after |
|---|---|---|
| throughput | 6.36 tok/s | **9.22 tok/s** |
| ms/token | 132 | 84 |
| attention + router | 44.5 ms (33 %) | 1.2 ms (1 %) |

The 43 ms that vanished from attention were pure waiting.

## M-015, Two kernel rewrites with no effect

Hypothesis: the GEMVs pay a reduction too expensive for the work done. The MXFP4 kernel
gives a row to 96 threads for 90 blocks, one block per thread, then `simd_sum`, shared
memory, a barrier and a serial sum. The BF16 kernel is worse still: 256 threads for 360
groups, i.e. 16 to 32 bytes per thread, and a reduction across eight SIMD groups.

Two variants written, giving a whole row to each SIMD group: reduction limited to
`simd_sum`, no barrier and no shared memory, and three to eleven times more work per thread.

| kernel | reference | one-row-per-SIMD variant |
|---|---|---|
| MXFP4 | 47.2 GB/s | 47.2 GB/s |
| BF16 (end to end) | 9.22 tok/s | 8.82 tok/s |

**No gain, one of the two slightly negative.** Both kernels already run at ~50 % of the
machine's memory bandwidth, and that is the limit, not the structure of the reduction.
Both variants were removed.

The theoretical floor is reachable by calculation: 3.7 GiB read per token, 1.27 for
attention, 1.27 for the experts, 1.16 for the LM head, i.e. 39 ms at 94 GB/s, or
25.6 tok/s. Going below that floor would require reading fewer bytes, that is, quantizing
the dense weights. That is ruled out (D-015).

## M-016, Top-p sampling cost more than the LM head

A factor of two separated the benchmark (9.2 tok/s) from the application (4 to 5). Three
causes, two of them outside the engine.

**The displayed throughput counted the prefill.** It started at the beginning of prompt
processing. On an established conversation the prompt is several thousand tokens and
processing it weighs more than the entire answer: the same engine displayed 6 tok/s on a
fresh conversation and 4 on a loaded one, while decoding at exactly the same speed. The cost
of the prefill remains visible, it is the time to first token, shown right beside it.

**The interface re-rendered the conversation on every token.** `MarkdownView` re-parses the
whole message on every render: on a growing message the cost is quadratic in its length.
That work runs on the main thread but consumes memory bandwidth, the very thing that limits
decoding. Fragments are now batched at 20 Hz, and formatting is computed only once the
answer is complete.

**The sampler sorted the entire vocabulary.** The benchmark decodes greedily; the
application samples with `top_p = 0.9`, and that branch built two arrays of 201,088 entries
per token, 2.4 MiB to allocate, fill and discard, then sorted them entirely to keep about
thirty.

Replaced by a 64-entry min-heap: one pass over the vocabulary, no allocation proportional to
its size, and the set is only widened if the target mass is not reached. Finding the maximum
is fused into the same pass.

| | before | after |
|---|---|---|
| application engine, 8 slots | 4.73 / 4.87 / 4.61 | 6.08 / 5.93 / 7.51 / 7.91 / 6.15 |

Three tests verify that the heap returns exactly the same candidates as a full sort, on
vocabularies up to 201,088 entries, including with equal values, a selection off by a
single rank would change the model's behaviour without signalling anything.

**A caveat on these figures.** Run-to-run variance reaches ±30 % at identical configuration.
The medians point the same way and the removed allocations are a fact independent of the
measurement, but the exact size of the gain is not established better than that order of
magnitude.

## M-017, Why the KV cache is not reused across turns

The prefill is paid in full on every turn, even though one turn's prompt is a prefix of the
next. Reusing the work already done would require rewinding the KV cache to the point of
divergence.

That is not possible as things stand: sliding-window layers keep their keys in a ring of 128
positions. An answer longer than 128 tokens has already overwritten the positions that would
need to be recovered. Rewinding is only safe over fewer than 128 tokens, that is, almost
never.

Making it possible requires giving those layers a full-length cache, hence more memory. That
is a trade-off to be posed explicitly against the project's thesis, not a shortcut to take in
passing.

## M-018, The eight-slot lead was the lead of the overheads it masked

M-013 measured 4.58 tok/s at four slots against 6.50 at eight, a 42 % gap, and the default
had been moved to eight on that basis.

After fixing GPU synchronization (M-014) and sampling (M-016), paired measurement in the
application, **same conversation, same context**:

| slots/layer | throughput | expert cache |
|---|---|---|
| 4 (minimum) | 7.7 tok/s | 1.18 GiB |
| 8 | 8.5 tok/s | 2.37 GiB |

The gap falls from 42 % to 10 %. The 42 % were not the cache's: fixed overheads dominated
decoding so heavily that they amplified any difference in I/O time. Once removed, the minimal
cache turns out to be nearly as fast.

Three runs of the command-line bench at each configuration give 5.61 to 7.68 against 5.53 to 7.33:
the distributions overlap, the bench cannot separate the two. The measurement adopted is the
one made in the application on a single conversation, which is paired where the bench is not.

**The default returns to the minimum.** Ten per cent is not worth 1.19 GiB in an application
whose point is to show what it is enough to hold in memory. The setting stays exposed for
anyone who prefers the opposite trade-off.

Overall result for this session: **4 to 5 tok/s → over 7**, and throughput stays above 7 as
the context fills up.

## M-019, The prefill, on the other hand, really is I/O-bound

Time to first token collapses with context length: 3 s on a fresh conversation, **30 s
beyond a thousand tokens**. The cause is the exact inverse of the decoding case.

A prefill chunk touches nearly all of a layer's experts, 128 tokens routed to 4 experts each
cover almost all 32, while the cache holds only 4. Each chunk therefore re-reads the whole
pool:

```
32 experts × 13.2 MB × 24 layers  =  10.1 GB per 128-token chunk
1000 tokens = 8 chunks            =  81 GB
at 4.3 GB/s                       ≈  19 s
```

That is indeed the observed order of magnitude. **Here, and only here, do the expert-
streaming techniques from the literature apply**: decoding has an 86 % hit rate, prefill has
none.

Since the per-token cost is inversely proportional to the chunk size, that size is the direct
lever. As the sliding-window ring is already sized on `slidingWindow + prefillChunk`,
increasing it stays correct by construction, and the two chunked-prefill equivalence tests
verify it.

Thousand-token prompt, total time to the end of the answer, two runs:

| chunk | total time | footprint |
|---|---|---|
| 128 | 39.2 / 43.6 s | 2683 MiB |
| **512** | **28.5 / 29.1 s** | 2727 MiB |
| 1024 | 25.1 / 27.7 s | 2802 MiB |

512 is adopted: 44 MiB for a third of the total time, where 1024 asks 119 MiB to gain 12 %
more. On prompts longer than a thousand tokens the trade-off would shift in favour of 1024.

## M-020, Reusing the KV cache across turns: time to first token ÷ 6

M-019 had the diagnosis wrong: prefill is not I/O-bound but compute-bound. On a thousand
tokens, measured via `HYDRA_PROFILE`:

```
prefill 1031 tokens:  I/O 3.8 s · compute 8.6 s · attention 3.8 s
```

I/O accounts for only 23 %. The expert pool is 9.47 GiB on a 24 GiB machine: the system page
cache absorbs most of it after the first pass. The gain from 512-token chunks was therefore
real, but because it amortizes the GEMMs better, not because it reads less.

Consequence: speeding up that compute is hard, two attempts on the kernels have already
failed (M-015). But that compute is also **entirely redundant**: every turn re-renders the
whole conversation and recomputes a prompt of which three tokens are new.

### What was blocking

Rewinding the cache to the point of divergence. Impossible with a ring: past its capacity it
has overwritten what would have to be recovered.

Sliding-window layers therefore get **linear** storage up to a context of 8192. The delicate
point is that `ringSize` governed both the storage *and* the reach of attention: linear
storage would have made those layers full-attention, changing the model without signalling
anything. The two notions are now distinct, `ringSize` for indexing, `windowed` for reach.

### Measurement

1031-token prompt, then a follow-up question in the same conversation:

| | time to first token |
|---|---|
| first turn | 18.8 s |
| **follow-up turn** | **3.1 s** |

Footprint: 2727 → 2808 MiB, i.e. **81 MiB measured**.

The follow-up turn is not free because Harmony does not put the analysis channel back into
history: the common prefix stops at the end of the previous prompt, and the answer plus the
new question are recomputed. It is the large prompt that is spared.

Beyond a context of 8192, the ring takes over again and so does the previous behaviour.

### Correctness

Three tests cover what would fail silently: linear storage must window exactly like the ring;
rewinding then resuming must equal a full computation; a modified prompt must restart at the
point of divergence rather than reuse stale keys.

## M-021, The 120B is in the inverse regime of the 20B

The 120B runs: 6.28 GiB resident, 2.32 engaged, 3.96 mapped, for a model of 60.77 GiB
installed, i.e. **10 %**. Without quantizing anything beyond the published MXFP4.

Breakdown of one token, 24 tokens, 4 slots per layer:

```
I/O  expert reads          155.9 ms   47 %
cb2  expert mixture        158.5 ms   48 %
LM head                     16.0 ms    5 %
cb1  attention + router      1.7 ms    1 %
```

**I/O accounts for 47 %, against 9 % for the 20B.** The hit rate falls to 76 %: four slots
for 128 experts instead of 32. This is the regime the expert-offloading literature describes
and therefore the only place in the project where its techniques would genuinely apply.
M-013's conclusion holds for the 20B, not for the 120B.

### Growing the cache degrades throughput

| slots/layer | throughput | hit rate | cache | I/O time |
|---|---|---|---|---|
| **4** | **2.15 tok/s** | 76.0 % | 1.78 GiB | 155.9 ms |
| 8 | 1.99 tok/s | 82.8 % | 3.55 GiB | 157.2 ms |
| 16 | 1.74 tok/s | 86.1 % | 7.10 GiB | 176.0 ms |

The hit rate improves markedly, 76 → 86 %, and **the I/O time does not benefit, it
increases**. The process cache displaces the system page cache, which was serving the misses
more cheaply. We pay twice: the memory, and the loss of what made it unnecessary.

This is the project's sharpest result in favour of its own thesis: on a constrained machine,
**growing the resident cache is counter-productive**, not merely useless.

### Remaining headroom

The bandwidth floor is ~4.9 GiB read per token, i.e. 52 ms at 94 GB/s, or 19 tok/s. At
311 ms we use 17 % of it. Two separate reserves of about 155 ms each: the I/O, which ideal
prefetching would remove, and the compute, at ~31 GB/s effective against 47 measured on the
kernel alone.

## M-022, Read/compute overlap has nothing to overlap

The 120B spends 46 % of its time reading experts. Overlapping those reads with compute
therefore looked worth nearly a factor of two: per layer, 4.3 ms of I/O against 4.4 ms of
compute, two ideally matched quantities.

Paired measurement, 120B, 4 slots, 24 tokens:

| | without overlap | with |
|---|---|---|
| ms/token | 311 | 309 |
| I/O | 152.8 ms | 0.0 ms *(absorbed)* |
| mixture | 160.1 ms | 310.6 ms |

**No gain.** The time changed counters, not value.

The cause is in the cache: `load(layer:experts:)` already reads the `top_k` experts **in
parallel** via `concurrentPerform`. All four therefore arrive together, and expert 0 is not
available before expert 3. There is no staggered availability to exploit. Staggering them to
create one would serialize the reads, 3.0 GB/s instead of 5.7, and cost more than the
overlap returns.

Overlapping layer `L+1` during the compute of `L` would require knowing its routing before
`L` has been computed. That is circular: the input to `L+1`'s router is the output of `L`.
Only a *prediction* would allow it (HOBBIT), at the risk of loading experts for nothing.

## M-023, Where the headroom stands on this machine

State of the 120B after all corrections: 314 ms/token, 4 slots, 6.28 GiB resident.

**The I/O half, 150 ms, is at the hardware ceiling.** A 76 % hit rate leaves on average
0.96 misses per layer: most reads are therefore **isolated**, served at 3.0 GB/s and not at
the 5.7 GB/s of the parallel regime. The 436 MB read per token at 2.9 GB/s effective matches
that regime exactly. Grouping those misses would require knowing several layers ahead, which
the sequential dependency of routing forbids.

**The compute half, 159 ms, retains headroom, but less than the theoretical floor
suggests.** The MXFP4 GEMV reaches 47 GB/s on the bench, but that bench re-reads the same
8.8 MB expert fifty times, and it fits comfortably in the system cache: the figure is
optimistic. In production each expert is read once, cold, and the effective rate is
11.5 GB/s. The real ceiling is probably around 20 to 25 GB/s, i.e. a compute floor near 80 ms
rather than the 19 ms of the pure bandwidth bound.

Realistic total headroom on this machine: **314 → ~235 ms**, i.e. ×1.3. Not ×4.

Going lower requires reading fewer bytes, hence quantizing the dense weights, ruled out
(D-015), or a machine whose memory bandwidth and disk throughput are not an M4's.

## M-024, Compute first what is already there

The overlap of M-022 had failed for a reason the hit-rate measurement made visible all
along: **at 76 % hit, on average only one expert in four is missing.** Three are already
resident and are only waiting for the GPU, but `load(layer:experts:)` blocked on all four
before starting any compute.

Decoding now computes the resident experts first, while the missing ones are read.

### What that required of the structure

Reordering the compute would change the order of the floating-point sum, hence the outputs,
and that order would depend on the state of the cache, making the model non-deterministic.
Each expert therefore writes into **its own slot**, and the sum is then taken in the fixed
order of the slots. The compute order becomes free, the addition order stays pinned.

### An expensive trap

First version: launch the reads, then encode the resident experts. The hit rate fell from
76 to 63.6 %. Encoding is what **pins** a slot; until it has happened, reads launched in the
background pick free slots as victims, precisely the ones about to be used. Encoding must
precede launching the reads.

### Measurement

120B, 4 slots, 24 tokens:

| | ms/token | I/O | mixture | hit |
|---|---|---|---|---|
| before | 311 to 314 | 150 ms (46 %) | 159 ms (48 %) | 76.0 % |
| reads before pinning | 301 to 325 | 96 ms | 220 ms | 63.6 % |
| **after** | **284 to 290** | 105 to 116 ms | 183 to 192 ms | 69.4 % |

**Net gain: 9 %.** The 20B does not regress (median 7.68 tok/s at 4 slots).

Far from the 35 % that arithmetic alone suggested, hiding 3.3 ms of compute behind 4.2 ms
of reading should have done better. The gap probably lies in unified memory: the read ends
in a copy into RAM, which consumes the bandwidth the GPU precisely needs. Two operations
limited by the same resource overlap only partially.

## M-025, Speculative decoding: attacking arithmetic intensity

The previous fixes hid or reorganized work. This one removes some: an ordinary pass re-reads
every weight to produce **one** token; a batched pass re-reads them once to verify `n`. On
the 120B, the dense weights, attention, routers, LM head, are 2.88 GiB re-read on every
token; over a batch of four, that is one read for four.

### Exactness

The output is identical token for token, at equal seed, whether the draft is right or wrong.
Two properties guarantee it:

- **Every emitted token consumes exactly one draw**, as without speculation: the
  pseudo-random sequence is therefore the same. This is the first thing that breaks if the
  algorithm is coded naively.
- **The logits at position `P+i` are used only if tokens `P..P+i-1` were accepted**, that
  is, only if the hypothesis under which they were computed held.

The first token is drawn *before* the batched pass: if the draft is wrong from the start, we
fall back on an ordinary step having spent nothing.

Four tests cover equivalence under both sampling modes, with correct, partially wrong and
nonsensical drafts. A faulty verifier would not crash, it would produce plausible, wrong
text.

### Where drafts come from

Pattern search in what has already been written: we look for the last occurrence of the last
three (then two) tokens and propose what followed. Zero cost, zero memory.

A second model would not do: the 20B is only 4.5 times cheaper than the 120B, and it would
need to be ten.

### Measurement

A copy task on the 20B, the favourable case, where the answer repeats the prompt:

| | tok/s |
|---|---|
| without speculation | 5.79 / 6.21 / 6.13 |
| **with** | **7.55 / 6.89 / 6.52** |

Median 6.13 → 6.89, i.e. **+12 %**. All three runs with exceed all three without, which is a
clear signal despite the usual ±30 % variance.

**On a prompt with no repetition the gain is nil**, the patterns are not found, no draft is
proposed, and decoding is exactly as before. The gain therefore depends on usage: high for
summarizing, rewriting, code, and questions about an attached document; nil in open-ended
conversation.

## M-026, Q8 on the dense weights: the per-position gate passes, the decision does not

D-020's gate, run without writing a kernel, a disk format or a repacker path.
`Q8.simulateInPlace` quantizes then dequantizes the resident weights in memory, so the
existing `bf16_gemv` reads exactly the values a real Q8 path would give it. Both runs use
`--reasoning high` on ten prompts with checkable conclusions
(`Tests/Fixtures/reasoning-prompts.txt`), greedy throughout, the candidate forced onto the
reference's tokens so that every position asks the same question.

| | positions | top-1 agreement | mean KL | worst KL | dense read/token |
|---|---|---|---|---|---|
| 20B, 512 tokens | 5 120 | **98.87 %** | 6.7e-4 nats | 4.0e-2 | 2.27 → 1.20 GiB |
| 120B, 256 tokens | 2 560 | **98.59 %** | 9.2e-4 nats | 3.5e-2 | 2.86 → 1.52 GiB |

**The 120B does not degrade more than the 20B**, despite a dense part that is
proportionally heavier. That was the open question, and the answer is no.

**Not one of the 94 changed positions was held with conviction.** The reference's own
probability for its pick, at the positions that moved, never exceeded **0.527**, it was
already hesitating between the two tokens. A different summation order would flip them just
as well.

### Why this does not settle it

Seven of the changed positions are **digits**, not stylistic choices:

```
20B   prompt  4, token 511   "236" (p=0.333) → "237" (p=0.332)
20B   prompt 10, token 445   "3"   (p=0.527) → "1"   (p=0.469)
20B   prompt 10, token 225   "0"   (p=0.487) → "300" (p=0.484)
120B  prompt  8, token 254   "100" (p=0.514) → "102" (p=0.485)
120B  prompt 10, token 135   "300" (p=0.506) → "0"   (p=0.487)
```

Teacher forcing is what makes the comparison attributable, each position is asked the same
question, and it is also what hides the consequence: the candidate is pushed back onto the
reference's path immediately, so we never observe whether a flipped digit would have
propagated to the conclusion.

**The measurement therefore answers "do the distributions move?" (barely) and not "does the
answer change?"** D-015 asks for the second: *outputs stay equivalent on a serious
evaluation*. That requires letting both models generate **freely** and comparing final
answers against known-correct ones, a different experiment, not a longer version of this
one.

Until then D-015 stays closed, and the 47 % stays unclaimed.

### An unexplained hang

One earlier 20B run wedged at ~33 minutes inside `encodeSingleExpert`, waiting on an expert
read, with zero CPU consumed over three samples two minutes apart. The binary had been
rebuilt underneath the running process, which is enough to invalidate the run and enough to
prevent attributing the hang. Worth watching for: if a read can fail to complete without
raising, it can strand a user mid-generation, and no timeout currently bounds that wait.

## M-027, Q8 on the dense weights: built, measured, removed

M-026 cleared the quality gate. The implementation that followed, split-layout quantizer,
two Metal kernels, install-time conversion, a precision-aware layout, was then measured and
**reverted**. What follows is why, so that the next person tempted by the same 66 % figure
does not spend the same week on it.

### The arithmetic that misled me

D-020 recorded, correctly, that the dense weights are **66 % of the bytes read per token**.
I concluded that halving them would buy 30 to 40 % of throughput. That inference is wrong, and
the per-token breakdown says so plainly:

| pass | ms/token | share |
|---|---|---|
| cb1 attention + router | 1.3 | 1 % |
| I/O reading the experts | 12.0 | 10 % |
| **cb2 mixture of experts** | **90.1** | **76 %** |
| LM head | 14.5 | 12 % |

The dense part is 66 % of the **bytes** and **13 % of the time**. Experts go through the SSD
and an ALU-heavy MXFP4 decode; their cost in seconds far exceeds their cost in bandwidth.
Reasoning in bytes and concluding in seconds is the whole of the error.

### The kernel did not convert bytes into time either

`q8_gemv` reads 47 % fewer bytes and ran **7 %** faster than `bf16_gemv` (13.5 ms against
14.5 on the LM head). Two shapes were wrong before that, both instructive:

- reading `char4` issued eight 4-byte loads per block where BF16 issues four 16-byte ones,
  the byte saving went into instruction issue;
- widening the load to a whole block halved the unit count to `cols/32`, and since the
  threadgroup width derives from it, the kernel launched **96 lanes against BF16's 256**.

Even correct, the GEMV is not weight-bound: for 16 bytes of weights a lane loads **64 bytes
of activations**, identical in both kernels. Those loads dominate, and no weight format
touches them.

**Net measured: +3.5 % end to end**, of which the dense path accounts for about 1 %.

### The memory argument, and why it did not save it

Q8 does free ~1 GiB on the 20B (2.27 → 1.21 GiB resident). The obvious next step is to spend
it on expert slots. Two findings closed that door:

1. **`MemoryBudget` never learned about precision.** It sizes from `config.residentBytes`,
   the BF16 figure, and picked the same 4 slots either way. The freed gigabyte was never
   allocated to anything, so the paired comparison, which held slots equal, could not have
   shown a benefit even if one existed.
2. **More slots is not faster.** Measured on the 120B: 16 slots per layer gives **2 tok/s at
   ~10 GB**, against 3.2 tok/s at 6.28 GiB with 4. Past a point the footprint evicts the
   mapped resident weights and they are re-faulted every token. This is D-012 measured again
  , minimizing memory is the goal, not filling the ceiling, and M-018 already recorded the
   same shape at eight slots.

If more slots do not help, freeing memory to buy more slots cannot help either.

### What stays

The code is gone; the numbers above are the point of the exercise. D-015 stands unchanged,
and now for a second reason: quantizing the dense weights is not only a quality risk, it buys
almost nothing on this architecture.
