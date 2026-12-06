# Hydra

Run large mixture-of-experts models on a Mac that cannot hold them, **without quantizing them
into stupidity**.

A mixture-of-experts model activates a small fraction of its weights for any given token. The
rest have no reason to occupy memory. Hydra keeps the whole expert pool on SSD, holds a few
experts per layer in a slot cache, and memory-maps everything else. What is loaded is what is
used.

The weights are the publishers' own, decoded bit for bit. Nothing is requantized to make it
fit.

| Model | On disk | Resident | Share | Decode |
|---|---:|---:|---:|---:|
| Qwen 4 35B-A3B (Q4) | 33.0 GiB | 1.5 GiB | 5 % | 10 to 14 tok/s |
| Qwen 3.6 35B-A3B (Q4) | 18.2 GiB | **0.87 GiB** | **5 %** | 8 to 14 tok/s |
| Qwen 3.6 35B-A3B (Q8) | 34.3 GiB | 1.34 GiB | 4 % | ~5 tok/s |
| Hy-MT3 30B-A3B (Q6), translator | 22.8 GiB | 1.28 GiB | 6 % | ~4 tok/s |
| Gemma 4 26B-A4B (Q4) | 14.6 GiB | 1.83 GiB | 13 % | 8.0 to 8.6 tok/s |
| Gemma 4 26B-A4B (BF16) | 48.1 GiB | 3.69 GiB | 8 % | 1.6 to 2.4 tok/s |
| GPT-OSS 20B | 12.8 GiB | 2.74 GiB | 21 % | ~9 tok/s |
| GPT-OSS 120B | 60.8 GiB | 6.28 GiB | 10 % | 2 to 3 tok/s |

Time to first token on a 1560-token prompt: **34.5 s** for Qwen Q4 and **43.4 s** for Gemma Q4,
down from 59.7 and 61.5 in 0.3.0. A conversation continuing from where it left off pays a
fraction of that, because only the tokens not already cached are processed (M-048).

Measured on a 24 GiB M4 MacBook Pro at the application's default settings. Your numbers will
differ: throughput on this hardware moves 20 % with thermal state alone, which is why every
comparison in `docs/02-MEASUREMENTS.md` is run against a control built and timed beside it.

## Reading the speed numbers

Two numbers matter and they behave very differently.

**Decode** is the rate above, the speed at which words appear once they start. It is steady.

**Time to first token** is the wait before that, and it is proportional to **the tokens that
are not already in the cache**, not to the length of the conversation. A turn that continues a
long chat is fast because only your new message is processed. A fresh paste is slow because all
of it is new. Measured on Gemma 4 Q4:

| what | prompt | processed | wait |
|---|---:|---:|---:|
| fresh 800-token paste | 800 | 800 | 25.4 s |
| the next turn of that conversation | 830 | ~30 | 4.2 s |

Both rows are the same model on the same machine, seconds apart. The second is what normal use
looks like. The first is what a benchmark measures if it always starts a new conversation, and
it is the number most easily quoted out of context, including by us: earlier releases of this
file gave it as *the* time to first token, with no mention that continuing a chat costs a
sixth of it.

Hydra shows the processed count next to the timer on every answer, so the wait is never
mysterious.

## How it works

The expert pool lives on SSD. A bounded, LFU-evicted slot cache holds a few experts per layer;
dense weights stay memory-mapped.

How many experts to keep depends on the model, and the answer differs in sign. On Gemma 4 a
miss costs a copy from the OS page cache, about 0.28 ms, and every miss stalls the GPU, which is
waiting for that expert. Going from 8 slots a layer to 32 makes decoding 25 % faster for 2.2 GiB
more memory. On Qwen 3.6 no slot count beats the minimum, and from 64 up it gets slower. On
Qwen 4, which speculates, 32 slots are about 7 % faster than 8: a verification reuses what the
cache holds and copies only the rest, and past 32 the gain stops. On
GPT-OSS 120B, which does not fit in memory, thirty-two slots (14.2 GiB) are slower than four
(1.78 GiB), because the process cache pushes out the page cache that was serving misses
cheaply. Hydra loads each model at its own measured count, 32 for Gemma and Qwen 4 and the
minimum for the others, and the setting stays exposed for anyone who wants to trade memory for
speed.

Prompt processing runs a chunk of tokens through each layer together, so an expert is read once
for the whole chunk rather than once per token that wanted it, and the projections are
matrix-matrix rather than one matrix-vector per token. Every batched kernel is the single-token
one with the token index moved onto the GPU's grid, at the same thread count and the same
reduction order, so processing a prompt in bulk agrees with feeding it one token at a time
**exactly**. A test asserts equality, not a tolerance.

## Installing

Requires **macOS 26 or later** on Apple Silicon.

1. Download `Hydra-x.y.z.dmg` from the releases page.
2. Open it and drag Hydra into Applications.
3. **macOS will refuse to open it the first time.** See below.

### First launch

Hydra is *ad-hoc signed*: it is not notarized by Apple, which requires a paid developer
account. macOS therefore warns on first launch and you must allow it explicitly once:

1. Double-click Hydra. macOS refuses and offers to move it to the Trash. **Click "Done".**
2. Open **System Settings, Privacy & Security**.
3. Scroll to the message about Hydra and click **"Open Anyway"**.
4. Confirm.

Or, in one command:

```bash
xattr -d com.apple.quarantine /Applications/Hydra.app
```

This warning does not mean the app is unsafe. It means Apple has not vetted it. If you would
rather not run anything you did not build yourself, building from source is one command and the
instructions are below.

### The models

Models are not bundled. Hydra downloads them from Hugging Face and converts them into its own
layout on the fly, never holding more than 51 MiB in memory while doing so. Start an install
from the sidebar.

Currently available: **Qwen 4 35B-A3B** in the 4-bit MLX build, with its own prediction
layer, **Qwen 3.6 35B-A3B** in the 4-bit and 8-bit MLX quantizations,
**Gemma 4 26B-A4B** in Google's BF16 release and in the 4-bit MLX quantization, **GPT-OSS
20B and 120B** in OpenAI's published MXFP4, and **Hy-MT3 30B-A3B**, a translator, in a 6-bit
MLX build. DeepSeek is planned.

The two Qwen builds trade the other way round from what the names suggest. 8-bit is not the
smaller option: it is 34 GiB against 18 on disk, 2.4 GiB resident against 1.4, and it reads
twice the bytes a token. It buys accuracy, not memory. 4-bit is both the smaller and the faster
build, and the trade is quality.

Qwen is also the first architecture here that is not attention throughout. Three layers in four
are a linear recurrence (Gated DeltaNet) whose memory is a fixed-size state rather than a
growing key/value cache, which is why it holds the smallest resident share in the table and why
a long conversation costs it almost no extra memory: 1546 MiB at 1.4k tokens against 1558 MiB at
21k.

**That buys memory, not speed.** Its remaining ten attention layers have no sliding window, so
each of them reads the whole conversation on every token, and that is what makes long
conversations slow rather than the recurrence (`docs/02-MEASUREMENTS.md`, M-067).

Most of that cost was the attention kernel launching one threadgroup a query head, sixteen of
them, however long the conversation was. Splitting the keys across threadgroups as well is worth
**+42 %** on Qwen's decode at 21k tokens, +25 % on Gemma at 8k and +9 % on GPT-OSS, each measured
against its own control alternating over one shared context (M-068). Qwen's decay between 1.4k and
21k goes from 56 % to 41 % on the same pair of runs.

What remained was not the launch shape. Eight query heads share each key/value head, and every one
of them read those bytes for itself, so seven eighths of what the kernel moved was a re-read: 8.4
GB/s of useful bytes on a machine that reads 100. One threadgroup now loads a key row once and
uses it for four query heads, which is **+25 %** on Qwen's decode at 21k tokens, end to end
(M-078).

Grouping also moved a parameter that had been settled since M-068. Fewer threadgroups means the
machine is short of work rather than short of bandwidth, so the best number of key chunks went
from two to thirty-two, in the opposite direction, and the old default would have left a third of
the win in place.

The one thing the recurrence gives up is that it cannot be rewound to an arbitrary point, so
Hydra checkpoints the state at each turn boundary and a follow-up question resumes from there.

### Qwen 4

**Qwen 4 guesses ahead, and the guesses are checked, not trusted.** It ships a multi-token
prediction layer: one extra layer that reads the model's state and guesses the next few tokens.
Hydra runs the guesses through the full model in one batched pass and keeps every token the
model itself would have drawn, so the output is the same as without guessing, only sooner. On
this machine that is about 10 % faster: 10.7 tok/s against 9.7 on the same prompt, more on
predictable text such as a translation. Published figures for this kind of guessing are closer
to twice as fast; the difference is that here a check costs about 40 ms a token, because each guessed token chooses
experts that have to be copied in, where a machine that holds the whole model pays almost nothing
(`docs/02-MEASUREMENTS.md`, M-080 to M-083).

The Hugging Face build Hydra installs from leaves the prediction layer out, so Hydra fetches
those 76 tensors, 0.5 GiB, from a second published conversion and installs them beside the model.
The rest of that repository is a duplicate of the model and is not downloaded.

It is otherwise Qwen 3.6's architecture with three additions, all run on the same blocks: four
parallel residual streams mixed at every layer instead of one, an "engram" of about 20 billion
parameters, sixteen hash tables looked up by the last few tokens, which stays on disk (10.7 GiB)
and is read a few rows a token, and an indexer that lets the attention layers read only the 2048
most relevant past positions in a long conversation. Its dense weights are 8-bit, which is why
it holds more memory than Qwen 3.6 at the same expert width.

Qwen 4 keeps **32 experts a layer** in its cache by default, against Qwen 3.6's eight. A check
reuses whatever the cache holds and copies only the rest, so a larger cache is about 7 % faster
up to 32 and no faster beyond it (M-083).

### Images

**Qwen and Gemma both read pictures.** Attach one and ask about it; the chip shows what it will
cost in tokens before anything is decoded, read from the file's header.

The two price an image differently. Qwen's budget is a fixed ceiling of 1024 tokens and shows a
3072x2304 photograph at 1152x864. Gemma's count follows the picture's shape, and at its shipped
budget it shows the same photograph at **1296x960**, larger, and reaches its first token nine
seconds sooner. It also scales a small picture **up** rather than leaving it alone.

Gemma's resolution is one of five its checkpoint accepts. `docs/02-MEASUREMENTS.md` M-075 prices
all of them; the smallest answers in six seconds and the largest shows 1824x1344.

Each tower, 851 MiB for Qwen and 1088 MiB for Gemma, runs on the GPU and is loaded only when a
picture is actually sent. An
image is bounded at **1024 tokens**, which puts a 4032x3024 photograph at 1152x864: nothing is
refused at that setting, images are scaled into it, and the cost is detail rather than access.
The bound is low because the tower's attention kernel is slow rather than because the model wants
it that way (`docs/02-MEASUREMENTS.md`, M-070), and it should rise when that is fixed.

A conversation carrying an image reprocesses its prompt each turn instead of resuming from the
previous one. Text conversations are unaffected.

Its decode range is wide because this machine's is: the same build on the same prompt returns
anywhere from 8 to 14 tok/s depending on thermal state, which is why the table gives a range and
why nothing in `docs/02-MEASUREMENTS.md` is claimed from runs that were not interleaved with
their own control.

### Searching the web

**Off unless you turn it on, per conversation.** Hydra's premise is that the model runs on your
machine and your conversation does not leave it. A web search sends your question to a company.
That is a defensible trade and it should be made knowingly, so the switch is per conversation,
the provider is named on the panel, and nothing is sent until you ask.

You bring the key. [Tavily](https://www.tavily.com/) gives a thousand searches a month without a
card, and Hydra keeps the key in your keychain, never in the conversation file. No free tier in
this market survives being shared between everyone who downloads a build, which is why the app
does not ship one.

**Snippets, not pages.** This machine reads about 40 tokens a second, so a full page costs a
minute of waiting before the model writes a word and eight snippets cost seventeen seconds. A
search adds roughly twenty seconds to a turn, about what a picture costs. The block is budgeted
in tokens through the loaded model's own tokenizer, and the sources are listed under the answer
with what they cost to read and how many did not fit.

**A searching Qwen turn does not think, and the interface says so.** Qwen 3.6 is unreliable when
it reasons at length: it repeats itself, and it argues with search results about whether the things
they describe exist. Every failure measured was inside the reasoning block and none was in the
answer, so a searching turn is asked for a query directly, handed the results, and writes the
answer without deliberating. `docs/02-MEASUREMENTS.md` M-077 has the numbers, including the four
things that did not work.

That is a workaround and not a cure. **A thinking turn that does not search can still repeat
itself**, and roughly one searching turn in sixteen still shows a visible repeat. If an answer
comes out wrong in that way, regenerating it draws a different sample.

**Two models, two ways.** Gemma is offered the search tool and decides when to use it: ask it
something it knows and it answers without searching, ask about something recent and it searches
once and cites what it read. It keeps its reasoning while doing so. Qwen is not offered the
choice, for the reason above, and searches on every turn instead.

GPT-OSS has no search yet; the switch is disabled for it.

### Translating

**Hy-MT3 is a translator, and the app treats it as one.** Tencent's Hy-MT3-30B-A3B, in its
6-bit MLX build, translates between 102 languages. Load it and the composer swaps the reasoning
and search controls for a target language and a glossary. Each message is translated on its own
in the model card's own request template, so pasting a paragraph and getting a paragraph back is
the whole interaction. The glossary takes one `source = target` a line and pins those renderings,
which is the card's terminology intervention.

From the command line:

```bash
hydra translate --to el "The museum opens at nine in the morning."
hydra translate --to ja --term "Hydra=ハイドラ" < notes.txt
```

It runs on the Qwen machinery with a different router, a dense first layer and 6-bit weights;
`docs/01-DECISIONS.md` D-028 has what differs and why.

### Where models are stored, and how to remove them

Models live under your user account, not inside the app bundle:

```
~/Library/Application Support/Hydra/Models/
```

That is deliberate: upgrading the app must not cost you a 60 GiB re-download.

**It also means dragging Hydra to the Trash leaves the models behind.** macOS runs no code when
an app is deleted, so no application can clean up after itself. This is a limitation of the
platform, not an oversight. Uninstall models from Hydra's sidebar before deleting the app, or
remove the folder yourself:

```bash
rm -rf ~/"Library/Application Support/Hydra"
```

That folder also holds `conversations.json`, your chat history.

## Building from source

```bash
git clone https://github.com/Neojarred/Hydra.git
cd Hydra
./Scripts/build-app.sh
open .build/release/Hydra.app
```

Xcode (or the Command Line Tools) is required to compile the Metal kernels.

Tests:

```bash
./Scripts/test.sh
```

They cover bit-exact MXFP4 decoding against OpenAI's reference, GPU against CPU equivalence for
every operator, byte-exact checkpoint reconstruction, the equivalence of speculative decoding
with ordinary decoding, and the equivalence of batched prompt processing with token-by-token
decoding.

## Documentation

`docs/02-MEASUREMENTS.md` holds every measurement, **including the negative results**. The
optimizations that were tried and did not pay are recorded with the reason why, alongside the
ones that did, and so are the times a conclusion was drawn from a benchmark that turned out to
be measuring something else. If you are working on something adjacent, that file is probably
the most useful thing here.

`docs/01-DECISIONS.md` records the trade-offs, including the one that defines the project:
never quantize the dense weights, even when it would be faster. A model made stupid is not a
model that runs.

`docs/00-FEASIBILITY.md` is the phase-0 study: what the machine actually measures, what the
checkpoints actually contain, and the throughput estimate made before any runtime code existed.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.

Apache 2.0 rather than MIT for a specific reason: inference is a patent-dense area, and Apache
grants an explicit patent license from every contributor, with termination if you sue over
patents on this software. MIT is silent on patents. It also matches the license of the models
Hydra runs.

Model weights are not distributed here and remain under their own licenses.
