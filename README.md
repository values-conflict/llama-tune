# llama-tune

Benchmarks combinations of llama.cpp server options on a fixed model and
reports the results per context depth, so you can find the fastest
configuration for the hardware you are running on.

Built for a specific setup: an AMD HX 370 (Zen 5, Radeon 890M iGPU, unified
memory) running `llama-server` with Vulkan, but the tool is generic - any
model, any build, any set of flags.

## The GPU's power budget changes your results (and what `run` does about it)

On an APU the GPU shares a package power budget with the CPU, and the
firmware spends it in two stages: a boost allowance when a load starts, then
a lower sustained limit.  Measured on the HX 370 (Inkling-2, back-to-back
15k-token requests, power and clock sampled every 2 s):

| time under load | package power | GPU clock | pp / tg |
|---|---|---|---|
| first 2-4 min | 45 W | 2400-2640 MHz | 120 / 12.6 t/s |
| after that | 28 W | 1630-1880 MHz | 103 / 10.7 t/s |

The edge temperature sat at 60 C the whole time, so this is a power limit,
not heat.  The 15% drop is the same request on the same config.  The boost
is the right behavior for everyday use (short prompts and quick replies
finish inside it), but it is poison for a benchmark: a candidate that starts
cold is measured at the boost, one that follows another at the sustained
limit, and the order decides the ranking.  The same flags scored 15.29 and
12.91 t/s at 4k (2313 and 1646 MHz), then 9.343 and 9.378 at 65k once both
ran at ~1800 MHz.  Screening ranks by those numbers, so it inherits the
error.

The boost allowance also earns itself back while the GPU idles, roughly a
second of boost per second of idle (30 s idle gave ~45 s of boost, 120 s
gave ~100 s).  A candidate restart is an idle gap, so warming up once at the
start of a sweep would not be enough.  Instead, `run` warms the GPU before
every measurement it starts: after each server comes up (tier 2) and before
each `llama bench` (tier 1; the warm-up is a bench with the same flags, and
reloading the model afterwards does not earn the boost back).  The warm-up
puts real load on the GPU while watching the package power, and stops when
the power has dropped from its peak and held steady for 30 s, about 4
minutes into a cold start (measured: 4m26s, boost plus model load) and
about 50 seconds when the previous candidate just left the GPU in the
sustained state:

    [baseline] GPU warm-up: peak 52 W, settled at 29 W after 4m26s

Once a warm-up has shown where the machine settles, later ones stop as soon
as the power is steady there, and the level is kept between runs (below), so
even the first warm-up of a sweep started on a warm machine ends at once.
Without that, a sweep that starts while the GPU is already at the sustained
level (the one before it just ended) has no drop to wait for and runs to the
cap: 8 minutes in a measured back-to-back pair.  Hardware with no boost never
drops either, so its first warm-up runs to the cap (`warm-up: still at 45 W
... no drop seen`) and the rest stop quickly.  Every measured row then runs in the state a long
prefill or an agent session actually gets, which is the state worth tuning
for.

    -gpu-warm auto|off|CAP    default auto: on where amdgpu reports power
                              (otherwise off), at most 8m per warm-up;
                              give a duration to change the cap

`run` records the clock next to every tier-2 row (`gpu_mhz`, `gpu_temp_c` in
run.json, the last two columns of results.tsv) so you can check: the clock
should sit near its sustained value from the first row to the last.
`report` does this check for you: any tier-2 row whose clock is more than
10% from the median of the candidates measured at the same depth gets a note
under the table, and `run` prints a warning when it finishes.  The
comparison is per depth, and needs three candidates at that depth to have a
norm, because even the sustained clock creeps up with depth (1627 MHz at 1k
to 1862 at 65k, the same for every candidate).  A flagged row was measured
in a different power state (a boost longer than the warm-up cap, or
`-gpu-warm off`), so its tg may not compare with the others.

The warm-up has a price: about 4.5 minutes once on a cold start, then about
50 seconds per server start and per `llama bench` (measured on Inkling-2).
A deep sweep that takes hours does not notice; a short one does (half of a
16-minute, three-candidate test was warm-up).

Qwen3.8-27B decode is memory-bound and barely notices any of this (5.2 t/s
at 2277 MHz, 5.15 at 1729), so a dense model sweep can use `-gpu-warm off`.
MoE models like Inkling-2 are the ones that need it.

**What a run records about the machine.**  A result is only comparable with
another from the same machine in the same power state, and the numbers alone
do not say which.  So `run.json` carries a `hardware` block, and the report
prints it:

    - hardware: AMD Ryzen AI 9 HX 370 w/ Radeon 890M, 24 logical CPUs, 30.5 GiB, kernel 6.12.107+deb13-amd64
    - gpu device: amdgpu 1002:150e (rev c1), 0.5 GiB VRAM + 29.0 GiB GTT, shader clock 600-2900 MHz, perf level auto
    - power budget: boost to 51 W for about 3m56s, then 29 W sustained (measured)

The budget is what the warm-up saw: the peak, where the power settled, and
about how long the peak lasted.  `compare` warns when two runs came from
different hardware or saw sustained power more than 12% apart, and resuming a
run on another machine warns too (its old rows and the new ones stay together).

**The state file.**  Each machine's budget is kept between runs in
`<user cache dir>/llama-tune/state.json` (`~/.cache/llama-tune/` on Linux;
`LLAMA_TUNE_STATE` points it elsewhere), one entry per machine with its
hardware and budget.  A machine is its CPU model and its GPU's PCI ids,
revision and subsystem (the same chip in another board is another machine);
memory and kernel are not part of it, so upgrading either does not forget the
budget.  An entry is written only when a warm-up watched the power fall from a
peak: a flat trace proves nothing, since it could be a boost plateau, and
keeping that would teach the next sweep to measure inside the boost.  An entry
is replaced each time a warm-up sees the fall again and dropped when the stored
level never shows up (the machine's budget changed, say a different power mode
in the BIOS), and the run says so.  It is only a cache: if it cannot be read or
written `run` prints a note and carries on as if it were empty, and deleting it
costs one slow warm-up.

Not covered: within the sustained state decode runs ~100 MHz below prefill,
so the clock wobbles ~5% between phases of one request.  Pinning the clock
below the sustained floor removes that too, but it is a root-only host
change that lowers every number, so this tool does not ask for it.

## Commands

    llama-tune scan <model> [model...]
        Inspect a gguf (or an hf ref like org/repo:quant): arch, layers,
        trained context, GQA ratio, MoE, quant, MTP support, and the
        projected KV cache size at 32k/131k/262k for q4_0 kv (an upper
        bound for sliding-window models, which `scan` says when it
        applies; `plan` measures the real size instead).
        hf refs are downloaded via `llama download` first (a no-op if the
        file is already in the cache).

    llama-tune run -config sweep.ini -dir run-1 [flags]
        Run the sweep. Writes run-1/run.json, results.tsv, results.md and
        one log per candidate/phase. Ctrl-C / SIGTERM stop it cleanly and
        keep everything measured so far.

    llama-tune report -dir run-1
        Re-render results.md/tsv from run.json and print the summary.

    llama-tune plan [flags]
        Generate a sweep config from the model and the local hardware.
        Scans the gguf (MTP, MoE, trained ctx), probes each kv cache
        type with `llama fit-params`, really loads the model a few times
        to read its actual buffer sizes (see "load probes" below), reads
        the CPU topology, and emits an .ini on stdout ready for `run`.
        Progress goes to stderr, so `llama-tune plan ... > sweep.ini`
        works. Flags: -ctx, -margin, -os-reserve, -min-ctx, -mem MiB
        (plan against this much memory instead of the detected amount),
        -probe-ubs 256,512,1024, -probe-timeout, -no-load-probe.

    llama-tune emit -run run-1 [flags]
        Print the winning candidate of a run as a models.ini section
        (the router's config format) ready to paste: flags resolved
        through the inherit chain. Numbers are only ever compared like
        for like: within one phase (-phase t1|t2, default t2 when the
        run has tier-2 rows - llama-bench and live-server numbers are
        different measurements) and at one depth. By default that is the
        deepest depth every candidate measured; with -depth N only the
        candidates that have a row at exactly N take part, and the
        others are listed on stderr. Rank by -metric tg (default) or pp;
        -candidate NAME prints a specific candidate instead. The block
        starts with the model (hf = ..., or model = ... for a local file)
        so -section can rename it, and leaves out the tuning of a
        speculator the winner does not use (spec-ngram-mod-* under
        spec-type = none, spec-draft-* under ngram-mod). It holds only what
        the sweep configured: sampling, reasoning and the like are not
        benchmarked, so merge them in from your existing block.

    llama-tune compare <runA> <runB>
        Align two runs cell by cell (same candidate + depth) and print
        the deltas. This is the v3-vs-v4 story: run the same sweep with
        two differently-compiled llama.cpp trees, then compare.

run flags:

    -config FILE        sweep config (required)
    -dir DIR            output directory (default: run-<timestamp>)
    -llama-bin PATH     the unified llama binary (default: llama)
    -only a,b,c         only run these candidates
    -skip a,b,c         exclude these candidates (inverse of -only)
    -phases t1,t2       t1 = llama-bench matrix, t2 = live server (default: both)
    -t1-timeout DUR     wall-clock bound per `llama bench` process (default: 8h,
                        0 = none); a hung GPU driver otherwise blocks the
                        sweep indefinitely
    -t1-stall DUR       kill a `llama bench` whose log has not grown for this
                        long (default: auto = 30 min plus the deepest depth
                        prefilled at 15 t/s; off = disabled)
    -gpu-warm CAP       before measuring each server/bench, load the GPU until its
                        power settles out of the firmware boost (default: auto =
                        on where amdgpu reports power, 8m cap; off; or a cap)
    -screen DEPTH       tier-2 screening, see "Making a sweep faster"
    -promote N          with -screen: at most N candidates go deeper (default 3)
    -promote-margin F   with -screen: ... those predicted within F of the best
                        (default 0.10)

Everything goes through the unified `llama` binary: `llama bench` for
tier 1, `llama serve` for tier 2, `llama download` to get models on disk.

## How a sweep works

Two phases, per candidate:

- tier1 (llama-bench): no server, no spec decoding. Runs pp + tg tests at
  each configured context depth, at shallow depths (4k to 16k in a planned
  config). It is for what a server run cannot isolate: the prompt-processing
  knobs (batch and ubatch size, which have no tier-2 candidates of their own),
  kernel-level switches such as flash attn, the thread count, and the reference
  everything else is compared with. It is not where the tg-vs-depth curve is
  measured: on Qwen its tg agreed with tier 2's within 1-2% while a clean
  clock held, and a ladder to 64k prefills every depth again for numbers tier 2
  already has. Candidates that only change the curve (the kv cache types) skip
  it (`tier1 = no`), and candidates that use speculative decoding are skipped
  here and only measured in tier2. Its pp is also a different number from
  tier 2's: llama-bench times one 4096-token chunk at the depth, while a
  server request times a whole prefill from empty (the average over it), and
  on Qwen the first read 14-16% lower.
- tier2 (live server): starts llama-server with the candidate's full flag
  set (this is where spec decoding, jinja, prompt cache, etc. are tested),
  waits for /health, sends a warmup request (shader compilation), then one
  request per depth: a generated source file of ~depth tokens (see
  "The tier-2 prompt"), generating `gen` tokens. Reads back the server's own `timings`
  (prompt_per_second, predicted_per_second, draft_n, draft_n_accepted).
  Prompts are unique per (depth, repeat) so the server prompt cache never
  serves a repeat, and byte-identical for every candidate. With `repeats = N` the N requests at a depth are
  averaged into one row (mean pp and tg; draft counts are pooled, so the
  acceptance rate is over all drafted tokens). A depth is only recorded
  once all its repeats completed.

On amdgpu, each row (tier 1 and tier 2) also records the shader clock and
temperature when its measurement finished (`gpu_mhz`, `gpu_temp_c` in run.json,
the last two columns of results.tsv; absent on other hardware).  For tier 2 that
is the moment the request finished.  llama-bench only prints at the very end,
so the tool reads the GPU while it runs and dates each test by the bench's
progress markers: a tier-1 row's clock is the one its tg test ended at, to
within a second. Read them next to the tg:
on Inkling-2 the decode rate follows the clock (r = 0.95 over 26 requests,
about 2% of tg per 100 MHz) and the clock depends on what ran just before -
the same request decoded at 11.9 t/s on a cool GPU (2641 MHz) and 10.2 t/s
right after two minutes of prefill (1895 MHz), with a spread of only
0.2-0.3% within either condition. So a candidate's position in the sweep can
move its number by more than the knob being tested (the cause is the
power budget described at the top, which `-gpu-warm` works around). Qwen's dense decode is
memory-bound and barely notices (5.2 t/s at 2277 MHz, 5.15 at 1729).

Each run directory carries a manifest: model, llama.cpp build (number +
commit, captured from the tool output/logs), config text, and results.
`compare` relies on candidate names + depths lining up between runs.

### The tier-2 prompt

What tier 2 sends has to be generic (no corpus, nothing tied to a model), repeatable (the same bytes for every candidate and every re-run), and close enough to real work that speculative decoding gets a fair test, because n-gram speculation is only as good as the overlap between what the model writes and what is already in context.

The prompt is a Go-looking source file generated from a fixed seed (`promptgen.go`).  It has the shape of real code: a handful of function forms that repeat inside the file, with names that recur.  The names are made from syllables drawn from a stream seeded by `(depth, repeat)` and nothing else, so every candidate measuring a depth sends identical bytes, a re-run sends the same bytes again, and the stream is a hand-written splitmix64 because `math/rand` does not promise to stay the same between Go versions.  The depth is met through the server's own tokenizer (`/tokenize`): the invented identifiers cost about 2.3 characters per token, so a character budget would land far off.  Without `/tokenize` it falls back to that ratio and the row records the true `prompt_n`.

`task` in `[tier2]` is what the prompt ends with.  `continue` (the default) stops after a function and the model writes more of the file, which is what an agent mostly does.  `copy` ends by asking for the file again from its first line, the best case for n-gram speculation.  The prompt version and the task are part of the fingerprint, so a run measured with another prompt is measured again on resume instead of being compared with.

Why not one repeated sentence, as the first version did: ngram-mod keeps one table of tokens shared by every request and never clears it, so each request's acceptance depended on the ones before it.  On Inkling-2 the same 8k prompt drafted 35 tokens (12 accepted) on a fresh server, none with a different header digit, 53 (1 accepted) after a 1k request, and 58 (all accepted, 3.6x the speed) the second time it was sent.  With per-request-unique files that is gone: the same ladder run forward and in reverse drafts and accepts exactly the same tokens at every depth, a request on a fresh server matches the same request in the middle of a ladder, and a re-run is identical (the tg moves only with the clock).

What it does not give you is a smooth curve.  How much of the file the model reproduces depends on which functions it writes: four different 4k files accepted 16%, 38%, 18% and 24% of their drafts, and the same two 8k files in the `copy` task accepted 51% and 99%.  So an n-gram row is a fair way to rank candidates against each other, since they all get the same file, and it is a noisy sample of "continuing code" that you should not extrapolate (screening never does) or read as your own workload's speed.  Raise `repeats` to average over more files.

### Making a sweep faster

Nearly all of a tier-2 sweep is prefill at the deepest depths. On
Qwen3.8-27B (HX 370, Vulkan) one candidate takes 4.7 h: the 262144 depth
alone is 3.0 h (64%) and the top two depths 86%; the 64-token decode is
noise. Most candidates are one-knob variants that a shallow measurement
already ranks, and time per token is very nearly linear in depth (attention
cost is linear in context): `1/tg` over seven depths from 4k to 262k fits a
line within 1.5%, and a line through only the four depths up to 32k
predicts 65k within 0.7%, 131k within 0.3% and 262k within 2.6% (slightly
optimistic).

That holds when the fit has enough to work with. On Inkling-2 a line through
only two depths (4096 and 16384, where tg moved 2.6%, less than the clock
state alone moves it between runs) predicted 13.48 t/s at 65536 for the
spec candidate; it measured 9.34, 31% lower (the prediction was 44% above
the measurement). Much of that miss was the clock: the leader had been
measured on a cool GPU (see the power budget at the top).  Re-run with the
warm-up on and four depths up to 16384, the fit predicted 65536 for the two
plain candidates at 7.36 and 7.37 t/s against 7.44 and 7.37 measured (within
1%).  Use at least three depths up to the screen depth - `run` warns when
there are fewer - and treat a prediction as a way to order candidates, not
as a number.

**n-gram speculation is never extrapolated.**  A candidate whose `spec-type`
is `ngram-*` (or `auto` on a model without MTP) is always taken deeper, does
not use up `-promote`, and shows `-` instead of a prediction.  Its tg is not
a function of depth: acceptance depends on which functions the model happens
to write, so four different 4k files accepted 16%, 38%, 18% and 24%.  With the
first, repeated-sentence prompt it was worse, because requests also leaked
into each other (see "The tier-2 prompt"): in one re-run the n-gram candidate's acceptance
went 0.59, 0.02, 0.15, 0.60 across the depths, the fit predicted 3.80 t/s at
65536, and it measured 9.43 (the best of the three).  Left to the fit it
would have been dropped.  Draft-model speculation (`draft-mtp`) does not
behave this way and is fitted like any other candidate.

`run -screen 32768` uses that: every candidate is measured only up to the
screen depth, then ranked by its predicted tg at the deepest configured
depth, and only the leaders are measured further - at most `-promote`
candidates within `-promote-margin` of the best, plus the config's first
candidate (the reference), plus any candidate an earlier run already took
deeper. Ranking by the *prediction* rather than the shallow number
matters: a candidate that leads at 4k but loses speed faster with depth does
not get promoted. A candidate with only one usable row cannot be
extrapolated and counts as flat.

A row measured at a shader clock far from the other candidates' at the same
depth (the clock check in the report) was measured in another power state,
so it is not on the candidate's line: it is left out of the fit, and the run
says which depth it left out.  If that would leave fewer than two depths to
fit, the row stays, because a fit through a doubtful row beats none.
Once the leaders are measured at the deepest depth, the run prints each one's
predicted against measured tg, and the candidates that stayed shallow get a
note in results.md saying what they were predicted to reach and what the
leader actually measured. A candidate predicted *above* the measured leader
is called out as one that may lead.

Resuming recomputes the decision from everything measured so far, so it is
not always a no-op: if the leader came in below another candidate's
prediction, that candidate is promoted the next time the same command runs
(on Inkling-2, `spec-ngram` at 11.38 predicted against the leader's measured
9.34). That is deliberate - the measurement is the new information - and
`-promote` only caps the first round. Tier 1 is not screened (its depths are already shallow).

After a screened run only the finalists have deep rows, so `emit` ranks at
the deepest depth *everyone* has by default and says so on stderr; use
`emit -depth 262144` to rank the finalists at the deepest depth.

The depth cost is not the only one: a stalled bench used to hold a sweep for
the whole `-t1-timeout` (8 h). `-t1-stall` watches the bench's progress log
and kills it when it goes silent for longer than the deepest legitimate
prefill could take. On Inkling-2 a thrashing bench sat for 8 h four times
before this.

## Config format

INI-ish. Top-level keys are defaults for every candidate. `[tier1]` and
`[tier2]` configure the workloads. Everything else is a candidate: a name
plus llama.cpp flags, passed through unchanged, in a stable (sorted)
order.

Booleans: a flag whose value is literally `true` becomes `--flag` and
`false` becomes `--no-flag` (`mlock = true` -> `--mlock`). For a short
list of well-known switches (`jinja`, `kv-unified`, `warmup`,
`cont-batching`, `cache-prompt`, ...) the other spellings `on/off`,
`yes/no`, `1/0` work too; on every other flag those stay ordinary values,
since plenty of flags take `0`, `1`, `on` or `off` (`cache-reuse = 0`
passes `--cache-reuse 0`). If llama.cpp has no `--no-flag` form for a
switch, leave the key out instead of setting it to `false`.

The config is validated up front: an `inherit` naming a candidate that
does not exist (a typo would otherwise benchmark the candidate without its
parent's flags), an inherit cycle, a duplicate `[section]`, or
`repeats`/`gen` below 1 is an error.

    hf = org/model:quant        # or: model = /path/to/file.gguf
    ctx-size = 262144           # defaults for all candidates
    jinja = true
    ...

    [tier1]
    depths = 4096, 16384        # context depths for llama-bench
    pp = 4096                   # prompt length for pp tests
    gen = 64                    # tokens for tg tests
    repeats = 2

    [tier2]
    depths = 4096, 16384, 65536, 131072, 262144
    task = continue             # or: copy (see "The tier-2 prompt")

    [baseline]
    n-gpu-layers = all
    threads = 12
    flash-attn = true
    cache-type-k = q4_0
    cache-type-v = q4_0
    spec-type = draft-mtp
    spec-draft-n-max = 2

    [threads-24]
    inherit = baseline          # start from another candidate
    threads = 24
    spec-type = none
    depths = 4096, 65536        # optional: override tier2 depths

Candidate-only keys: `inherit = <candidate>`, `tier1 = no`, `tier2 = no`,
`depths = ...` (tier2 override). Anything else is treated as a llama.cpp
flag, so new server flags work without changing the tool.

`spec-type = auto` is special: the tool scans the gguf for the MTP module
(the same check llama.cpp uses - the `blk.<last>.nextn.eh_proj.weight`
tensor) and picks `draft-mtp` when present, otherwise `ngram-mod` with the
same values as llama.cpp's built-in `--spec-default`. This is what makes
the config work unchanged for gemma and friends.

## A typical night

    # on the box, first time with a model:
    llama-tune scan unsloth/Some-27B-GGUF:Q4_K_XL     # what is this model?
    llama-tune plan -hf unsloth/Some-27B-GGUF:Q4_K_XL > sweep.ini  # draft config
    $EDITOR sweep.ini                              # tweak, add escape-hatch candidates
    llama-tune run -config sweep.ini -dir run-v3
    llama-tune emit -run run-v3                    # paste the winner into models.ini

`plan` computes the feasible configuration space, in three tiers:

1. **computed defaults** - ctx, kv type, threads, and the prompt cache
   (`cache-ram`). All memory math is cgroup/cpuset-aware: it reads the
   container's memory limit, cpuset, and cpu.max quota (v2 and v1), not
   the host totals. The usable cpus are the ones the kernel lets the
   process run on (the scheduler affinity mask, which already reflects
   the cpuset; a cpuset like `8-15` is read as such, not as cpus 0-7).
   ggml's own memory views are not cgroup-aware, so
   `plan` takes the *envelope* from the cgroup limits and the *size* from
   measurements: `llama fit-params` (one probe per kv type at your target
   ctx, at -lv 4 to read the "projected to use" line) for placement and
   kv, and **load probes** for everything that grows with the batch size.
   Since size is linear in ctx x slots, the whole (ctx, parallel) space
   falls out of arithmetic from those anchors.

   *Load probes.* `fit-params` does not see compute buffers that grow with
   ubatch x ctx. On Inkling-2 (24 heads, a non-standard attention) that
   buffer is ~200 bytes per (ubatch token x ctx token) - about 100x Qwen's,
   whose flash-attention path needs only a 2-byte mask - so a plan sized
   from `fit-params` asked for ctx 524288 and ubatch 1024: a 17 GiB model
   plus a ~100 GiB buffer. `plan` therefore starts the real server at two
   contexts (16384 and 4096) for each of `-probe-ubs` (smallest ubatch
   first, stopping at the first that does not load), reads the weights, kv
   and compute buffers from its log, and fits a line in ctx per ubatch.
   From that model it picks the baseline's `ubatch-size` and `ctx-size`:
   the largest ubatch that holds the full target ctx; failing that the
   default (512) cut to the ctx that fits (at least `-min-ctx`), else the
   largest ubatch that holds `-min-ctx`. The header comments show the
   fitted lines and the largest ctx per ubatch, the tier-1 ubatch ladder is
   the probed sizes whose llama-bench context fits (an unprobed 2048 is no
   longer offered), and kv-type feasibility uses the same model. It costs
   about one model load (~20 s) per probe, six by default. If a build logs
   buffers in another format, or nothing loads, `plan` says so and falls
   back to the `fit-params` projections (`-no-load-probe` skips them).
   The probes run with flash-attn on; the `no-fa` section is flagged as
   optimistic because the compute buffer is larger with it off.
2. **active candidates** - a one-knob-at-a-time matrix over the feasible
   values: kv types that fit, flash-attn on/off, thread counts from the
   container's actual CPU view, spec variants from MTP detection, and a
   tier1-only ubatch ladder (batch/ubatch are prompt-processing knobs,
   measured directly by llama-bench's pp test; the sizes come from the
   load probes). The tier-1 depths are shallow (4k to 16k), and the kv
   candidates skip tier 1 because a cache type only changes the curve over
   depth, which tier 2 measures.
3. **commented trade-off sections** - the speed-neutral decisions, with
   exact numbers: each `(ctx, parallel)` tuple that fits at or above
   `-min-ctx` (default 32k) becomes a commented section with the ctx,
   parallel, and the prompt cache headroom it leaves. Uncomment to run.
   These scale to bigger hardware and smaller models automatically
   because they are pure arithmetic from the anchors.

## Resuming and partial results

Results are written after *every* candidate, so an interrupted or killed
run keeps everything it measured. The files are replaced atomically
(write a temp file, rename), so even a kill mid-write leaves the previous
complete `run.json`. Re-running the same `-dir` resumes:
measured `(candidate, phase, depth)` rows are kept and only the missing
ones are measured (each row carries a `measured_at` timestamp, so rows
resumed across days keep their original stamp - a slow night poisons
comparisons for as long as its rows are kept). Add `-force` to re-measure
everything (a dir holding a different model is refused). This makes
patching a sweep trivial - add a depth to the config, re-run, done.

Rows are only kept while they still describe the candidate: each phase
stores a fingerprint of the resolved flags plus its workload settings
(`pp`/`gen`/`repeats`/`warmup`/`task`, and the generator's version), and a candidate edited since is
re-measured in that phase (the run says so) instead of silently
attributing old numbers to new flags. Changing only the depths never
invalidates anything. Runs written before fingerprints existed are
trusted as they are.

A `run.json` that exists but cannot be parsed stops the run with an error
instead of being mistaken for an empty directory and overwritten; repair
or move it, or pass `-force` to start over.

Ctrl-C and SIGTERM end the run cleanly: the bench or server in flight is
stopped (SIGTERM, then SIGKILL after a grace period), completed depths are
saved, and the interruption is *not* recorded as a failure of that
candidate. Child processes also get a kernel-level `PDEATHSIG`, so even
`kill -9` of `llama-tune` does not leave a `llama serve` holding the GPU.

A tier-2 candidate whose server never
becomes healthy (a load failure) is recorded as skipped so resume does not
re-run it; `-force` retries it, and so does changing the candidate's flags.
The health wait also fails fast when the
server process exits, instead of polling for the full timeout. Each tier-1
`llama bench` runs with `--progress`, so its log streams a marker per test
(`benchmark N/M: starting`, `warmup prompt run`, ...): a log that stops
growing is a hung bench, and `-t1-timeout` kills it so the sweep can
record the failure and move on (the candidate is re-measured on resume,
or excluded with `-skip`). `llama-tune report -dir <run>`
re-renders results.md/tsv from run.json at any time (e.g. after a crash)
and prints the summary.

`pin-cpus` restores the thread's previous affinity as soon as the child
has been spawned, so one pinned candidate never leaks its pin into the
processes started for later ones.

## Config flags worth knowing

`spec-type` accepts comma-separated chains (`draft-mtp,ngram-mod`):
drafts are tried in order and the first implementation that produces a
draft wins the step, the rest are skipped. For an MTP model the MTP
draft essentially always succeeds, so ngram behind it is a fallback that
rarely fires - it adds coverage, not speed on top.

Performance cores: `plan` detects a P/E cluster from the topology
(`/sys/devices/cpu_core/cpus` - Intel hybrid x86 like the 14900K)
and falls back to cpufreq max-frequency tiers (ARM big.LITTLE, within
10% of the top). When one exists it emits a `[fast-cpus]` candidate
pinning to the P-cores with one thread per physical P-core (SMT off),
but only when the fit probe shows CPU inference is actually happening
(ngl not all) - pinning is pointless when the gpu does the work. The
plain threads-* candidates cover the HT axis separately (full-width,
physical vs logical). You can also pin any candidate by hand:

    [pinned]
    inherit = baseline-nospec
    pin-cpus = 0-3

The harness sets process affinity around the spawn (raw
`sched_setaffinity`, dependency-free), which children inherit at
execve - no `taskset` needed, and the flag never reaches llama.cpp.

The binary is static Go, no dependencies:

    CGO_ENABLED=0 go build -o llama-tune .

Your image already ships the unified `llama` binary (which contains
`serve`, `bench`, and `download` as subcommands), so the only thing to
add is `llama-tune` itself:

    /install/bin/llama-tune run -config /sweeps/qwen.ini -dir /results/run-v3
    # default -llama-bin is "llama"; pass -llama-bin /install/bin/llama
    # if it is not on PATH

Then rebuild the image with the different compile flags (e.g.
`-march=x86-64-v4`) and run the same sweep into a second directory:

    /install/bin/llama-tune compare /results/run-v3 /results/run-v4

## Notes and caveats

- tier2 numbers are single-shot per depth by default (Vulkan shader
  compilation is handled by the warmup; set `repeats = 2` in [tier2] for
  tighter numbers - the repeats are averaged - at the cost of prefill
  time).
- n-gram speculation numbers measure "continuing a source file" (or copying one), which is neither your workload nor a worst case: see "The tier-2 prompt" for what they do and do not say.  draft-mtp acceptance is largely unaffected by the text.
- tier2 `gen` defaults to 256 because n-gram speculation needs room: with `spec-ngram-mod-n-min 48`, 64 tokens is one or two drafts at most, so tg is quantized by whether a draft landed.  It costs about 23 s per request at 11 t/s instead of 6 s; set `gen = 64` in [tier2] for a quicker, rougher sweep.
- tier1 (llama-bench) measures without the server layer; expect small
  differences from tier2 for the same flags.  Its pp differs more than its tg, since it times a chunk at the depth
  and not a whole prefill (see "How a sweep works").
- If a candidate's flag combination is invalid (e.g. q4_0 kv without
  flash attn on some backends), the server fails to start; the harness
  records the error and the log tail and continues with the next
  candidate.
- Before an overnight run, exercise the whole pipeline with a tiny
  config: a sub-1B model, one or two candidates, shallow depths
  (`[tier1] depths = 1024`, `[tier2] depths = 4096`, `repeats = 1`). Do
  it after changing the tool or the llama.cpp build.

## Development

    go vet ./... && go test ./...

The tests need no llama.cpp and no model: the test binary doubles as a
fake `llama` (`bench`, `serve`, `fit-params`), driven through a small
shell wrapper, so `run` (resume, invalidation, interrupts, load failures),
`plan` and `emit` are exercised end to end. Use `go test -race` to check
the process-lifecycle code.
