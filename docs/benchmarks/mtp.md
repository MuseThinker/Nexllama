# MTP speculative decoding: how it runs here, and what it measured

An MTP head is a next-token block trained alongside the model. It is either
**bundled in the target's weights** (load with `load_mtp`) or **published as its
own file** next to them (a stripped checkpoint that holds just that block).

Nexllama drafts with either, in the engine itself. This page records the three
parameters that pairing depends on — each one was found by a crash, so they are
worth keeping written down — and what the speed actually measured.

## The pairing rules

llama.cpp's MTP driver (`common_speculative_impl_draft_mtp`) walks a second
context against the target, and three of that context's parameters decide
whether the walk survives the first reply:

| Parameter | Value | What the wrong value does |
|---|---|---|
| `n_rs_seq` | **0** | a nonzero value leaves the MTP graph with a tensor that has no buffer: `GGML_ASSERT(buffer)` in ggml-backend |
| `n_outputs_max` / `n_outputs_max_per_seq` | **1 / 1** | the head cannot sample its rows: `n_outputs_max <= cparams.n_outputs_max` |
| `ctx_other` | **unset** | the driver takes its Gemma4-assistant branch (`is_mem_shared`), writes every draft token at one position and masks the row extraction — a head with its own KV then fails its own batch check (`X == Y`) on every round |

These are llama.cpp's own numbers — `common_speculative_init_result` creates
exactly this context for its server — and the engine creates both the bundled
and the side-head draft context with them. The target keeps the defaults
(`n_outputs_max = 0` means `n_batch`); asking the target for one output row is
what trips the second assert above.

Two checks in the Rust binding mirror the driver's own rules rather than second-
guess them:

- the head's output width must equal the target's output width (not its hidden
  width — Qwen4's gated residual is 8192 wide from a 2048-wide trunk, and the
  driver compares row widths);
- the draft context needs no recurrent rollback slots of its own. The head rolls
  forward through `accept`; the target holds the snapshots verification rolls
  back. Requiring slots rejects the very configuration the driver expects.

One rule that is not llama.cpp's: the whole-range clear of the draft cache is
asked for **by sequence** (`seq_id = 0`), never "all sequences". `seq_id = -1`
is rejected outright by the recurrent half of a hybrid memory
(`seq_rm: invalid seq_id (-1)`), which would leave the draft's positions ahead of
the target's and fail every later request's prefill.

## What it measured here

Qwen4-35B-A3B-UD-IQ4_XS (2 shards) on a 24 GB Quadro RTX 6000, `-ngl 20 -c 8192
-b 2048 -ub 512`, 160-token completions at temperature 0.8, three timed runs
after a warmup, ten CPU threads:

| Drafter | tok/s | Acceptance |
|---|---|---|
| none | 3.66 | — |
| bundled head | 3.27–3.82 | 0.49–0.67 |
| published head file | 3.08–3.30 | 0.46–0.51 |

That is **parity, not a win** — every run of MTP, bundled or published, lands
within noise of plain decoding on this card. Two things about that are worth
knowing before measuring anywhere else:

- **The engine's CPU code is a portable baseline.** The vendored
  `llama-cpp-sys-4` builds `ggml-cpu` with `GGML_AVX2=OFF`, `GGML_FMA=OFF`,
  `GGML_F16C=OFF` (SSE4.2 baseline, so an installer runs on any x86-64 host), and
  `GGML_CPU_ALL_VARIANTS` is off too. A `llama-server` built with ggml's default
  `GGML_AVX2=ON` decodes the *same* load ~3.5x faster on this machine. On a card
  where the model fits whole this hardly matters; on a partially offloaded one
  it is most of the difference between the two.
- **Threads default to four** (llama.cpp's `GGML_DEFAULT_N_THREADS`) unless the
  load asks for more or the CPU-expert fallback picks a count. On this host,
  asking for ten threads was another ~1.8x.

So the honest summary of MTP on Qwen4: the drafts work and are accepted about
half the time, and whether that pays depends on how much a verification step
costs relative to a decoded token — on a card that holds the model whole, the
verification batch is nearly free and MTP should win; measure it there with
`scripts/bench-concurrency.ps1 -Spec none,mtp` or the in-app tuning sweep rather
than scaling these numbers.
