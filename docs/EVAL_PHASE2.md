# Eval Phase 2: judge panel and objective metrics

## Design

The same frozen generation outputs are scored twice:

* **Eval-paper**: SpeechAudioLM's `evaluate.py`, unmodified — UTMOS + DNSMOS (A→S),
  FAD + KAD + IS (S→A), and the single-judge Qwen3-Omni G-Eval (`geval_audio_plausibility`).
* **Eval-new**: a three-family judge panel (Qwen3-Omni, Gemini, GPT-4o audio) using the
  *same pointwise prompts*, plus pairwise comparisons against ground truth.

`compare` then reports (a) whether Eval-new's Qwen reproduces the paper's Qwen scores
sample by sample (anchor check) and (b) Kendall τ between every pair of system rankings.

## Modules (`src/cosynth/eval/`)

| Module | Role |
|---|---|
| `io/manifest.py` | Schema-v1 manifest → `EvalItem`. A→S: context = `input.audio_file`, GT = `input.speech_file`; S→A swapped. Output path relative to the manifest dir, dataset paths relative to `--dataset-root`. |
| `judges/prompts.py` | Imports SpeechAudioLM's `build_prompt_record` by file path (variant `plausibility`, prompt version `geval_audio_plausibility_v9_criterion_evidence_boundaries`). Adds `cosynth_pairwise_v1`. |
| `judges/parsing.py` | `[RESULT]` parsing; pointwise rules identical to `parse_prometheus_result` (tested on a shared corpus). |
| `judges/qwen3_omni.py` | Greedy decoding (paper score) + logits at the grade step → p(k), expected grade, probability mass on grades. |
| `judges/api_base.py`, `gemini.py`, `openai_audio.py` | REST judges; 5 samples at T=1 → mean; pairwise at T=0; retries on 408/429/5xx; on-disk cache keyed by audio content. |
| `judges/runner.py` | Requests for systems × samples × criteria (+ both pairwise orders); resumable `judgments.jsonl`. |
| `judges/summary.py` | Per-judge means + bootstrap CI; pooled z-norm panel on complete cases; leave-one-judge-out; α (raw and z); debiased win-rate, first-slot rate, order consistency. |
| `judges/reliability.py` | Probe sensitivity (paired one-sided Wilcoxon), test–retest (item noise, 95 % resolution), mismatch and additive-noise probe builders. |
| `judges/stub.py` | Synthetic judge with planted truth, used by tests. |
| `metrics/speechaudiolm.py` | Builds `evaluate.py` commands, registers new systems via `--capabilities-config`, reads `summary.json` / eval manifests. |
| `metrics/novelty.py` | Exact cosine nearest-neighbour distance to a training-clip embedding bank; optional CLAP embedder. |
| `compare.py`, `pipeline.py` | Anchor check, ranking comparison, CLI glue. |

## Protocol details

**Pointwise score.** Qwen: `E[k] = Σ k p(k)` with p renormalized over tokens `1`–`5` at the
grade step; the text grade is kept as `text_score` (the paper's number). APIs: mean of 5
valid grades sampled at temperature 1.0 — an unbiased estimate of the same quantity;
invalid answers are re-drawn (up to 3 extra); a majority of `N/A` → abstained.

**Pairwise.** Clips: `[context], Output A, Output B` (context omitted for output-only
criteria: PQ, and MS for S→A). The rubric is the paper's, with a note mapping its
"Clip 2" to the output being assessed. The text is identical for both orders. Win-rate per
sample = mean of the system's points in the two orders (1 win, ½ tie, 0 loss).

**Panel.** Each judge's scores are z-normalized over all (system, sample) units pooled
across systems (including `ground_truth`), then averaged across judges. Only units scored by
every judge enter the panel. Absolute panel values depend on the set of systems; differences
and rankings are what to report.

## Running

Credentials in `.env` (never committed): `GEMINI_API_KEY`, `OPENAI_API_KEY`.

```bash
# Eval-paper (GPU node; or paste the printed commands into a job script)
python scripts/eval_paper.py plan --direction s2a --evaluated-run-id pilot1 \
  --system salm_v1=/path/run/manifest.jsonl --system baseline=/path/base/manifest.jsonl \
  --output-root outputs/eval_paper --dataset-config /path/to/ttas_dataset.json
python scripts/eval_paper.py run ...      # same arguments
python scripts/eval_paper.py collect --direction s2a --evaluated-run-id pilot1 --system ... \
  --output-root outputs/eval_paper

# Eval-new
python scripts/eval_new.py run --direction s2a --dataset-root $TTAS_DATASET_ROOT \
  --system salm_v1=... --system baseline=... --out outputs/eval_new/s2a_pilot \
  --max-samples 100 --dry-run              # prints request and call counts
python scripts/eval_new.py run ... --judges qwen3_omni,gemini,openai_audio
python scripts/eval_new.py summarize --out outputs/eval_new/s2a_pilot
python scripts/eval_new.py compare --out outputs/eval_new/s2a_pilot \
  --paper outputs/eval_paper/s2a/paper_results.json
```

Tests: `PYTHONPATH=src python -m pytest tests/eval` (integration tests use
`SPEECHAUDIOLM_ROOT`, default `../SpeechAudioLM`, and skip if it is absent).

## Verified vs not yet verified

Verified locally: all pure logic (157 tests), prompt identity with SpeechAudioLM, parser
equivalence, and that the unmodified `evaluate.py --dry-run` accepts the generated commands
and plans outputs where `collect` looks for them.

Not yet run: Qwen3-Omni on GPU (in particular that `thinker_output_logits=True` is passed
through `generate` and that digits are single tokens in its tokenizer), real Gemini/OpenAI
calls (model ids, audio limits, rate limits), CLAP embedder, objective metrics on real data.

## Open issues

* Pairwise prompt is new: validate on the pilot (order consistency, tie rate, agreement
  with pointwise differences) before the full run.
* WER for A→S needs the system's intended transcript; WER vs the ground-truth transcript is
  meaningless for one-to-many generation.
* Cost: ≈ (pointwise × 5 + pairwise) calls per API judge — run `--dry-run` for exact counts.
* Sound-naming and transcript-only probes need TTS; not implemented.
