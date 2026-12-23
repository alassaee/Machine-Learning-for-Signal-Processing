# Eval Phase 2: judge panel and objective metrics

## Design

The same frozen generation outputs are scored twice:

* **Eval-paper**: SpeechAudioLM's `evaluate.py`, unmodified — UTMOS + DNSMOS (A→S),
  FAD + KAD + IS (S→A), and the single-judge Qwen3-Omni G-Eval (`geval_audio_plausibility`).
* **Eval-new**: a three-family judge panel (Qwen3-Omni, Gemini, OpenAI audio) using the
  *same pointwise prompts*, plus pairwise comparisons against ground truth.

`compare` then reports (a) whether Eval-new's Qwen reproduces the paper's Qwen scores
sample by sample (anchor check) and (b) Kendall τ between every pair of system rankings.

## Modules (`src/cosynth/eval/`)

| Module | Role |
|---|---|
| `io/manifest.py` | Native, paper export or schema-v1 manifest → `EvalItem`. A→S: context = `input.audio_file`, GT = `input.speech_file`; S→A swapped. Output path relative to the manifest dir, dataset paths relative to `--dataset-root`. |
| `judges/prompts.py` | Imports SpeechAudioLM's `build_prompt_record` by file path (variant `plausibility`, prompt version `geval_audio_plausibility_v9_criterion_evidence_boundaries`). Adds `cosynth_pairwise_v1`. |
| `judges/parsing.py` | `[RESULT]` parsing; pointwise rules identical to `parse_prometheus_result` (tested on a shared corpus). |
| `judges/qwen3_omni.py` | Greedy decoding (paper score) + logits at the grade step → p(k), expected grade, probability mass on grades. |
| `judges/api_base.py`, `gemini.py`, `openai_audio.py` | REST judges; mean of 5 valid samples, single pairwise verdict, retries on 408/429/5xx; on-disk cache keyed by audio content. |
| `judges/runner.py` | Requests for systems × samples × criteria (+ both pairwise orders); resumable `judgments.jsonl`. |
| `judges/summary.py` | Per-judge means + bootstrap CI; pooled z-norm panel on complete cases; leave-one-judge-out; α (raw and z); debiased win-rate, first-slot rate, order consistency. |
| `judges/reliability.py` | Probe sensitivity (paired one-sided Wilcoxon), test–retest (item noise, 95 % resolution), mismatch and additive-noise probe builders. |
| `judges/stub.py` | Synthetic judge with planted truth, used by tests. |
| `metrics/speechaudiolm.py` | Builds `evaluate.py` commands, registers new systems via `--capabilities-config`, reads `summary.json` / eval manifests. |
| `metrics/novelty.py` | Exact cosine nearest-neighbour distance to a training-clip embedding bank; optional CLAP embedder. |
| `compare.py`, `pipeline.py` | Anchor check, ranking comparison, CLI glue. |

## Protocol details

**Pointwise score.** Qwen: `E[k] = Σ k p(k)` with p renormalized over tokens `1`–`5` at the
grade step; the text grade is kept as `text_score` (the paper's number). APIs use the mean of 5 valid grades.
The OpenAI adapter requests temperature 1 for grades and 0 for comparisons. Gemini 3 uses its own sampling settings.

Invalid answers are re-drawn (up to 3 extra); a majority of `N/A` → abstained.

**Pairwise.** Clips: `[context], Output A, Output B` (context omitted for output-only
criteria: PQ, and MS for S→A). The rubric is the paper's, with a note mapping its
"Clip 2" to the output being assessed. The text is identical for both orders. Win-rate per
sample = mean of the system's points in the two orders (1 win, ½ tie, 0 loss).

**Panel.** Each judge's scores are z-normalized over all (system, sample) units pooled
across systems (including `ground_truth`), then averaged across judges. Only units scored by
every judge enter the panel. Absolute panel values depend on the set of systems; differences
and rankings are what to report.

## Usage and verification

Follow the [listening and panel guide](ECOUTE_ET_PANEL.md) for the reproducible PowerShell commands.
`scripts/prepare_listening_panel.py` selects the same clips as the browser. Use `--dry-run` to
inspect the plan with real prompts, or `--offline` to exercise the pipeline with synthetic scores.
For a fresh second pass, rerun with `--retest` and the original output folder. The CLI stores
a separate cache in the retest folder and retries failed judgments on resume. Keep the WAVs
unchanged while collecting human and automated scores.

The panel reads criterion weights from the local SpeechAudioLM prompt module. Both directions
use equal weights in the version tested here. The summary includes paired bootstrap intervals,
two-sided Wilcoxon tests with Holm correction, and judge coverage. Native A→S WER uses the
selected candidate's intended text and Whisper transcript. It remains unavailable on exports
without these fields. `scripts/compare_humans.py` aligns real, completed runs to the study by
direction, sample ID and system, and reports descriptive Spearman and Kendall correlations.

The hosted models can be configured through `GEMINI_JUDGE_MODEL` and `OPENAI_JUDGE_MODEL`.
The defaults follow [Google’s Gemini migration notes](https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.8)
and the [OpenAI audio model documentation](https://developers.openai.com/api/docs/models/gpt-audio-1.5).
Confirm availability for the account before budgeting a run. Both providers receive audio when
used with `--allow-api`. The default Qwen model requires hardware appropriate for a 30B model.

The local verification covered prompt loading, real manifests in both directions, mocked API
responses, offline scoring and repeatability, and the listening interface. No hosted judge was
contacted and no Qwen weights were loaded during the integration. The paper’s objective metrics
were run separately. The new panel still needs empirical validation with real judges and human
listeners. Use `scripts/eval_paper.py --help` for the original evaluation harness.
