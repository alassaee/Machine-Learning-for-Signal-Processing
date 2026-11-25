# Eval scope

Course deliverable for the **evaluation redesign** in `Project_proposal_MLSP.pdf` §4.
Generation (Philippe / SALM-model) is out of scope here.

## Reuse vs new

| Reused from SpeechAudioLM (unchanged) | New in `cosynth.eval` |
|---|---|
| Schema-v1 generation manifests (read by `io/manifest.py`) | Expected grade $\sum_k k\,p(k)$ (Qwen logits) / mean of 5 samples (APIs) |
| Pointwise G-Eval prompts via `build_prompt_record` | Pairwise prompt `cosynth_pairwise_v1`, position-debiased win-rate vs GT |
| `[RESULT]` parsing rules (re-implemented, cross-checked) | Three-family judge panel, pooled z-norm, leave-one-judge-out, Krippendorff $\alpha$ |
| `evaluate.py` for UTMOS, DNSMOS, FAD, KAD, IS and the paper's G-Eval | Probes (mismatch, noise), test–retest resolution, novelty (CLAP NN distance) |
| | Eval-paper vs Eval-new comparison (anchor check, Kendall $\tau$) |

SpeechAudioLM's `evaluation/runner.py` is not copied: Eval-paper runs it as-is.

## Phases

1. Scoring and statistics algorithms (done).
2. Judge panel and objective metrics (done; see `EVAL_PHASE2.md`).
3. Pilot on 100 items per direction: validate the pairwise prompt, measure test–retest
   resolution and probe sensitivity, then the full run.
4. `f_eval` / cycle R@k (circularity loop 3), clean test set (loop 2).
5. Human validation (last).
