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
2. Judge adapters, objective metrics, and offline integration tests. See [technical notes](EVAL_PHASE2.md).
3. [Local audio pilot](PILOTE_LOCAL.md) with two judges on six inputs per direction.
   The [letter and order check](VERIFICATION_DUELS.md) extends the plausibility
   duels to one system on each of 100 public scenes per direction. The full
   three-family study remains open.
4. [Additional controls](CONTROLES_EVALUATION.md) cover WavLM, compatibility on the
   100 public inputs per direction, and TTAS before and after filtering. A new
   [independent corpus](PLAN_CORPUS.md) has a shortlist of 300 sources, with
   audio acquisition and validation still pending. Full cycle R@k remains open.
5. [Blind listening pilot](ECOUTE_ET_PANEL.md) on the same 12 scenes. Collection
   has started and the pilot comparison remains exploratory.
