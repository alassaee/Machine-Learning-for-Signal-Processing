# Contextual audio–speech co-synthesis

IFT-7030 (Machine Learning for Signal Processing), Université Laval.
Philippe Arvanitis-Vigneault (generation) and Yanis Ngoenkoh (evaluation).

Builds on Jain et al., *Contextual audio–speech co-synthesis* (2026), and on the authors' repositories
[SALM-model](https://github.com/lovenya/SALM-model) and [SpeechAudioLM](https://github.com/lovenya/SpeechAudioLM).
See the [project proposal](docs/Project_proposal_MLSP.pdf) and the
[file-by-file guide in French](docs/GUIDE_DU_CODE.md).

## Experimental results

Open the [interactive report](results/bilan.html) locally in a browser.
The [listening data and field definitions](results/README.md) cover five complete sessions.
The [three-judge analysis](results/juges/README.md) compares Qwen, Voxtral and Gemma with the same human ratings.
The Ridge listening study is separate and has no recorded responses in this release.

```
S→A: speech → Whisper → e_s → prior (N CLAP vectors) → frozen AudioLDM → N ambiences → f picks one
A→S: ambience → CLAP → nearest training clips → Llama → N utterances → CosyVoice 3 → f picks one
```

The prior and compatibility model `f` are trained on paired data. The optional
[Ridge selector](docs/SELECTEUR.md) fits five weights on S→A validation examples.
The pretrained encoders, writer and audio generators stay frozen.

## Setup

Windows, from the repository folder:

```
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest
```

On Linux, install `torch` from PyPI and use `.venv/bin/python`. On Valeria, run `scripts/setup_valeria.sh` once,
then submit jobs with `scripts/slurm/gpu.sbatch` or `cpu.sbatch`. On Colab, start from `notebooks/colab_setup.ipynb`.

## Where files go

Heavy files never go in the repository. Their location comes from environment variables:

| Variable | Content | Default |
|---|---|---|
| `COSYNTH_DATA` | Pair lists, downloaded samples | `data/` |
| `COSYNTH_CACHE` | AudioLDM checkpoint, converted CLAP, embeddings | `cache/` |
| `COSYNTH_OUTPUTS` | Trained models, generated audio | `outputs/` |
| `COSYNTH_TTAS` | Full TTAS audio: `audio/<id>.wav` and `speech/<id>.wav` | `data/ttas` |
| `HF_HOME` | Hugging Face models | Hugging Face default |

The defaults are ignored by git. A path on an external drive works too, for example `D:\mlsp\cache`.
After moving `HF_HOME`, log in to Hugging Face again (`hf auth login`): the Llama models are gated.

## Pipeline, in order

| Step | Command | Notes |
|---|---|---|
| 1. Pair lists | `python scripts/build_manifests.py` | Rebuilds the six clean-v2 lists from the authors' public files and checks the counts |
| 2. AudioLDM's CLAP | `python scripts/convert_audioldm_clap.py` | Downloads the original checkpoint (2.56 GB) and extracts both CLAP towers |
| 3. Check it | `python scripts/check_clap_space.py --clap <cache>/clap_audioldm` | Must print `same CLAP space` |
| 4. Public samples | `python scripts/download_paper_samples.py --kind reference_audio` | Also `reference_speech`, `s2a_cascaded`, `s2a_ours`, `a2s_cascaded`, `a2s_model_a`, `a2s_model_b` |
| 5. Embeddings | `python scripts/cache_embeddings.py --direction s2a --split train` | See below |
| 6. Training | `python scripts/train_prior.py --kind flow` and `python scripts/train_compat.py` | `--kind nearest`, `regression` or `flow`; add `--synthetic` to test without data |
| 7. S→A | `python scripts/generate_s2a.py --prior flow --compat-checkpoint <outputs>/compat/f/model.pt` | `--prior oracle` and `--prior transcript` are the controls |
| 8. A→S | `python scripts/generate_a2s.py --compat-checkpoint <outputs>/compat/f/model.pt` | Needs Llama, CosyVoice 3 and the training speech. On a small GPU, run `--stage write`, then `--stage speak`, then `--stage judge`, so that one large model is loaded at a time; add `--resume` to continue a stopped run |

Embeddings to compute in step 5:

| File | Command |
|---|---|
| `s2a_train`, `s2a_val`, `s2a_test` | `--direction s2a --split <split>` |
| `a2s_train` (A→S index), `a2s_test` | `--direction a2s --split <split>` |
| `all_train_f`, `all_val` (for `f`) | `--direction all --split train --half f`, then `--direction all --split val` |
| `all_train_f_eval_wavlm` (for `f_eval`) | `--direction all --split train --half f_eval --speech-encoder wavlm` |

Generations are written to `<outputs>/generations/<system>/<S2A|A2S>/ttas/<split>/`: `audio/`, `candidates/`,
`manifest.jsonl` and `summary.json`. The manifest uses the fields of the authors' baselines (`model`, `task`,
`dataset`, `split`, `split_file`, `prompt_field`, `row_index`, `sample_id`, `prompt`, `output_file`, `sample_rate`,
`source`, `model_extra`). Use `scripts/export_eval_manifests.py` for the authors’ `evaluate.py` and
`scripts/eval_paper.py`. The new panel accepts both the native and exported formats.

## Optional S→A candidate selector

`python scripts/generate_s2a.py --prior flow --selector configs/selector_s2a.json` scores the four rendered sounds together.
It uses the local `compat/f_es` and `priors/regression` checkpoints. Existing `--compat-checkpoint` runs keep the original scoring behavior.
The [selector report and offline commands](docs/SELECTEUR.md) cover the comparison on saved candidates and the limits of the evaluation.

## Listening test

Double-click `Lancer_ecoute.cmd` on Windows or run `python scripts/listening_test.py --ridge --admin-port 8771`.
[Study 2](http://127.0.0.1:8770/) compares Ridge and the original selector on the same 12 scenes
as the original pilot. Identical WAVs within a scene share a single rating. A complete session
has 66 excerpts. [Local results](http://127.0.0.1:8771/admin) include paired differences for completed sessions.
Use a fresh four-digit code for this study. Keep its `ratings.jsonl` and `ratings.sessions.jsonl`
together and private in the separate `listening_ridge` directory.

The original [study 1](http://127.0.0.1:8766/) remains available via `python scripts/listening_test.py`.
Its five blind responses per scene include a hidden reference. In both studies each participant
gets a different order and saves one completed scene at a time.

[Guide en français pour l’écoute et le panel](docs/ECOUTE_ET_PANEL.md) ·
[WavLM, filtering and local judge checks](docs/CONTROLES_EVALUATION.md) ·
[Technical notes on the evaluation](docs/EVAL_PHASE2.md)

For study 2 export the judge panel with `python scripts/prepare_listening_panel.py --ridge --out outputs/listening_panel_ridge`.
For study 1 use `python scripts/listening_test.py --admin --port 8767` on the researcher's machine for a
[read-only local dashboard](http://127.0.0.1:8767/admin). To plan the judge panel on the same
clips, run `python scripts/prepare_listening_panel.py --out outputs/listening_panel`.
It prints the two `--dry-run` commands. Hosted judges require explicit `--allow-api` and credentials.
Simulated judges (`--offline`) exercise the pipeline with synthetic scores and cannot validate the models.

## Pitfalls

- **AudioLDM's CLAP is not `laion/clap-htsat-unfused`.** Only 2 of 205 text-tower tensors match. Use the converted
  model in `<cache>/clap_audioldm` for anything AudioLDM must understand.
- **The AudioLDM tokenizer is broken with transformers 5.14.1.** The pipeline's default tokenizer splits text into
  characters without any error. Always load AudioLDM with `cosynth.pipelines.audioldm.load_audioldm`.
- **Vectors sent to AudioLDM must have length 1.** Their length changes the loudness and lowers the match.
- **A→S setup.** Clone [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) with its submodules into
  `<cache>/src/CosyVoice`, install its requirements, and download `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` into
  `<cache>/models/`. CosyVoice needs torch 2.3.1 and transformers 4.51.3, so it gets its own environment in
  `<cache>/envs/cosyvoice` (`a2s.cosyvoice_python`). The pipeline runs it as a separate process and sends it one
  utterance at a time. The 25 reference voices are the cascade's, taken from the training speech.

## Code

```
src/cosynth/
├── data/        pair lists, audio loading, cached embeddings, synthetic data
├── embeddings/  CLAP (AudioLDM's), Whisper, WavLM, CLAP conversion, embedding cache
├── models/      priors (nearest, regression, flow matching), compatibility model f, training loop
├── pipelines/   AudioLDM loading, S→A and A→S pipelines, Llama writer, CosyVoice speaker, output writer
└── eval/        retrieval metrics, word error rate, listening test
```

## Credits

- The A→S system prompt and the 25 reference voices come from the authors' cascade in
  [SpeechAudioLM](https://github.com/lovenya/SpeechAudioLM): `baseline_cascaded.py` and
  `configs/tts_reference_banks/cosyvoice3_train_25.json`.
- `src/cosynth/embeddings/clap_conversion.py` is adapted from `convert_clap_original_pytorch_to_hf.py` in
  [transformers](https://github.com/huggingface/transformers) (Apache License 2.0).
