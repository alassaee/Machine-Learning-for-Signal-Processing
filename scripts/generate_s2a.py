import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from cosynth.config import load_config
from cosynth.data.manifests import read_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.embeddings.cache import SAMPLE_RATE
from cosynth.embeddings.clap import ClapEmbedder
from cosynth.eval.retrieval import recall_at_k
from cosynth.models.compat import load_compat
from cosynth.models.prior import FlowPrior, NearestNeighborPrior, RegressionPrior, load_prior
from cosynth.models.selector import digest, load_selector
from cosynth.pipelines.audioldm import audioldm_renderer, load_audioldm
from cosynth.pipelines.outputs import GenerationWriter
from cosynth.pipelines.s2a import SpeechToAmbience, pcm16_waveform


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prior", choices=["oracle", "transcript", "nearest", "regression", "flow"], required=True
    )
    parser.add_argument("--prior-checkpoint", default=None)
    parser.add_argument("--train-embeddings", default=None)
    parser.add_argument("--compat-checkpoint", default=None)
    parser.add_argument("--selector", type=Path, help="Fitted grouped selector JSON, for regression or flow")
    parser.add_argument(
        "--selector-regression", type=Path, help="MLP prediction checkpoint used by the selector"
    )
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--system", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    if args.selector and args.prior not in ("regression", "flow"):
        parser.error("--selector requires --prior regression or flow")
    if args.selector_regression and not args.selector:
        parser.error("--selector-regression requires --selector")

    cfg = load_config("s2a", overrides=args.overrides)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    cache = Path(cfg.paths.cache) / "embeddings"
    embeddings_path = Path(args.embeddings or cache / f"s2a_{args.split}.pt")
    test = PairEmbeddings.load(embeddings_path)
    if args.limit:
        test = test.subset(list(range(min(args.limit, len(test)))))
    transcripts_path = embeddings_path.with_name(f"{embeddings_path.stem}_transcripts.jsonl")
    transcripts = (
        {r["sample_id"]: r["transcript"] for r in read_jsonl(transcripts_path)}
        if transcripts_path.exists()
        else {}
    )
    rows = {
        r["sample_id"]: (i, r)
        for i, r in enumerate(read_jsonl(Path(cfg.paths.data) / "manifests" / "s2a" / f"{args.split}.jsonl"))
    }
    missing = [sample_id for sample_id in test.sample_ids if sample_id not in rows]
    if missing:
        print(f"{len(missing)} sample ids are not in the s2a/{args.split} list, for example {missing[:3]}")
        return 1
    if args.prior == "transcript" and any(sample_id not in transcripts for sample_id in test.sample_ids):
        print(f"the transcript control needs {transcripts_path}")
        return 1

    prior = None
    if args.prior == "nearest":
        train = PairEmbeddings.load(args.train_embeddings or cache / "s2a_train.pt")
        prior = NearestNeighborPrior(train.speech, train.ambience).to(device)
    elif args.prior in ("regression", "flow"):
        prior = load_prior(
            args.prior_checkpoint or Path(cfg.paths.outputs) / "priors" / args.prior / "model.pt", device
        )
        if not isinstance(prior, FlowPrior if args.prior == "flow" else RegressionPrior):
            parser.error("The prior checkpoint does not match --prior")
    selector, compat = None, None
    selector_meta = {}
    if args.selector:
        root = Path(cfg.paths.outputs)
        selector = load_selector(
            args.selector,
            args.compat_checkpoint or root / "compat/f_es/model.pt",
            args.selector_regression or root / "priors/regression/model.pt",
            device,
        )
        overlap = len(selector.development_ids.intersection(test.sample_ids))
        if overlap and args.split.startswith("test"):
            parser.error("Selector development inputs overlap this test split")
        if overlap:
            print(f"Warning: {overlap} inputs were used for fitting the selector")
        selector_meta = {
            "selector": args.selector.name,
            "selector_sha256": digest(args.selector),
            "selector_format": "PCM_16",
            "selector_development_overlap": overlap,
        }
    elif args.compat_checkpoint:
        compat = load_compat(args.compat_checkpoint, device)

    system = args.system or (
        f"{args.prior}_selector" if selector else f"{args.prior}{'_f' if compat else ''}"
    )
    output = Path(cfg.paths.outputs) / "generations" / system / "S2A" / "ttas" / args.split
    if selector and output.exists():
        parser.error(f"Selector output already exists: {output}. Use a fresh --system name.")

    s2a = cfg.s2a
    pipe = load_audioldm(cfg.models.audioldm, device)
    clap = ClapEmbedder(cfg.paths.clap_audioldm, device)
    prior_options = {}
    if args.prior == "flow":
        prior_options = {
            "steps": s2a.prior_steps,
            "guidance": s2a.prior_guidance,
            "generator": torch.Generator(device).manual_seed(s2a.seed),
        }

    def embed_candidates(waveforms):
        # Ridge was fitted on PCM16 exports. The compatibility model uses the raw samples.
        if selector is not None:
            waveforms = [pcm16_waveform(w) for w in waveforms]
        return clap.embed_audio(waveforms, SAMPLE_RATE)

    generate = SpeechToAmbience(
        render=audioldm_renderer(pipe, s2a.steps, s2a.guidance, s2a.seconds, s2a.batch_size),
        embed_audio=embed_candidates,
        prior=prior,
        compat=compat,
        n_candidates=s2a.n_candidates,
        prior_options=prior_options,
        selector=selector,
    )

    writer = GenerationWriter(
        output,
        model=system,
        task="S2A",
        dataset="ttas",
        split=args.split,
        split_file=f"data/manifests/s2a/{args.split}.jsonl",
        sample_rate=SAMPLE_RATE,
    )
    selection = "selector" if selector else "f" if compat else "first"
    print(
        f"{len(test)} utterances  prior {args.prior}  {selection}  {s2a.n_candidates} candidates  -> {output}"
    )

    best, started = [], time.perf_counter()
    for start in range(0, len(test), s2a.items_per_batch):
        indices = list(range(start, min(start + s2a.items_per_batch, len(test))))
        speech = test.speech[indices].to(device)
        vectors = None
        if args.prior == "oracle":
            vectors = (
                F.normalize(test.ambience[indices], dim=-1)[:, None]
                .expand(-1, s2a.n_candidates, -1)
                .to(device)
            )
        elif args.prior == "transcript":
            texts = [transcripts[test.sample_ids[i]] for i in indices]
            vectors = clap.embed_text(texts)[:, None].expand(-1, s2a.n_candidates, -1)
        batch_seed = s2a.seed + start * s2a.n_candidates
        generations = generate(speech, vectors, seed=batch_seed)
        for i, result in zip(indices, generations):
            sample_id = test.sample_ids[i]
            row_index, row = rows[sample_id]
            writer.add(
                row_index=row_index,
                sample_id=sample_id,
                prompt_field="speech_file",
                prompt=row["speech_file"],
                waveform=result.best_waveform,
                candidates=result.waveforms,
                extra={
                    "prior": args.prior,
                    **selector_meta,
                    "chosen": result.chosen,
                    "scores": [round(score, 4) for score in result.scores.tolist()],
                    "transcript": transcripts.get(sample_id, ""),
                },
            )
            best.append(result.best_embedding.cpu())
        print(f"{indices[-1] + 1}/{len(test)}", flush=True)

    best = torch.stack(best)
    targets = F.normalize(test.ambience, dim=-1)
    summary = {
        "prior": args.prior,
        "compat": compat is not None or selector is not None,
        **selector_meta,
        "n_candidates": s2a.n_candidates,
        "steps": s2a.steps,
        "guidance": s2a.guidance,
        "seconds_elapsed": round(time.perf_counter() - started, 1),
        "cos_to_reference": round((best * targets).sum(dim=-1).mean().item(), 4),
        **{k: round(v, 4) for k, v in recall_at_k(best, targets).items()},
    }
    writer.close(summary)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
