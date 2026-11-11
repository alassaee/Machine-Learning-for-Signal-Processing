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
from cosynth.models.prior import NearestNeighborPrior, load_prior
from cosynth.pipelines.audioldm import audioldm_renderer, load_audioldm
from cosynth.pipelines.outputs import GenerationWriter
from cosynth.pipelines.s2a import SpeechToAmbience


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", choices=["oracle", "transcript", "nearest", "regression", "flow"], required=True)
    parser.add_argument("--prior-checkpoint", default=None)
    parser.add_argument("--train-embeddings", default=None)
    parser.add_argument("--compat-checkpoint", default=None)
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--system", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("s2a", overrides=args.overrides)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    cache = Path(cfg.paths.cache) / "embeddings"
    embeddings_path = Path(args.embeddings or cache / f"s2a_{args.split}.pt")
    test = PairEmbeddings.load(embeddings_path)
    if args.limit:
        test = test.subset(list(range(min(args.limit, len(test)))))
    transcripts_path = embeddings_path.with_name(f"{embeddings_path.stem}_transcripts.jsonl")
    transcripts = {r["sample_id"]: r["transcript"] for r in read_jsonl(transcripts_path)} if transcripts_path.exists() else {}
    rows = {r["sample_id"]: (i, r) for i, r in enumerate(read_jsonl(Path(cfg.paths.data) / "manifests" / "s2a" / f"{args.split}.jsonl"))}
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
        prior = load_prior(args.prior_checkpoint or Path(cfg.paths.outputs) / "priors" / args.prior / "model.pt", device)
    compat = load_compat(args.compat_checkpoint, device) if args.compat_checkpoint else None

    s = cfg.s2a
    pipe = load_audioldm(cfg.models.audioldm, device)
    clap = ClapEmbedder(cfg.paths.clap_audioldm, device)
    prior_options = {}
    if args.prior == "flow":
        prior_options = {"steps": s.prior_steps, "guidance": s.prior_guidance, "generator": torch.Generator(device).manual_seed(s.seed)}
    generate = SpeechToAmbience(
        audioldm_renderer(pipe, s.steps, s.guidance, s.seconds, s.batch_size),
        lambda waveforms: clap.embed_audio(waveforms, SAMPLE_RATE),
        prior,
        compat,
        s.n_candidates,
        prior_options,
    )

    system = args.system or f"{args.prior}{'_f' if compat else ''}"
    output = Path(cfg.paths.outputs) / "generations" / system / "S2A" / "ttas" / args.split
    writer = GenerationWriter(
        output,
        model=system,
        task="S2A",
        dataset="ttas",
        split=args.split,
        split_file=f"data/manifests/s2a/{args.split}.jsonl",
        sample_rate=SAMPLE_RATE,
    )
    print(f"{len(test)} utterances  prior {args.prior}  f {'yes' if compat else 'no'}  {s.n_candidates} candidates  -> {output}")

    best, started = [], time.perf_counter()
    for start in range(0, len(test), s.items_per_batch):
        indices = list(range(start, min(start + s.items_per_batch, len(test))))
        speech = test.speech[indices].to(device)
        vectors = None
        if args.prior == "oracle":
            vectors = F.normalize(test.ambience[indices], dim=-1)[:, None].expand(-1, s.n_candidates, -1).to(device)
        elif args.prior == "transcript":
            texts = [transcripts[test.sample_ids[i]] for i in indices]
            vectors = clap.embed_text(texts)[:, None].expand(-1, s.n_candidates, -1)
        for i, result in zip(indices, generate(speech, vectors, seed=s.seed + start * s.n_candidates)):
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
        "compat": compat is not None,
        "n_candidates": s.n_candidates,
        "steps": s.steps,
        "guidance": s.guidance,
        "seconds_elapsed": round(time.perf_counter() - started, 1),
        "cos_to_reference": round((best * targets).sum(dim=-1).mean().item(), 4),
        **{k: round(v, 4) for k, v in recall_at_k(best, targets).items()},
    }
    writer.close(summary)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
