import argparse
import sys
import time
from pathlib import Path

import torch

from cosynth.config import load_config
from cosynth.data.manifests import read_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.embeddings.cache import combine_speech_encoders
from cosynth.embeddings.clap import ClapEmbedder
from cosynth.embeddings.whisper import WhisperSpeechEncoder
from cosynth.eval.wer import word_error_rate
from cosynth.models.compat import load_compat
from cosynth.pipelines.a2s import AmbienceIndex, AmbienceToSpeech
from cosynth.pipelines.outputs import GenerationWriter
from cosynth.pipelines.speakers import CosyVoiceSpeaker, load_voice_bank
from cosynth.pipelines.writers import LlamaWriter


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--index-embeddings", default=None)
    parser.add_argument("--compat-checkpoint", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--system", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("a2s", overrides=args.overrides)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    cache = Path(cfg.paths.cache) / "embeddings"
    test = PairEmbeddings.load(args.embeddings or cache / f"a2s_{args.split}.pt")
    if args.limit:
        test = test.subset(list(range(min(args.limit, len(test)))))
    train = PairEmbeddings.load(args.index_embeddings or cache / "a2s_train.pt")
    manifests = Path(cfg.paths.data) / "manifests" / "a2s"
    train_rows = {row["sample_id"]: row for row in read_jsonl(manifests / "train.jsonl")}
    split_rows = {row["sample_id"]: (i, row) for i, row in enumerate(read_jsonl(manifests / f"{args.split}.jsonl"))}
    missing = [sample_id for sample_id in test.sample_ids if sample_id not in split_rows]
    if missing:
        print(f"{len(missing)} sample ids are not in the a2s/{args.split} list, for example {missing[:3]}")
        return 1

    a = cfg.a2s
    index = AmbienceIndex(train.sample_ids, train.ambience, train_rows).to(device)
    writer_model = LlamaWriter(a.writer_model, device, a.writer_4bit, a.temperature, a.top_p, a.max_new_tokens)
    voices = load_voice_bank(list(a.voices), a.voice_split_file, Path(cfg.paths.ttas) / "speech")
    speaker = CosyVoiceSpeaker(a.cosyvoice_model_dir, a.cosyvoice_source_dir, voices, device)
    whisper = WhisperSpeechEncoder(cfg.models.whisper, device, torch.float16 if device == "cuda" else torch.float32)
    clap = ClapEmbedder(cfg.paths.clap_audioldm, device)
    compat = load_compat(args.compat_checkpoint, device) if args.compat_checkpoint else None
    generate = AmbienceToSpeech(
        index,
        writer_model,
        speaker,
        combine_speech_encoders(whisper, clap.embed_text),
        speaker.sample_rate,
        compat,
        a.k_neighbors,
        a.n_candidates,
    )

    system = args.system or f"retrieval_writer{'_f' if compat else ''}"
    output = Path(cfg.paths.outputs) / "generations" / system / "A2S" / "ttas" / args.split
    writer = GenerationWriter(
        output,
        model=system,
        task="A2S",
        dataset="ttas",
        split=args.split,
        split_file=f"data/manifests/a2s/{args.split}.jsonl",
        sample_rate=speaker.sample_rate,
    )
    print(f"{len(test)} ambiences  writer {a.writer_model}  f {'yes' if compat else 'no'}  {a.n_candidates} candidates  -> {output}")

    best_texts, best_transcripts, started = [], [], time.perf_counter()
    for start in range(0, len(test), a.items_per_batch):
        indices = list(range(start, min(start + a.items_per_batch, len(test))))
        sample_ids = [test.sample_ids[i] for i in indices]
        row_indices = [split_rows[sample_id][0] for sample_id in sample_ids]
        exclude = sample_ids if args.split == "train" else None
        for sample_id, row_index, result in zip(sample_ids, row_indices, generate(test.ambience[indices], row_indices, exclude)):
            row = split_rows[sample_id][1]
            writer.add(
                row_index=row_index,
                sample_id=sample_id,
                prompt_field="audio_file",
                prompt=row["audio_file"],
                waveform=result.best_waveform,
                candidates=result.waveforms,
                extra={
                    "texts": result.texts,
                    "transcripts": result.transcripts,
                    "chosen": result.chosen,
                    "scores": [round(score, 4) for score in result.scores.tolist()],
                    "voice": a.voices[row_index % len(a.voices)],
                    "neighbors": [n.sample_id for n in result.neighbors],
                },
            )
            best_texts.append(result.best_text)
            best_transcripts.append(result.transcripts[result.chosen])
        print(f"{indices[-1] + 1}/{len(test)}", flush=True)

    summary = {
        "writer": a.writer_model,
        "compat": compat is not None,
        "k_neighbors": a.k_neighbors,
        "n_candidates": a.n_candidates,
        "seconds_elapsed": round(time.perf_counter() - started, 1),
        "whisper_wer_of_chosen": round(word_error_rate(best_texts, best_transcripts), 4),
    }
    writer.close(summary)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
