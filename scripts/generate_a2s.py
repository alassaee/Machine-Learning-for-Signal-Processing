import argparse
import sys
import time
from pathlib import Path

import soundfile
import torch

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.embeddings.cache import combine_speech_encoders
from cosynth.embeddings.clap import ClapEmbedder
from cosynth.embeddings.whisper import WhisperSpeechEncoder
from cosynth.eval.wer import word_error_rate
from cosynth.models.compat import load_compat
from cosynth.pipelines.a2s import AmbienceIndex, AmbienceToSpeech, Neighbor
from cosynth.pipelines.outputs import GenerationWriter
from cosynth.pipelines.speakers import CosyVoiceSpeaker, load_voice_bank
from cosynth.pipelines.writers import LlamaWriter


def load_rows(path: Path, sample_ids: list[str], stage: str) -> dict[str, dict] | None:
    rows = {row["sample_id"]: row for row in read_jsonl(path)} if path.exists() else {}
    absent = [sample_id for sample_id in sample_ids if sample_id not in rows]
    if absent:
        print(
            f"{len(absent)} ambiences are missing from {path}, run --stage {stage} first (for example {absent[:3]})"
        )
        return None
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--index-embeddings", default=None)
    parser.add_argument("--compat-checkpoint", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--system", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stage", choices=["all", "write", "speak", "judge"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("a2s", overrides=args.overrides)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    cache = Path(cfg.paths.cache) / "embeddings"
    test = PairEmbeddings.load(args.embeddings or cache / f"a2s_{args.split}.pt")
    if args.limit:
        test = test.subset(list(range(min(args.limit, len(test)))))
    manifests = Path(cfg.paths.data) / "manifests" / "a2s"
    split_rows = {
        row["sample_id"]: (i, row) for i, row in enumerate(read_jsonl(manifests / f"{args.split}.jsonl"))
    }
    missing = [sample_id for sample_id in test.sample_ids if sample_id not in split_rows]
    if missing:
        print(f"{len(missing)} sample ids are not in the a2s/{args.split} list, for example {missing[:3]}")
        return 1

    a2s = cfg.a2s
    system = args.system or f"retrieval_writer{'_f' if args.compat_checkpoint else ''}"
    output = Path(cfg.paths.outputs) / "generations" / system / "A2S" / "ttas" / args.split
    texts_path, spoken_path = output / "texts.jsonl", output / "spoken.jsonl"

    def batches(done: set[str]):
        todo = [i for i, sample_id in enumerate(test.sample_ids) if sample_id not in done]
        print(f"{len(todo)} of {len(test)} ambiences left  stage {args.stage}  -> {output}", flush=True)
        for start in range(0, len(todo), a2s.items_per_batch):
            indices = todo[start : start + a2s.items_per_batch]
            sample_ids = [test.sample_ids[i] for i in indices]
            yield indices, sample_ids, [split_rows[sample_id][0] for sample_id in sample_ids]
            print(f"{start + len(indices)}/{len(todo)}", flush=True)

    def progress(path: Path) -> set[str]:
        if args.resume and path.exists():
            return {row["sample_id"] for row in read_jsonl(path)}
        write_jsonl([], path)
        return set()

    def new_index() -> AmbienceIndex:
        train = PairEmbeddings.load(args.index_embeddings or cache / "a2s_train.pt")
        train_rows = {row["sample_id"]: row for row in read_jsonl(manifests / "train.jsonl")}
        return AmbienceIndex(train.sample_ids, train.ambience, train_rows).to(device)

    def new_writer() -> LlamaWriter:
        return LlamaWriter(
            a2s.writer_model, device, a2s.writer_4bit, a2s.temperature, a2s.top_p, a2s.max_new_tokens
        )

    def new_speaker() -> CosyVoiceSpeaker:
        voices = load_voice_bank(list(a2s.voices), a2s.voice_split_file, Path(cfg.paths.ttas) / "speech")
        return CosyVoiceSpeaker(
            a2s.cosyvoice_model_dir, a2s.cosyvoice_source_dir, voices, a2s.cosyvoice_python, device
        )

    if args.stage == "write":
        generate = AmbienceToSpeech(
            index=new_index(),
            write=new_writer(),
            speak=None,
            encode_speech=None,
            speech_sample_rate=0,
            k_neighbors=a2s.k_neighbors,
            n_candidates=a2s.n_candidates,
        )
        for indices, sample_ids, _ in batches(progress(texts_path)):
            torch.manual_seed(cfg.seed + indices[0])
            neighbors, texts = generate.write_candidates(
                test.ambience[indices], sample_ids if args.split == "train" else None
            )
            rows = [
                {"sample_id": sample_id, "texts": group_texts, "neighbors": [vars(n) for n in group]}
                for sample_id, group_texts, group in zip(sample_ids, texts, neighbors)
            ]
            write_jsonl(rows, texts_path, append=True)
        return 0

    if args.stage == "speak":
        stored = load_rows(texts_path, test.sample_ids, "write")
        if stored is None:
            return 1
        speaker = new_speaker()
        generate = AmbienceToSpeech(
            index=None,
            write=None,
            speak=speaker,
            encode_speech=None,
            speech_sample_rate=speaker.sample_rate,
            k_neighbors=a2s.k_neighbors,
            n_candidates=a2s.n_candidates,
        )
        (output / "candidates").mkdir(parents=True, exist_ok=True)
        for _, sample_ids, row_indices in batches(progress(spoken_path)):
            spoken = generate.speak_texts(
                [stored[sample_id]["texts"] for sample_id in sample_ids], row_indices
            )
            for sample_id, group in zip(sample_ids, spoken):
                for k, waveform in enumerate(group):
                    soundfile.write(
                        output / "candidates" / f"{sample_id}_{k}.wav", waveform.numpy(), speaker.sample_rate
                    )
            write_jsonl(
                [{"sample_id": sample_id, "sample_rate": speaker.sample_rate} for sample_id in sample_ids],
                spoken_path,
                append=True,
            )
        print(
            f"{len(speaker.failures)} utterances could not be spoken and were replaced by silence", flush=True
        )
        speaker.close()
        return 0

    stored, spoken_rows, speaker, writer_model, index = {}, {}, None, None, None
    if args.stage == "judge":
        stored = load_rows(texts_path, test.sample_ids, "write")
        spoken_rows = load_rows(spoken_path, test.sample_ids, "speak") if stored is not None else None
        if spoken_rows is None:
            return 1
        sample_rate = int(spoken_rows[test.sample_ids[0]]["sample_rate"])
    else:
        index, writer_model, speaker = new_index(), new_writer(), new_speaker()
        sample_rate = speaker.sample_rate
    whisper = WhisperSpeechEncoder(
        cfg.models.whisper, device, torch.float16 if device == "cuda" else torch.float32
    )
    clap = ClapEmbedder(cfg.paths.clap_audioldm, device)
    compat = load_compat(args.compat_checkpoint, device) if args.compat_checkpoint else None
    generate = AmbienceToSpeech(
        index=index,
        write=writer_model,
        speak=speaker,
        encode_speech=combine_speech_encoders(whisper, clap.embed_text),
        speech_sample_rate=sample_rate,
        compat=compat,
        k_neighbors=a2s.k_neighbors,
        n_candidates=a2s.n_candidates,
    )

    writer = GenerationWriter(
        output,
        model=system,
        task="A2S",
        dataset="ttas",
        split=args.split,
        split_file=f"data/manifests/a2s/{args.split}.jsonl",
        sample_rate=sample_rate,
        resume=args.resume,
    )
    started = time.perf_counter()
    for indices, sample_ids, row_indices in batches(writer.done):
        ambience = test.ambience[indices]
        if args.stage == "judge":
            neighbors = [[Neighbor(**n) for n in stored[sample_id]["neighbors"]] for sample_id in sample_ids]
            texts = [stored[sample_id]["texts"] for sample_id in sample_ids]
            spoken = [
                [
                    load_mono(output / "candidates" / f"{sample_id}_{k}.wav", sample_rate)
                    for k in range(len(texts[b]))
                ]
                for b, sample_id in enumerate(sample_ids)
            ]
            results = generate.judge_candidates(ambience, neighbors, texts, spoken)
        else:
            torch.manual_seed(cfg.seed + indices[0])
            results = generate(ambience, row_indices, sample_ids if args.split == "train" else None)
        for sample_id, row_index, result in zip(sample_ids, row_indices, results):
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
                    "voice": a2s.voices[row_index % len(a2s.voices)],
                    "neighbors": [n.sample_id for n in result.neighbors],
                },
            )

    extras = [record["model_extra"] for record in writer.records]
    summary = {
        "writer": a2s.writer_model,
        "writer_4bit": a2s.writer_4bit,
        "compat": compat is not None,
        "k_neighbors": a2s.k_neighbors,
        "n_candidates": a2s.n_candidates,
        "seconds_elapsed": round(time.perf_counter() - started, 1),
        "whisper_wer_of_chosen": round(
            word_error_rate(
                [e["texts"][e["chosen"]] for e in extras], [e["transcripts"][e["chosen"]] for e in extras]
            ),
            4,
        ),
    }
    writer.close(summary)
    if speaker is not None:
        speaker.close()
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
