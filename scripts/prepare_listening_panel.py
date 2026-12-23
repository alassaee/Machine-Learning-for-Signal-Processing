"""Prepare the exact listening-test excerpts for scripts/eval_new.py, without scoring them."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.eval.listening import ListeningTest, load_listening_test


def prepare(
    test: ListeningTest, out: Path, native_manifest: Path | None = None
) -> dict[str, dict[str, Path]]:
    """The ground-truth system is reconstructed by load_systems from each exported row."""
    missing = test.missing_files(all_items=False)
    if missing:
        raise ValueError(f"{len(missing)} audio files missing, including {missing[0]}")
    generated = {}
    if native_manifest and native_manifest.is_file():
        for row in read_jsonl(native_manifest):
            if isinstance(row.get("model_extra"), dict):
                generated[(native_manifest.parent / row["output_file"]).resolve()] = row["model_extra"]

    paths = {}
    for direction in test.directions:
        ids = [sample for task, sample in test.tasks if task == direction]
        sources = test.sources(direction)
        audio, speech = ("input", "reference") if direction == "a2s" else ("reference", "input")
        paths[direction] = {}
        for system in sources:
            if system in {"input", "reference"}:
                continue
            rows = []
            for sample in ids:
                output = test.audio_file(direction, system, sample).resolve()
                record = {
                    "sample_id": sample,
                    "model": system,
                    "task": direction.upper(),
                    "source": {
                        "audio_file": str(test.audio_file(direction, audio, sample).resolve()),
                        "speech_file": str(test.audio_file(direction, speech, sample).resolve()),
                    },
                    "output_file": str(output),
                    "study": test.study,
                }
                # Preserve the intended utterance and its ASR transcript for WER,
                # only for the exact WAV found in the native manifest.
                if direction == "a2s" and output in generated:
                    extra = generated[output]
                    record["model_extra"] = {
                        k: extra[k] for k in ("chosen", "texts", "transcripts") if k in extra
                    }
                rows.append(record)
            target = out / direction / f"{system}.jsonl"
            write_jsonl(rows, target)
            paths[direction][system] = target
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--ridge", action="store_true", help="Export the separate study with both Ridge selectors"
    )
    parser.add_argument("--per-direction", type=int, help="Match listening_test.py")
    parser.add_argument("--seed", type=int, help="Match listening_test.py")
    args = parser.parse_args()
    cfg = load_config("listening", "listening_ridge") if args.ridge else load_config("listening")
    if (
        args.ridge
        and args.out.resolve() == (Path(__file__).resolve().parents[1] / "outputs/listening_panel").resolve()
    ):
        parser.error("Utilise un répertoire distinct pour la nouvelle étude.")
    for name in ("per_direction", "seed"):
        value = getattr(args, name)
        if value is not None:
            cfg.listening[name] = value
    try:
        test = load_listening_test(cfg)
        paths = prepare(test, args.out, Path(cfg.listening.our_a2s_manifest))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"{len(test.tasks)} listening tasks, study {test.study}")
    for direction, manifests in paths.items():
        systems = " ".join(f'--system "{name}={path}"' for name, path in manifests.items())
        print(
            f'python scripts/eval_new.py run --direction {direction} {systems} --out "{args.out / "results" / direction}" --dry-run'
        )


if __name__ == "__main__":
    main()
