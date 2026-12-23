import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

from cosynth.config import load_config


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["S2A", "A2S"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--subset-dir", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-config", default=None)
    args = parser.parse_args()

    cfg = load_config()
    rows = read_jsonl(Path(cfg.paths.data) / "manifests" / args.task.lower() / f"{args.split}.jsonl")
    audio_dir = Path(args.audio_dir).resolve()
    keep = {path.stem for path in Path(args.subset_dir).glob("*.wav")} if args.subset_dir else None
    if keep is not None:
        rows = [row for row in rows if row["sample_id"] in keep]

    missing = [row["sample_id"] for row in rows if not (audio_dir / f"{row['sample_id']}.wav").exists()]
    if missing:
        print(f"{len(missing)} outputs are missing in {audio_dir}, for example {missing[:3]}")
        return 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for row_index, row in enumerate(rows):
            path = audio_dir / f"{row['sample_id']}.wav"
            record = {
                "model": args.name,
                "task": args.task,
                "dataset": "ttas",
                "split": args.split,
                "row_index": row_index,
                "sample_id": row["sample_id"],
                "status": "success",
                "output_file": path.as_posix(),
                "sample_rate": sf.info(path).samplerate,
                "source": row,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows -> {output}")

    if args.dataset_config:
        config = json.loads(Path(args.dataset_config).read_text(encoding="utf-8"))
        config["dataset_root"] = Path(cfg.paths.ttas).resolve().as_posix()
        target = output.parent / "ttas_dataset.json"
        target.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"dataset config -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
