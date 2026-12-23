"""Replay the three local judges on the frozen first listening study."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cosynth.eval.judges.llama_local import local_server
from cosynth.eval.judges.protocol import AudioClip, PointwiseRequest, RenderedPrompt
from cosynth.eval.judges.runner import run_panel

DATA = ROOT / "results/juges"
PLAN = json.loads((DATA / "protocole.json").read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audio_paths(folder):
    if folder is not None:
        paths = {name: folder / Path(name).name for name in PLAN["files"]}
    else:
        from cosynth.config import load_config
        from cosynth.eval.listening import load_listening_test

        test = load_listening_test(load_config("listening"))
        if test.study != PLAN["study"]:
            raise ValueError("Listening study changed. Specify the original WAV folder with --audio.")
        paths = {}
        for direction, sample in test.tasks:
            for source in test.sources(direction):
                path = test.audio_file(direction, source, sample)
                paths[f"audio/{digest(path)[:20]}.wav"] = path
    for name, expected in PLAN["files"].items():
        if name not in paths or digest(paths[name]) != expected:
            raise ValueError(f"Missing or changed audio: {name}")
    return paths


def build_tasks(direction, group, paths):
    file = DATA / "consignes" / f"{direction}_{group}.json"
    items = []
    for row in json.loads(file.read_text(encoding="utf-8")):
        clips = tuple(AudioClip(c["role"], paths[c["path"]]) for c in row["clips"])
        prompt = RenderedPrompt(row["text"], clips, row["version"])
        items.append(PointwiseRequest(row["system_id"], row["sample_id"], direction, row["criterion"], prompt))
    keys = {(r.sample_id, r.system_id, r.criterion) for r in items}
    if len(items) != len(keys) or len(items) != (150 if group == "notes" else 6):
        raise ValueError(f"Incomplete plan for {direction} {group}")
    return items


def run(key, settings, tasks, args):
    for filename, sha in settings["sha256"].items():
        if digest(args.models / filename) != sha:
            raise ValueError(f"Unexpected model version: {filename}")
    out = args.out / key
    out.mkdir(parents=True, exist_ok=True)
    with local_server(
        args.server,
        args.models / settings["model"],
        args.models / settings["projector"],
        judge_id=key,
        family=settings["family"],
        device=args.device,
        log_path=out / "server.log",
    ) as judge:
        judge.chat_template_kwargs = settings.get("chat_template_kwargs")
        judge.timeout = 480

        def progress(i, n):
            if judge.failures >= 3:
                raise RuntimeError(f"Three consecutive errors for {key}")
            if i % 50 == 0 or i == n:
                print(key, i, n, flush=True)

        for name, requests in tasks.items():
            output = out / f"{name}.jsonl"
            print(output, flush=True)
            results = run_panel([judge], requests, output_path=output, progress=progress)
            if len(results) != len(requests) or any(r["status"] != "scored" for r in results):
                raise RuntimeError(f"Incomplete panel in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, help="Audio directory of the standalone CoSynth-juges package")
    parser.add_argument("--judge", choices=[*PLAN["models"], "all"])
    parser.add_argument("--server", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", default="Vulkan1")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/panel_replay")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    paths = audio_paths(args.audio)
    tasks = {
        f"{direction}_{group}": build_tasks(direction, group, paths)
        for direction in ("s2a", "a2s")
        for group in ("notes", "controles")
    }
    print(f"Verified {len(paths)} WAV files and {sum(map(len, tasks.values()))} requests.")
    if args.judge is None:
        return
    if not args.server or not args.models:
        parser.error("--server and --models are required for inference")
    if digest(args.server) != PLAN["server_sha256"]:
        print("The server binary differs from the original run.")
    for key, settings in PLAN["models"].items():
        if args.judge in (key, "all"):
            run(key, settings, tasks, args)


if __name__ == "__main__":
    main()
