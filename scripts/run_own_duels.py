"""Run the internal-output letter bias experiment locally, resuming checked judgments."""

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.eval.judges.llama_local import local_server
from cosynth.eval.judges.runner import run_panel
from scripts.own_duel_plan import SEED, assemble, build_batch, verify_audio
from scripts.own_duel_stats import markdown_report, summarize_own
from scripts.pilot_local_duels import (
    CRITERION,
    MODELS,
    OPTIONS,
    SCORED,
    DuelJudge,
    check_run,
    sha256,
)
from scripts.replicate_duels import PILOT, ReversedJudge


class MixedJudge(ReversedJudge):
    def compare(self, request):
        if request.prompt.version.endswith("_labels_ba"):
            return super().compare(request)
        return DuelJudge.compare(self, request)


class Paused(Exception):
    pass


@contextmanager
def exclusive(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "running.lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    tmp.write_text(value, encoding="utf-8")
    for i in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 5:
                raise
            time.sleep(0.15)


class Tracker:
    def __init__(self, out):
        self.out = out
        self.done = self.total = self.fresh = 0
        self.started = None

    def update(self, state):
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        s = dict(state=state, updated=now, pid=os.getpid(), scored=self.done, expected=self.total)
        eta = ""
        if self.fresh >= 20 and self.done < self.total and state.startswith("Évaluation"):
            mins = round((self.total - self.done) * (time.monotonic() - self.started) / self.fresh / 60)
            s["remaining_minutes_estimate"] = mins
            eta = f"\nEstimation restante au rythme observé sur cette exécution, environ {mins // 60} h {mins % 60:02}.\n"
        save(self.out / "status.json", s)
        count = f"{self.done} / {self.total} verdicts valides" if self.total else "Vérification des entrées"
        save(
            self.out / "SUIVI.md",
            f"# Duels entre nos sorties\n\n**{state}**\n\n{count} · {now}\n{eta}\n"
            "Le contrôle est inclus dans le total de la phase lancée. Seules les paires complètes "
            "entrent dans les statistiques. Voir [le protocole](../../../docs/DUELS_INTERNES.md).\n"
            + ("\n[Contrôle initial](CONTROLE.md)\n" if (self.out / "CONTROLE.md").exists() else "")
            + (
                "\n[Résultats actualisés par lots](RESULTATS.md)\n"
                if (self.out / "RESULTATS.md").exists()
                else ""
            ),
        )
        print(now, state, count, flush=True)

    def check_pause(self):
        if (self.out / "PAUSE").exists():
            raise Paused


def prepare(args):
    original = json.loads((PILOT / "duels/run.json").read_text(encoding="utf-8"))
    if (
        original["options"] != OPTIONS
        or original["criterion"] != CRITERION
        or original["server_sha256"] != sha256(args.server)
        or original["device"] != args.device
        or set(original["judges"]) != set(MODELS)
    ):
        raise ValueError("Expected original judge configuration")
    for spec in original["judges"].values():
        for name in ("model", "projector"):
            if sha256(args.models / spec[name]) != spec[name + "_sha256"]:
                raise ValueError("Changed local judge weights")
    entries = assemble()
    pilot = [e for e in entries if e["pilot"]]
    if len(pilot) != 24 or len({e["sample_id"] for e in pilot}) != 24 or any(e["public"] for e in pilot):
        raise ValueError("Expected 24 distinct non-public controls")
    selected = pilot if args.pilot_only else entries
    durations = {}
    wav = verify_audio(selected, durations=durations)
    batches = {"pilot": build_batch(pilot, control=False), "controls": build_batch(pilot, control=True)}
    if not args.pilot_only:
        batches["rest"] = build_batch([e for e in entries if not e["pilot"]], control=False)
    plans, rows = {}, {}
    for name, batch in batches.items():
        group = [e for e in selected if e["pilot"] == (name != "rest")]
        files = {str(c.path) for r in batch for c in r.prompt.clips}
        plans[name] = dict(
            judges=original["judges"],
            criterion=CRITERION,
            options=OPTIONS,
            server_sha256=original["server_sha256"],
            device=args.device,
            seed=SEED,
            condition=name,
            entries=group,
            wav_sha256={p: wav[p] for p in files},
            ordered_prompt_hashes=[r.prompt.sha256 for r in batch],
        )
        rows[name] = check_run(args.out / name, plans[name], batch)
    # Keep the primary plan and all verdicts unchanged. Flag short clips for sensitivity analysis.
    selected = [
        dict(e, short=any(durations[e[k]] < 0.1 for k in ("context", "left", "right"))) for e in selected
    ]
    if not args.pilot_only:
        save(args.out / "short_clips.json", {k: v for k, v in durations.items() if v < 0.1})
    summarize_own(selected, rows["pilot"] + rows.get("rest", []), rows["controls"])
    return selected, pilot, batches, plans, rows


def pending(batch, rows, key):
    done = {
        (r["direction"], r["sample_id"], r["system_first"])
        for r in rows
        if r["status"] == SCORED and r["judge_id"] == key
    }
    return [r for r in batch if (r.direction, r.sample_id, r.system_first) not in done]


def execute(args, tracker):
    tracker.check_pause()
    tracker.update("Vérification des modèles et des fichiers audio")
    entries, pilot, batches, plans, rows = prepare(args)
    tracker.total = sum(len(b) for b in batches.values()) * len(MODELS)
    tracker.done = sum(r["status"] == SCORED for group in rows.values() for r in group)
    tracker.started = time.monotonic()

    def checkpoint(rest, *, final=False):
        summary = summarize_own(entries, rows["pilot"] + rest, rows["controls"], require_complete=final)
        save(args.out / "summary.json", summary)
        save(args.out / "RESULTATS.md", markdown_report(summary))

    for stage in (["pilot", "controls"], ["rest"]):
        for key, spec in plans["pilot"]["judges"].items():
            tracker.check_pause()
            if not any(pending(batches[g], rows[g], key) for g in stage):
                continue
            tracker.update(f"Chargement de {key}")
            with local_server(
                args.server,
                args.models / spec["model"],
                args.models / spec["projector"],
                judge_id=key,
                family=spec["family"],
                device=args.device,
                log_path=args.out / f"{key}.log",
            ) as server:
                judge = MixedJudge(server)
                for name in stage:
                    folder = args.out / name
                    for attempt in range(2):
                        work = pending(batches[name], rows[name], key)
                        if not work:
                            break
                        tracker.check_pause()

                        def progress(i, n):
                            if judge.failures == 0:
                                tracker.done += 1
                                tracker.fresh += 1
                            if i == 1 or i % 10 == 0 or i == n:
                                tracker.update(f"Évaluation · {key} · {name}")
                            tracker.check_pause()
                            if name == "rest" and i % 250 == 0:
                                checkpoint(check_run(folder, plans[name], batches[name]))
                            if judge.failures >= 3:
                                raise RuntimeError(f"Three consecutive failures in {folder}")

                        run_panel([judge], [], work, output_path=folder / "duels.jsonl", progress=progress)
                        rows[name] = check_run(folder, plans[name], batches[name])
            if stage == ["rest"]:
                checkpoint(rows["rest"])
        if stage == ["pilot", "controls"]:
            summary = summarize_own(pilot, rows["pilot"], rows["controls"], require_complete=True)
            save(args.out / "pilot_summary.json", summary)
            save(args.out / "CONTROLE.md", markdown_report(summary, pilot=True))
            tracker.update("Contrôle terminé")
            if args.pilot_only:
                return
            checkpoint(rows["rest"])
        else:
            checkpoint(rows["rest"], final=True)
            tracker.update("Évaluation terminée")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--out", type=Path, default=PILOT / "duels_own")
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    with exclusive(args.out):
        if args.resume and (args.out / "PAUSE").exists():
            (args.out / "PAUSE").replace(args.out / "pause.handled")
        tracker = Tracker(args.out)
        try:
            execute(args, tracker)
        except Paused:
            tracker.update("En pause")
        except BaseException as exc:
            tracker.update(f"Interruption · {type(exc).__name__} · consulter le journal")
            raise


if __name__ == "__main__":
    main()
