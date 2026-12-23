import argparse
import json
import os
import sys
from pathlib import Path

from cosynth.config import load_config
from cosynth.data.manifests import read_jsonl
from cosynth.data.pairs import PairEmbeddings

TEMPLATE = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Écoute S→A</title>
<style>
:root {
  --bg: #f4f5f2; --panel: #ffffff; --ink: #1d2320; --muted: #5f6a64; --line: #d9ddd8;
  --accent: #23614f; --accent-soft: #e2eee8; --reference: #8a5a12; --reference-soft: #f4e9d6;
  --sans: "Segoe UI", system-ui, sans-serif; --mono: Consolas, ui-monospace, monospace;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #131715; --panel: #1b201d; --ink: #e3e8e5; --muted: #9aa6a0; --line: #2c3430;
    --accent: #6cc4a6; --accent-soft: #1e3a31; --reference: #e3ad5c; --reference-soft: #3a2c19; color-scheme: dark; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 15px; }
.layout { display: grid; grid-template-columns: 300px minmax(0, 1fr); height: 100vh; }
aside { border-right: 1px solid var(--line); background: var(--panel); display: flex; flex-direction: column; min-height: 0; }
aside header { padding: 16px; border-bottom: 1px solid var(--line); display: grid; gap: 10px; }
h1 { font-size: 18px; margin: 0; }
input[type=search] { width: 100%; padding: 8px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); color: var(--ink); font: inherit; }
.toggles { display: grid; gap: 6px; font-size: 13px; color: var(--muted); }
.toggles label { display: flex; gap: 8px; align-items: center; cursor: pointer; }
ol { list-style: none; margin: 0; padding: 0; overflow-y: auto; flex: 1; }
li button { width: 100%; text-align: left; border: 0; border-bottom: 1px solid var(--line); background: none; color: var(--ink); padding: 10px 16px; cursor: pointer; font: inherit; display: grid; gap: 2px; }
li button:hover { background: var(--bg); }
li button[aria-current=true] { background: var(--accent-soft); }
li .index { font-family: var(--mono); font-size: 12px; color: var(--muted); }
li .text { font-size: 13px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
main { overflow-y: auto; padding: 24px 28px 48px; display: grid; gap: 22px; align-content: start; }
.eyebrow { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.input, .reference { border-radius: 8px; padding: 16px 18px; display: grid; gap: 8px; }
.input { background: var(--panel); border: 1px solid var(--line); }
.input .quote { font-size: 19px; line-height: 1.4; }
.reference { background: var(--reference-soft); border: 1px solid var(--line); }
.reference .eyebrow { color: var(--reference); }
audio { width: 100%; height: 36px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 14px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; display: grid; gap: 8px; align-content: start; }
.card h3 { margin: 0; font-size: 15px; }
.scores { font-family: var(--mono); font-size: 12px; color: var(--muted); }
.candidates { display: grid; gap: 6px; border-top: 1px dashed var(--line); padding-top: 8px; }
.candidate { display: grid; gap: 2px; font-size: 12px; color: var(--muted); }
.candidate.chosen { color: var(--accent); font-weight: 600; }
.hint { font-size: 12px; color: var(--muted); }
.blind .scores, .blind .candidates { display: none; }
@media (max-width: 760px) { .layout { grid-template-columns: 1fr; height: auto; } aside { max-height: 45vh; } }
</style>
</head>
<body>
<div class="layout">
  <aside>
    <header>
      <h1>Écoute S→A</h1>
      <input type="search" id="search" placeholder="Chercher une phrase ou un son">
      <div class="toggles">
        <label><input type="checkbox" id="blind"> Mode aveugle : noms cachés, ordre mélangé</label>
        <label><input type="checkbox" id="candidates"> Montrer tous les candidats et le choix retenu</label>
      </div>
    </header>
    <ol id="list"></ol>
  </aside>
  <main id="main"></main>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);
const list = document.getElementById("list"), main = document.getElementById("main");
const blind = document.getElementById("blind"), showCandidates = document.getElementById("candidates");
let current = 0;
const escape = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fmt = v => v === undefined ? "–" : v.toFixed(2);

function renderList(filter = "") {
  const query = filter.toLowerCase();
  list.innerHTML = data.items.map((item, i) => {
    const hit = !query || (item.transcript + " " + item.caption).toLowerCase().includes(query);
    return hit ? `<li><button data-i="${i}" aria-current="${i === current}"><span class="index">${String(i + 1).padStart(3, "0")} · ${escape(item.id)}</span><span class="text">${escape(item.transcript)}</span></button></li>` : "";
  }).join("");
}

function shuffled(items, seed) {
  const copy = items.slice();
  let s = seed + 1;
  for (let i = copy.length - 1; i > 0; i--) { s = (s * 9301 + 49297) % 233280; const j = Math.floor(s / 233280 * (i + 1)); [copy[i], copy[j]] = [copy[j], copy[i]]; }
  return copy;
}

function renderItem() {
  const item = data.items[current];
  const systems = blind.checked ? shuffled(item.systems, current) : item.systems;
  main.classList.toggle("blind", blind.checked);
  main.innerHTML = `
    <section class="input"><div class="eyebrow">Entrée S · la phrase parlée</div>
      <div class="quote">« ${escape(item.transcript)} »</div><audio controls preload="none" src="${item.speech}"></audio></section>
    <section class="reference"><div class="eyebrow">Vraie ambiance A</div>
      <div>${escape(item.caption)}</div><audio controls preload="none" src="${item.reference}"></audio></section>
    <section><div class="eyebrow">Ambiances générées</div><div class="grid">${systems.map((s, k) => `
      <article class="card"><h3>${blind.checked ? "Système " + String.fromCharCode(65 + k) : escape(s.name)}</h3>
        <audio controls preload="none" src="${s.audio}"></audio>
        <div class="scores">CLAP AudioLDM ${fmt(s.scores.audioldm_clap)} · LAION ${fmt(s.scores.laion_clap)}</div>
        ${showCandidates.checked && s.candidates.length ? `<div class="candidates">${s.candidates.map((c, j) => `
          <div class="candidate ${j === s.chosen ? "chosen" : ""}">Candidat ${j + 1}${c.score !== null ? " · score " + c.score.toFixed(2) : ""}${j === s.chosen ? " · choisi" : ""}
          <audio controls preload="none" src="${c.audio}"></audio></div>`).join("")}</div>` : ""}
      </article>`).join("")}</div>
      <p class="hint">Un score CLAP plus élevé indique une plus grande ressemblance avec la référence selon cet encodeur. Utilise les flèches haut et bas pour changer de phrase.</p></section>`;
  renderList(document.getElementById("search").value);
}

list.addEventListener("click", e => { const b = e.target.closest("button"); if (b) { current = +b.dataset.i; renderItem(); } });
document.getElementById("search").addEventListener("input", e => renderList(e.target.value));
blind.addEventListener("change", renderItem);
showCandidates.addEventListener("change", renderItem);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" && e.target.type === "search") return;
  if (e.key === "ArrowDown") { current = Math.min(current + 1, data.items.length - 1); renderItem(); e.preventDefault(); }
  if (e.key === "ArrowUp") { current = Math.max(current - 1, 0); renderItem(); e.preventDefault(); }
});
renderItem();
</script>
</body>
</html>
"""


def url_for(path: Path, root: Path) -> str:
    return "/" + Path(os.path.relpath(path, root)).as_posix()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--scores", default=None)
    parser.add_argument("--system", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_config()
    root = Path(args.root)
    sample_ids = PairEmbeddings.load(args.embeddings).sample_ids
    rows = {r["sample_id"]: r for r in read_jsonl(Path(cfg.paths.data) / "manifests" / "s2a" / "test.jsonl")}
    scores = json.loads(Path(args.scores).read_text(encoding="utf-8"))["scores"] if args.scores else {}
    ttas = Path(cfg.paths.ttas)

    systems = []
    for value in args.system:
        name, folder = value.split("=", 1)
        folder = Path(folder)
        manifest = folder / "manifest.jsonl"
        extras = {r["sample_id"]: r["model_extra"] for r in read_jsonl(manifest)} if manifest.exists() else {}
        audio_dir = folder / "audio" if manifest.exists() else folder
        systems.append((name, folder, audio_dir, extras))

    items = []
    for sample_id in sample_ids:
        row = rows[sample_id]
        entries = []
        for name, folder, audio_dir, extras in systems:
            extra = extras.get(sample_id, {})
            candidate_scores = extra.get("scores") or []
            has_scores = any(candidate_scores)
            candidates = [
                {"audio": url_for(folder / path, root), "score": candidate_scores[k] if has_scores else None}
                for k, path in enumerate(extra.get("candidate_files", []))
            ]
            entries.append(
                {
                    "name": name,
                    "audio": url_for(audio_dir / f"{sample_id}.wav", root),
                    "scores": scores.get(name, {}).get(sample_id, {}),
                    "candidates": candidates,
                    "chosen": extra.get("chosen", -1),
                }
            )
        items.append(
            {
                "id": sample_id,
                "transcript": row["speech_text"],
                "caption": row["audio_cap"],
                "speech": url_for(ttas / "speech" / f"{sample_id}.wav", root),
                "reference": url_for(ttas / "audio" / f"{sample_id}.wav", root),
                "systems": entries,
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"items": items}, ensure_ascii=False).replace("</", "<\\/")
    output.write_text(TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    print(f"{len(items)} phrases, {len(systems)} systemes -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
