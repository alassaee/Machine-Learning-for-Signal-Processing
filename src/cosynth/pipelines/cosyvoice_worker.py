import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()

    sys.stdin.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    replies, sys.stdout = sys.stdout, sys.stderr
    for path in (Path(args.source_dir), Path(args.source_dir) / "third_party" / "Matcha-TTS"):
        sys.path.insert(0, str(path))

    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel

    def reply(message: dict) -> None:
        replies.write(json.dumps(message) + "\n")
        replies.flush()

    model = AutoModel(model_dir=args.model_dir, fp16=args.fp16)
    sample_rate = int(model.sample_rate)
    reply({"sample_rate": sample_rate})
    for line in sys.stdin:
        request = json.loads(line)
        errors = []
        for attempt in range(args.attempts):
            try:
                chunks = [
                    item["tts_speech"].detach().cpu()
                    for item in model.inference_zero_shot(
                        request["text"], request["prompt_text"], request["prompt_wav"], stream=False
                    )
                ]
                torchaudio.save(request["output"], torch.cat(chunks, dim=1), sample_rate)
                reply({"output": request["output"], "attempts": attempt + 1})
                break
            except Exception as error:
                errors.append(repr(error))
        else:
            reply({"error": errors[-1], "attempts": args.attempts})
    return 0


if __name__ == "__main__":
    sys.exit(main())
