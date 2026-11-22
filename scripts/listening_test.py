import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

from cosynth.config import load_config
from cosynth.eval.listening import PAGE, ListeningTest, load_listening_test


class Handler(BaseHTTPRequestHandler):
    test: ListeningTest

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/data":
            self.reply_json(self.test.public_data())
        elif path == "/api/ratings":
            self.reply_json(self.test.read())
        elif path.startswith("/audio/") and path.count("/") == 4:
            _, _, direction, source, name = path.split("/")
            file = self.test.audio_file(direction, source, name.removesuffix(".wav"))
            if file and file.exists():
                self.reply(file.read_bytes(), "audio/wav")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/ratings":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            rows = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            saved = self.test.save(rows)
        except (ValueError, KeyError, TypeError) as error:
            self.reply_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        self.reply_json({"saved": saved})

    def reply(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, value, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.reply(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json", status)

    def log_message(self, format: str, *args) -> None:
        if self.command == "POST":
            super().log_message(format, *args)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--ratings", default=None)
    args = parser.parse_args()

    cfg = load_config("listening", overrides=[f"listening.ratings={args.ratings}"] if args.ratings else [])
    test = load_listening_test(cfg)
    missing = test.missing_files()
    if missing:
        print(f"{len(missing)} audio files are missing, for example {missing[0]}")
        return 1
    Handler.test = test
    port = args.port or cfg.listening.port
    print(f"{len(test.items)} examples, ratings in {test.ratings}")
    print(f"open http://localhost:{port}")
    ThreadingHTTPServer((args.host, port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
