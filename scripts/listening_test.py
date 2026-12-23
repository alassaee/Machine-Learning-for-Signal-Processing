"""Serve the blind listening pilot, optionally with a loopback-only results page."""

import argparse
import json
import re
import sys
from contextlib import ExitStack
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.eval.listening import ADMIN_PAGE, PAGE, ListeningTest, load_listening_test


class ListeningServer(ThreadingHTTPServer):
    def __init__(
        self, address: tuple[str, int], test: ListeningTest, *, admin: bool = False, admin_only: bool = False
    ):
        admin = admin or admin_only
        if admin and address[0] not in ("127.0.0.1", "localhost"):
            raise ValueError("L’administration requiert une écoute locale sur 127.0.0.1.")
        self.test = test
        self.admin = admin
        self.admin_only = admin_only
        super().__init__(address, Handler)

    def handle_error(self, request, client_address) -> None:
        # ThreadingHTTPServer would otherwise log the client's IP on disconnects.
        error = sys.exc_info()[1]
        if not isinstance(error, ConnectionError):
            print(f"Listening request failed ({type(error).__name__})", file=sys.stderr)


class Handler(BaseHTTPRequestHandler):
    server: ListeningServer

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        test = self.server.test
        if self.server.admin_only and not path.startswith("/admin"):
            self.not_found()
        elif path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/data":
            self.reply_json(test.public_data())
        elif path.startswith("/audio/") and path.count("/") == 2:
            self.audio(test.anonymous_audio(path.removeprefix("/audio/")))
        elif self.server.admin and self.client_address[0] == "127.0.0.1" and path.startswith("/admin"):
            self.admin_get(path)
        else:
            self.not_found()

    def admin_get(self, path: str) -> None:
        test = self.server.test
        if path in ("/admin", "/admin/"):
            self.reply(ADMIN_PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/admin/api/data":
            self.reply_json(test.admin_data())
        elif path == "/admin/api/ratings" and not test.ridge:
            self.reply_json(test.read())
        elif path == "/admin/api/ridge" and test.ridge:
            from cosynth.eval.ridge_summary import summarize_ridge

            self.reply_json(summarize_ridge(test))
        elif path.startswith("/admin/audio/") and path.count("/") == 5:
            _, _, _, direction, source, name = path.split("/")
            self.audio(test.audio_file(direction, source, name.removesuffix(".wav")))
        else:
            self.not_found()

    def audio(self, file: Path | None) -> None:
        if not file or not file.is_file():
            self.not_found()
            return
        # Handle mobile audio players that first request only the WAV header or seek.
        data = file.read_bytes()
        size = len(data)
        requested = self.headers.get("Range")
        if not requested:
            self.reply(data, "audio/wav", headers={"Accept-Ranges": "bytes"})
            return
        match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", requested)
        start, end = match.groups() if match else ("", "")
        first = int(start) if start else max(0, size - int(end or 0))
        last = min(size - 1, int(end)) if start and end else size - 1
        if first > last:
            self.reply(
                b"",
                "audio/wav",
                HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                {"Content-Range": f"bytes */{size}"},
            )
            return
        self.reply(
            data[first : last + 1],
            "audio/wav",
            HTTPStatus.PARTIAL_CONTENT,
            {
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {first}-{last}/{size}",
            },
        )

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        test = self.server.test
        methods = {
            "/api/start": (test.start, set()),
            "/api/resume": (test.resume, {"code"}),
            "/api/ratings": (test.submit, {"code", "task", "ratings"}),
        }
        if self.server.admin_only or path not in methods:
            self.not_found()
            return
        if self.headers.get_content_type() != "application/json":
            self.reply_json(
                {"error": "Envoie les données au format JSON."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE
            )
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32_768:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            method, fields = methods[path]
            if not isinstance(data, dict) or set(data) != fields:
                raise ValueError
        except (ValueError, RecursionError):
            self.reply_json({"error": "Requête incomplète ou mal formée."}, HTTPStatus.BAD_REQUEST)
            return
        try:
            state = method(**data)
        except (OSError, json.JSONDecodeError):
            self.reply_json(
                {"error": "Stockage indisponible. Réessaie plus tard."}, HTTPStatus.INTERNAL_SERVER_ERROR
            )
            return
        except ValueError as error:
            self.reply_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        self.reply_json(state)

    def not_found(self) -> None:
        self.reply_json({"error": "Ressource introuvable."}, HTTPStatus.NOT_FOUND)

    def reply(
        self,
        body: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
        headers: dict | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Audio playback canceled by the listener.

    def reply_json(self, value, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.reply(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json", status)

    def log_message(self, format: str, *args) -> None:
        # The default access log includes the listener's address and audio tokens.
        pass


def running_locally(test, port: int, admin_port: int) -> bool:
    """A second click on the Windows launcher should reuse the same collection."""
    for number, path in ((port, "/api/data"), (admin_port, "/admin/api/data")):
        conn = HTTPConnection("127.0.0.1", number, timeout=2)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            if response.status != 200:
                return False
            data = json.loads(response.read(1_000_000))
            if data != (test.public_data() if number == port else test.admin_data()):
                return False
        except (HTTPException, OSError, ValueError):
            return False
        finally:
            conn.close()
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--ratings", help="Ratings JSONL file, with a sibling .sessions.jsonl file for resume codes"
    )
    parser.add_argument(
        "--per-direction", type=int, help="Number of examples per direction, capped at the pool size"
    )
    parser.add_argument("--seed", type=int, help="Sampling seed shared by all listeners")
    parser.add_argument("--admin", action="store_true", help="Enable /admin for local review only")
    parser.add_argument("--admin-port", type=int, help="Separate read-only local admin port")
    parser.add_argument("--ridge", action="store_true", help="New listening study with both Ridge selectors")
    parser.add_argument(
        "--open", action="store_true", help="Open the local listening page in the default browser"
    )
    args = parser.parse_args()
    if args.admin and args.host not in ("127.0.0.1", "localhost"):
        parser.error("--admin requires --host 127.0.0.1 or localhost")
    if args.admin and args.admin_port is not None:
        parser.error("Choisis --admin ou --admin-port.")
    cfg = load_config("listening", "listening_ridge") if args.ridge else load_config("listening")
    for key in ("ratings", "per_direction", "seed"):
        value = getattr(args, key)
        if value is not None:
            cfg.listening[key] = value
    if (
        args.ridge
        and Path(cfg.listening.ratings).resolve()
        == Path(load_config("listening").listening.ratings).resolve()
    ):
        parser.error("L’étude avec Ridge exige un fichier de notes distinct.")
    try:
        test = load_listening_test(cfg, admin=args.admin or args.admin_port is not None)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    missing = test.missing_files(all_items=args.admin or args.admin_port is not None)
    if missing:
        print(f"{len(missing)} audio files are missing, for example {missing[0]}")
        return 1
    port = cfg.listening.port if args.port is None else args.port
    if args.open and args.ridge and args.admin_port and running_locally(test, port, args.admin_port):
        import webbrowser

        webbrowser.open(f"http://127.0.0.1:{port}/")
        return 0
    with ExitStack() as stack:
        server = stack.enter_context(ListeningServer((args.host, port), test, admin=args.admin))
        if args.admin_port is not None:
            admin = stack.enter_context(
                ListeningServer(("127.0.0.1", args.admin_port), test, admin_only=True)
            )
            Thread(target=admin.serve_forever, daemon=True).start()
            stack.callback(admin.shutdown)
            print(f"Admin http://127.0.0.1:{admin.server_port}/admin", flush=True)
        url = f"http://{args.host}:{server.server_port}"
        print(f"{len(test.tasks)} examples per listener, ratings in {test.ratings}")
        print(f"open {url}" + (f" or {url}/admin" if args.admin else ""), flush=True)
        if args.open:
            import webbrowser

            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
