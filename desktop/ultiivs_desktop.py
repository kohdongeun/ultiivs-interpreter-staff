"""ULTIIVS Interpreter Staff - Windows desktop program.

Runs the interpreter server inside this process and shows its UI in a desktop window, so no
separate server is needed: this PC joins the meetings, interprets and stores the minutes. A phone
on the same Wi-Fi can still control it with the Android app (address shown in Settings).

  ULTIIVS.exe              normal start
  ULTIIVS.exe --selftest   start, check every component, exit 0/1 (used by the CI build)
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

APP_NAME = "ULTIIVS Interpreter"
FROZEN = getattr(sys, "frozen", False)
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))


def data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "ULTIIVS"


def find_browser_channel() -> str | None:
    """Use the PC's own Chrome (or Edge, which every Windows 10/11 has) for the meeting bot."""
    if os.environ.get("CHROME_CHANNEL") or os.environ.get("CHROME_EXECUTABLE"):
        return os.environ.get("CHROME_CHANNEL")
    if sys.platform != "win32":
        return None
    roots = [os.environ.get(k) for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    for channel, rel in (("chrome", r"Google\Chrome\Application\chrome.exe"),
                         ("msedge", r"Microsoft\Edge\Application\msedge.exe")):
        if any(r and Path(r, rel).exists() for r in roots):
            return channel
    return "msedge"


def free_port(preferred: int) -> int:
    for port in [preferred, *range(preferred + 1, preferred + 20)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free port for the interpreter server")


def prepare_environment(port: int) -> Path:
    data = data_dir()
    (data / "logs").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("INTERPRETER_DATA_DIR", str(data))
    os.environ.setdefault("HF_HOME", str(data / "models"))  # Whisper model cache
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("INTERPRETER_UI_DIR", str(BUNDLE / "ui"))
    os.environ["BRIDGE_BASE_URL"] = f"ws://127.0.0.1:{port}"
    channel = find_browser_channel()
    if channel:
        os.environ["CHROME_CHANNEL"] = channel
    if FROZEN:
        # Windowed build has no console: send output to a log file.
        log = open(data / "logs" / "ultiivs.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log
    import logging

    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not FROZEN:  # running from a source checkout
        sys.path[:0] = [str(BUNDLE / "backend"), str(BUNDLE)]
    print(f"\n=== {APP_NAME} start {time.ctime()} port={port} browser={channel} data={data}")
    return data


class ServerThread(threading.Thread):
    def __init__(self, port: int) -> None:
        super().__init__(daemon=True)
        self.port = port
        self.server = None
        self.error: BaseException | None = None

    def run(self) -> None:
        import asyncio

        import uvicorn

        try:
            from app.main import app

            cfg = uvicorn.Config(app, host="0.0.0.0", port=self.port, log_level="info", log_config=None)
            self.server = uvicorn.Server(cfg)
            # Own event loop: the Windows default (Proactor) is what Playwright needs for Chrome.
            asyncio.run(self.server.serve())
        except BaseException as exc:  # surfaced to the user by main()
            self.error = exc
            traceback.print_exc()

    def wait_ready(self, timeout: float = 60) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.error or not self.is_alive():
                return False
            if self.server is not None and self.server.started:
                return True
            time.sleep(0.1)
        return False

    def stop(self) -> None:
        if self.server is not None:
            self.server.should_exit = True


def show_error(message: str) -> None:
    print("ERROR:", message)
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, APP_NAME, 0x10)


def open_window(url: str, server: ServerThread) -> None:
    try:
        import webview

        webview.create_window(APP_NAME, url, width=480, height=900, min_size=(380, 600))
        webview.start()
        return
    except Exception:
        traceback.print_exc()
    # Fallback: the default browser, with a small window that keeps the server alive.
    import tkinter as tk
    import webbrowser

    webbrowser.open(url)
    root = tk.Tk()
    root.title(APP_NAME)
    tk.Label(root, text=f"통역 프로그램 실행 중\n{url}\n\n이 창을 닫으면 종료됩니다.", padx=24, pady=18).pack()
    tk.Button(root, text="화면 열기", command=lambda: webbrowser.open(url)).pack(pady=(0, 16))
    root.mainloop()


def selftest(port: int) -> int:
    """Exercise each packaged component; exit code 0 only if all work."""
    import json
    import urllib.request

    failures = []

    def check(name, fn):
        try:
            detail = fn()
            print(f"[ok]   {name}{': ' + str(detail) if detail else ''}")
        except Exception as exc:
            failures.append(name)
            print(f"[FAIL] {name}: {exc!r}")
            traceback.print_exc()

    def get(path):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
            return r.read()

    check("health", lambda: json.loads(get("/health"))["status"])
    check("ui", lambda: f"{len(get('/app/'))} bytes")
    check("settings", lambda: json.loads(get("/api/settings"))["phone_urls"])
    check("glossary", lambda: len(json.loads(get("/api/glossary"))))

    def whisper():
        import ctranslate2
        import faster_whisper

        info = f"ctranslate2 {ctranslate2.__version__}, cuda devices {ctranslate2.get_cuda_device_count()}"
        size = os.environ.get("ULTIIVS_SELFTEST_WHISPER")  # e.g. "tiny": also run a real transcription
        if size:
            import numpy as np

            model = faster_whisper.WhisperModel(size, device="cpu", compute_type="int8")
            t = np.arange(16000 * 2) / 16000
            audio = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            segments, _ = model.transcribe(audio, beam_size=1, vad_filter=True)
            list(segments)
            info += f", {size} model transcribed"
        return info

    def avatar():
        from app.meeting import AvatarStreamer  # noqa: F401
        from renderer.avatars import AVATARS
        from renderer.compositor import Compositor

        comp = Compositor(AVATARS["female"])
        frame = comp.frame(0.0, 0.5, None, 0.0)
        return f"avatars {sorted(AVATARS)}, frame {frame.shape}"

    def browser():
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            b = p.chromium.launch(
                channel=os.environ.get("CHROME_CHANNEL"),
                executable_path=os.environ.get("CHROME_EXECUTABLE") or None,
                headless=True,
            )
            page = b.new_page()
            page.goto(f"http://127.0.0.1:{port}/app/")
            title = page.title()
            b.close()
        return f"{os.environ.get('CHROME_CHANNEL')} -> {title}"

    def tts():
        import asyncio

        from app.tts import synthesize

        audio = asyncio.run(synthesize("안녕하세요", "female", "ko"))
        return f"{len(audio)} bytes mp3"

    def join():
        """Join our own UI page as a 'generic' meeting: browser + media bridge + Whisper + greeting TTS."""
        def call(method, path, body=None):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}", method=method,
                data=json.dumps(body).encode() if body is not None else None,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())

        mid = call("POST", "/api/meetings", {
            # An external https site, like a real meeting: the page must reach this program
            # without a network connection to 127.0.0.1 (Chrome blocks those from public sites).
            "meeting_url": os.environ.get("ULTIIVS_SELFTEST_JOIN_URL", "https://example.com/"),
            "languages": ["ko", "id"], "character": "female",
        })["meeting_id"]
        deadline = time.time() + 600
        while time.time() < deadline:
            st = call("GET", f"/api/meetings/{mid}")
            if st["status"] in ("live", "failed"):
                break
            time.sleep(2)
        time.sleep(8)  # let the greetings play through the bridge
        call("POST", f"/api/meetings/{mid}/end")
        if st["status"] != "live":
            raise RuntimeError(f"meeting {st['status']}: {st.get('detail')} / {st.get('error')}")
        return "joined, went live, greeted, left"

    if os.environ.get("ULTIIVS_SELFTEST_JOIN"):
        check("meeting join", join)
    check("whisper runtime", whisper)
    check("avatar renderer", avatar)
    check("meeting browser", browser)
    check("edge-tts", tts)
    print("SELFTEST", "FAILED: " + ", ".join(failures) if failures else "PASSED")
    return 1 if failures else 0


def main() -> int:
    test = "--selftest" in sys.argv
    port = free_port(int(os.environ.get("ULTIIVS_PORT", "8000")))
    prepare_environment(port)
    server = ServerThread(port)
    server.start()
    if not server.wait_ready():
        show_error(f"통역 서버를 시작하지 못했습니다.\n{server.error!r}\n\n로그: {data_dir() / 'logs'}")
        return 1
    try:
        if test:
            return selftest(port)
        open_window(f"http://127.0.0.1:{port}/app/", server)
        return 0
    finally:
        server.stop()
        server.join(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
