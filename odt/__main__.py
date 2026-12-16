"""Start the app and open it in the browser.

    python -m odt                     # http://127.0.0.1:8000 (or the next free port)
    python -m odt --port 9000 --no-browser
    python -m odt --host 0.0.0.0      # reachable from other devices on your network
"""
from __future__ import annotations

import argparse
import socket
import threading
import time
import urllib.request
import webbrowser


def free_port(host: str, start: int, tries: int = 20) -> int:
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:  # nothing listening there
                return port
    raise SystemExit(f"No free port found between {start} and {start + tries - 1}")


def open_when_ready(url: str, timeout: float = 120) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url + "api/health", timeout=2):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.5)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m odt", description="Real-Time Object Detection & Tracking")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None, help="default: 8000, or the next free port")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    import uvicorn  # imported late so --help is instant

    port = a.port or free_port(a.host, 8000)
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{port}/"
    print(f"\n  Object Detection & Tracking is starting at {url}\n  Press Ctrl+C to stop.\n")
    if not a.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("odt.api.main:app", host=a.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
