#!/usr/bin/env python3
"""Launch Geometric Robotics Lab as a standalone frameless desktop app window.

Uses an ephemeral localhost HTTP server plus Brave/Chromium `--app=` mode when
available (zero extra dependencies), falling back to the default system browser.
"""

from __future__ import annotations

import functools
import http.server
import shutil
import socketserver
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_BROWSERS = ("brave-browser", "google-chrome", "chromium", "chromium-browser")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def main() -> int:
    handler = functools.partial(_QuietHandler, directory=str(ROOT))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        url = f"http://127.0.0.1:{port}/"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        browser_bin = next((shutil.which(b) for b in APP_BROWSERS if shutil.which(b)), None)
        if browser_bin:
            print(f"Launching Geometric Robotics Lab desktop window ({browser_bin}) at {url}")
            proc = subprocess.Popen([
                browser_bin,
                f"--app={url}",
                "--window-size=1440,900",
                "--class=GeometricRoboticsLab",
            ])
            try:
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
        else:
            print(f"Serving Geometric Robotics Lab at {url} (Ctrl+C to stop)")
            webbrowser.open(url)
            try:
                thread.join()
            except KeyboardInterrupt:
                pass
        httpd.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
