"""Chạy giao diện Web UI trực quan để test toàn bộ 10 tính năng SiroTech Helpdesk Agent.

Cách chạy:
  macOS:   .venv/bin/python web_ui.py
  Windows: .venv\\Scripts\\python web_ui.py
  uv:      uv run python web_ui.py
"""

from __future__ import annotations

import argparse

from src.ui.server import run_ui_server


def main() -> int:
    parser = argparse.ArgumentParser(description="SiroTech Helpdesk Agent — Interactive Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ lắng nghe (mặc định: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8501, help="Cổng HTTP (mặc định: 8501)")
    parser.add_argument("--open", action="store_true", help="Tự động mở trình duyệt mặc định")
    args = parser.parse_args()
    return run_ui_server(host=args.host, port=args.port, open_browser=args.open)


if __name__ == "__main__":
    raise SystemExit(main())
