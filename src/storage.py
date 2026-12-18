"""Tiện ích đọc/ghi JSON an toàn đa tiến trình (file lock + atomic write) cho Windows & POSIX."""

from __future__ import annotations

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@contextmanager
def file_lock(target_path: Path, *, timeout_seconds: float = 5.0, poll_interval: float = 0.02) -> Iterator[None]:
    """Khóa độc quyền theo file `.lock` bên cạnh file đích để tránh race condition khi nhiều tiến trình cùng ghi."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target_path.parent / f".{target_path.name}.lock"
    deadline = time.monotonic() + timeout_seconds

    fh = lock_path.open("a+b")
    try:
        fh.seek(0)
        if os.path.getsize(lock_path) == 0:
            fh.write(b"0")
            fh.flush()
        while True:
            try:
                if os.name == "nt":
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Không thể lấy khóa ghi cho {target_path} sau {timeout_seconds}s.")
                time.sleep(poll_interval)
        yield
    finally:
        try:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def atomic_write_json(path: Path, data: Any) -> None:
    """Ghi JSON theo kiểu atomic (file tạm cùng thư mục + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
