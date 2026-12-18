"""Script demo Chặng 1 (Tính năng #1, #2, #3, #4).

Chạy:
  .venv/bin/python scripts/demo_stage1.py --mock   # Chạy không cần API key
  .venv/bin/python scripts/demo_stage1.py          # Chạy thật với .env
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import HelpdeskSession, get_llm_client  # noqa: E402
from src.memory import CustomerMemoryStore  # noqa: E402


def _fake_resp(content="", tool_calls=None, finish_reason="stop"):
    tcs = None
    if tool_calls:
        tcs = [
            SimpleNamespace(
                id=tc["id"],
                function=SimpleNamespace(name=tc["name"], arguments=tc["arguments"]),
            )
            for tc in tool_calls
        ]
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tcs), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=40),
    )


class _DemoMockClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        return self._responses.pop(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Chặng 1 - SiroTech Helpdesk Agent")
    parser.add_argument("--mock", action="store_true", help="Chạy với Mock LLM (không cần API key)")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        mem_file = tmp_dir / "memory.json"
        tickets_file = tmp_dir / "tickets.json"
        trace_file = ROOT / "runs" / "stage1_demo.jsonl"
        if trace_file.exists():
            trace_file.unlink()

        if args.mock:
            client = _DemoMockClient(
                [
                    # Session 1 - Turn 1: tra đơn DH-2026-001
                    _fake_resp('{"intent": "order_lookup", "order_id": "DH-2026-001"}'),
                    _fake_resp(
                        tool_calls=[
                            {
                                "id": "c1",
                                "name": "siro_lookup_order",
                                "arguments": '{"order_id": "DH-2026-001"}',
                            }
                        ],
                        finish_reason="tool_calls",
                    ),
                    _fake_resp("Đơn DH-2026-001 của bạn đang giao (mã vận đơn GHN-8849201, dự kiến 2026-12-19)."),
                    # Session 2 (khách quay lại) - tạo ticket bảo hành cho DH-2026-020 dùng fact đã nhớ
                    _fake_resp('{"intent": "warranty_return", "order_id": "DH-2026-020"}'),
                    _fake_resp(
                        tool_calls=[
                            {
                                "id": "c2",
                                "name": "siro_lookup_order",
                                "arguments": '{"order_id": "DH-2026-020"}',
                            }
                        ],
                        finish_reason="tool_calls",
                    ),
                    _fake_resp(
                        tool_calls=[
                            {
                                "id": "c3",
                                "name": "siro_create_ticket",
                                "arguments": json.dumps(
                                    {
                                        "order_id": "DH-2026-020",
                                        "issue_type": "bao_hanh",
                                        "note": "Chuột MX Master 3S lỗi nút cuộn, ưu tiên liên hệ buổi tối theo sở thích khách",
                                        "idempotency_key": "demo-DH-2026-020-bh",
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        finish_reason="tool_calls",
                    ),
                    _fake_resp("Mình đã tạo phiếu bảo hành TK-0001 cho đơn DH-2026-020 và ghi chú liên hệ buổi tối sau 19h."),
                ]
            )
            model = "mock-qwen-27b"
        else:
            client, model = get_llm_client()

        # --- Phiên 1: Khách tra đơn & lưu sở thích bền vững ---
        mem_s1 = CustomerMemoryStore(mem_file)
        s1 = HelpdeskSession(
            session_id="session-1",
            memory_store=mem_s1,
            client=client,
            model=model,
            tickets_file=tickets_file,
            trace_file=trace_file,
        )
        r1 = s1.send("Kiểm tra đơn DH-2026-001 giúp mình, từ giờ có gì cứ liên hệ mình sau 19h tối nhé.")
        s1.remember("contact_preference", "Liên hệ sau 19h tối", record_date="2026-12-18")
        print(f"[Phiên 1] customer_id={s1.customer_id} | stop={r1.stop_reason}\n  -> {r1.answer}")

        # --- Phiên 2: Tiến trình mới đọc lại memory.json -> nhận ra khách quay lại ---
        mem_s2 = CustomerMemoryStore(mem_file)
        s2 = HelpdeskSession(
            session_id="session-2",
            customer_id="KH-001",
            memory_store=mem_s2,
            client=client,
            model=model,
            tickets_file=tickets_file,
            trace_file=trace_file,
        )
        r2 = s2.send("Chuột ở đơn DH-2026-020 bị lỗi con lăn, tạo phiếu bảo hành giúp mình với.")
        print(f"[Phiên 2] recalled_memory={r2.recalled_memory}\n  -> {r2.answer}")
        print(f"[Trace JSONL] Đã ghi tại: {trace_file}")


if __name__ == "__main__":
    main()
