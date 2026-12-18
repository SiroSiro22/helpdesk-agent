"""Tests tích hợp Chặng 1: #1 Intent retry, #2 LoopDetector & budget, #3 Multi-turn & Memory, #4 Tickets."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.agent import HelpdeskSession, classify_intent, run_helpdesk_agent
from src.memory import CustomerMemoryStore


def _fake_resp(content="", tool_calls=None, finish_reason="stop", pt=100, ct=30):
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
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tcs),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
    )


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0
        self.received_messages: list[list[dict]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        self.received_messages.append(list(kwargs.get("messages", [])))
        return self._responses.pop(0)


def test_classify_intent_retries_up_to_2_and_succeeds():
    client = FakeClient(
        [
            _fake_resp(content='{"intent": "sai_roi"}'),
            _fake_resp(content="không phải json"),
            _fake_resp(content='```json\n{"intent": "order_lookup", "order_id": "dh-2026-001"}\n```'),
        ]
    )
    res = classify_intent("Tra đơn DH-2026-001", client=client, max_retries=2)
    assert client.calls == 3  # 1 lần đầu + 2 lần retry
    assert res.intent == "order_lookup"
    assert res.order_id == "DH-2026-001"


def test_classify_intent_raises_after_2_failed_retries():
    client = FakeClient(
        [
            _fake_resp(content='{"intent": "bad1"}'),
            _fake_resp(content='{"intent": "bad2"}'),
            _fake_resp(content='{"intent": "bad3"}'),
        ]
    )
    with pytest.raises(ValidationError):
        classify_intent("Xin chào", client=client, max_retries=2)
    assert client.calls == 3


def test_agent_complete_flow_and_trace_jsonl(tmp_path):
    trace_file = tmp_path / "trace.jsonl"
    client = FakeClient(
        [
            _fake_resp(content='{"intent": "order_lookup", "order_id": "DH-2026-001"}'),
            _fake_resp(
                tool_calls=[
                    {"id": "c1", "name": "siro_lookup_order", "arguments": '{"order_id": "DH-2026-001"}'}
                ],
                finish_reason="tool_calls",
            ),
            _fake_resp(content="Đơn DH-2026-001 đang giao, mã vận đơn GHN-8849201."),
        ]
    )
    res = run_helpdesk_agent("Kiểm tra đơn DH-2026-001", client=client, max_steps=5, trace_file=trace_file)
    assert res.stop_reason == "completed"
    assert res.steps_used == 2
    assert res.tool_calls_used == 1
    assert "GHN-8849201" in res.answer

    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert [l["event"] for l in lines] == ["intent_classified", "tool_call", "final_answer"]


def test_agent_loop_detection_stops_early():
    dup = _fake_resp(
        tool_calls=[{"id": "c", "name": "siro_lookup_order", "arguments": '{"order_id": "DH-9999-999"}'}],
        finish_reason="tool_calls",
    )
    client = FakeClient([dup, dup, dup, dup])
    res = run_helpdesk_agent("Tra đơn DH-9999-999", client=client, max_steps=8, max_same_action=2, classify_first=False)
    assert res.stop_reason == "loop_detected"
    assert res.steps_used == 3


def test_agent_step_budget():
    client = FakeClient(
        [
            _fake_resp(
                tool_calls=[{"id": "c1", "name": "siro_lookup_inventory", "arguments": '{"query": "Keychron"}'}],
                finish_reason="tool_calls",
            ),
            _fake_resp(
                tool_calls=[{"id": "c2", "name": "siro_lookup_inventory", "arguments": '{"query": "Logitech"}'}],
                finish_reason="tool_calls",
            ),
        ]
    )
    res = run_helpdesk_agent("Tra kho", client=client, max_steps=2, classify_first=False)
    assert res.stop_reason == "step_budget_exceeded"
    assert res.steps_used == 2


def test_agent_unknown_tool_returns_hint():
    client = FakeClient(
        [
            _fake_resp(
                tool_calls=[{"id": "c1", "name": "delete_db", "arguments": "{}"}],
                finish_reason="tool_calls",
            ),
            _fake_resp(content="Tôi không có quyền thực hiện thao tác đó."),
        ]
    )
    res = run_helpdesk_agent("Xoá dữ liệu", client=client, max_steps=4, classify_first=False)
    assert res.stop_reason == "completed"
    tool_events = [e for e in res.trace if e["event"] == "tool_call"]
    assert tool_events[0]["observation"]["ok"] is False
    assert tool_events[0]["observation"]["error"] == "unknown_tool"
    assert "hint" in tool_events[0]["observation"]


def test_multi_turn_and_returning_customer_memory_across_sessions(tmp_path):
    mem_file = tmp_path / "memory.json"
    tickets_file = tmp_path / "tickets.json"

    # Phiên 1: 2 lượt hội thoại + ghi fact bền vững
    c1 = FakeClient(
        [
            _fake_resp('{"intent": "order_lookup", "order_id": "DH-2026-001"}'),
            _fake_resp("Đơn DH-2026-001 đang giao bạn nhé."),
            _fake_resp('{"intent": "general_support"}'),
            _fake_resp("Dạ mình đã ghi nhận bạn muốn liên hệ sau 19h tối."),
        ]
    )
    s1 = HelpdeskSession(
        session_id="session-1",
        memory_store=CustomerMemoryStore(mem_file),
        client=c1,
        tickets_file=tickets_file,
    )
    r1 = s1.send("Xem đơn DH-2026-001")
    assert s1.customer_id == "KH-001"
    assert r1.stop_reason == "completed"

    r2 = s1.send("Ghi nhớ giúp mình chỉ liên hệ sau 19h tối nhé.")
    assert r2.stop_reason == "completed"
    assert len(s1.history) == 5  # system + 2*(user + assistant)
    s1.remember("contact_preference", "Chỉ liên hệ sau 19h tối", record_date="2026-12-18")

    # Phiên 2 (khởi tạo mới hoàn toàn từ đĩa): nhận ra KH-001 qua SĐT & tự inject fact Phiên 1 vào context
    c2 = FakeClient(
        [
            _fake_resp('{"intent": "order_lookup", "phone": "0900000001"}'),
            _fake_resp("Chào bạn, mình sẽ liên hệ sau 19h tối về đơn của bạn."),
        ]
    )
    s2 = HelpdeskSession(
        session_id="session-2",
        memory_store=CustomerMemoryStore(mem_file),
        client=c2,
        tickets_file=tickets_file,
    )
    r3 = s2.send("Mình quay lại kiểm tra đơn theo SĐT 0900000001")
    assert r3.customer_id == "KH-001"
    assert len(r3.recalled_memory) == 1
    assert r3.recalled_memory[0]["source"] == "session-1"
    # Xác nhận fact Phiên 1 thực sự xuất hiện trong message gửi tới LLM ở Phiên 2
    sent_to_llm = c2.received_messages[-1][-1]["content"]
    assert "Chỉ liên hệ sau 19h tối" in sent_to_llm
    assert "source=session-1" in sent_to_llm


def test_agent_executes_return_skill_and_tracks_cache_telemetry(tmp_path):
    tickets_file = tmp_path / "tickets.json"
    mem_file = tmp_path / "memory.json"
    client = FakeClient(
        [
            _fake_resp('{"intent": "warranty_return", "order_id": "DH-2026-009"}'),
            _fake_resp(
                tool_calls=[{"id": "c1", "name": "siro_load_skill", "arguments": '{"skill_name": "doi-tra-bao-hanh"}'}],
                finish_reason="tool_calls",
            ),
            _fake_resp(
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "siro_run_return_verifier",
                        "arguments": '{"order_id": "DH-2026-009", "is_defect": false, "target_sku": "KB-K2PRO"}',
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
                                "order_id": "DH-2026-009",
                                "issue_type": "doi_tra",
                                "note": "Đổi sang KB-K2PRO",
                                "idempotency_key": "req-DH-2026-009-doi_tra",
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
                finish_reason="tool_calls",
            ),
            _fake_resp(
                tool_calls=[
                    {
                        "id": "c4",
                        "name": "siro_run_return_verifier",
                        "arguments": '{"order_id": "DH-2026-009", "is_defect": false, "target_sku": "KB-K2PRO", "check_ticket": true}',
                    }
                ],
                finish_reason="tool_calls",
            ),
            _fake_resp("Đã tiếp nhận phiếu TK-0001 (VERIFIED PASSED). Tổng cần thanh toán thêm: 1.644.500đ."),
        ]
    )
    session = HelpdeskSession(
        session_id="skill-session",
        memory_store=CustomerMemoryStore(mem_file),
        client=client,
        tickets_file=tickets_file,
    )
    res = session.send("Đơn DH-2026-009 mình muốn đổi sang bàn phím KB-K2PRO", max_steps=8)
    assert res.stop_reason == "completed"
    assert res.tool_calls_used == 4
    assert session.cache_telemetry.prefix_invalidations == 0

    tool_spans = [s for s in res.trace if s["event"] == "tool_call"]
    assert [s["tool"] for s in tool_spans] == [
        "siro_load_skill",
        "siro_run_return_verifier",
        "siro_create_ticket",
        "siro_run_return_verifier",
    ]
    assert tool_spans[-1]["observation"]["verdict"] == "PASSED"

    # Kiểm tra Keep-Warm khi người dùng treo máy (tab vẫn mở, prefix 50k token)
    ping_dec = session.check_or_send_keep_warm(prefix_tokens=50_000, tab_alive=True, p_return=0.60, dry_run=True)
    assert ping_dec.should_ping is True
    assert session.cache_telemetry.keep_warm_pings_sent == 1
