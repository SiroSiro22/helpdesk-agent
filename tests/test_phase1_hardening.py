"""Tests cho Chặng 1 Hardening: config, PII redaction, TTL cache, memory tool, session isolation, compaction, budgets."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

from src.agent import (
    SYSTEM_PROMPT,
    HelpdeskSession,
    compact_history,
    fast_classify_intent,
    run_helpdesk_agent,
)
from src.cache_manager import FAQResponseCache
from src.config import BRAND_VOICE_GUIDELINES, get_settings
from src.memory import CustomerMemoryStore
from src.observability.audit_log import AuditLogger
from src.security.pii import mask_address, mask_phone, redact_pii
from src.tools import (
    READ_ONLY_TOOL_CACHE,
    clear_tool_cache,
    siro_create_ticket,
    siro_lookup_inventory,
    siro_lookup_order,
    siro_save_memory,
)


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
        self.received_messages: list[list[dict]] = []
        self.received_models: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.received_models.append(kwargs.get("model", ""))
        self.received_messages.append(list(kwargs.get("messages", [])))
        return self._responses.pop(0)


def test_config_reads_fast_model_and_trace_flag(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "Qwen-27B")
    monkeypatch.setenv("LLM_FAST_MODEL", "Qwen-7B-Fast")
    monkeypatch.setenv("TRACE_LOG_CONTENT", "false")
    monkeypatch.setenv("MAX_TOKEN_BUDGET", "16000")

    s = get_settings(load_env_file=False)
    assert s.main_model == "Qwen-27B"
    assert s.fast_model == "Qwen-7B-Fast"
    assert s.trace_log_content is False
    assert s.max_token_budget == 16000


def test_pii_redaction_and_audit_logger(tmp_path):
    assert mask_phone("0900000001") == "090****001"
    assert mask_address("Số 10 Đường A, Quận 5, TP.HCM") == "[REDACTED], Quận 5, TP.HCM"

    payload = {
        "phone": "0900000001",
        "shipping_address": "Số 10 Đường A, Quận 5, TP.HCM",
        "customer_name": "Nguyễn Minh An",
        "note": "Gọi 0900000001 kèm key sk-1234567890abcdef",
    }
    redacted = redact_pii(payload, log_content=False)
    assert redacted["phone"] == "090****001"
    assert "Số 10" not in redacted["shipping_address"]
    assert "Nguyễn Minh An" not in redacted["customer_name"]
    assert "sk-1234567890abcdef" not in redacted["note"]
    assert "0900000001" not in redacted["note"]

    # Ngay cả khi log_content=True, API key/secret vẫn luôn bị xóa
    with_content = redact_pii(payload, log_content=True)
    assert "sk-1234567890abcdef" not in with_content["note"]

    audit_file = tmp_path / "audit.jsonl"
    logger = AuditLogger(run_id="r1", session_id="s1", trace_file=audit_file, log_content=False)
    logger.record("tool_call", tool="siro_lookup_order", observation=payload)
    logger.flush()

    written = audit_file.read_text(encoding="utf-8")
    assert "0900000001" not in written
    assert "sk-1234567890abcdef" not in written
    assert "090****001" in written


def test_readonly_ttl_cache_hits_and_invalidates_on_file_change(tmp_path):
    clear_tool_cache()
    inv_file = tmp_path / "inventory.json"
    inv_file.write_text(
        json.dumps([{"sku": "KB-TEST", "product_name": "Keychron Test", "category": "Bàn phím", "stock_qty": 5}]),
        encoding="utf-8",
    )

    r1 = siro_lookup_inventory("KB-TEST", inventory_file=inv_file)
    assert r1["ok"] is True
    assert READ_ONLY_TOOL_CACHE.misses == 1
    assert READ_ONLY_TOOL_CACHE.hits == 0

    r2 = siro_lookup_inventory("KB-TEST", inventory_file=inv_file)
    assert r2["ok"] is True
    assert READ_ONLY_TOOL_CACHE.hits == 1

    # Sửa file trên đĩa -> mtime đổi -> cache tự vô hiệu
    time.sleep(0.02)
    inv_file.write_text(
        json.dumps([{"sku": "KB-TEST", "product_name": "Keychron Test", "category": "Bàn phím", "stock_qty": 9}]),
        encoding="utf-8",
    )
    os.utime(inv_file, None)
    r3 = siro_lookup_inventory("KB-TEST", inventory_file=inv_file)
    assert r3["items"][0]["stock_qty"] == 9


def test_ticket_id_monotonic_after_deletion(tmp_path):
    tickets_file = tmp_path / "tickets.json"
    tickets_file.write_text(
        json.dumps(
            [
                {
                    "ticket_id": "TK-0005",
                    "order_id": "DH-2026-002",
                    "issue_type": "bao_hanh",
                    "note": "Phiếu cũ",
                    "phone": "0900000002",
                    "idempotency_key": "old-key",
                    "status": "open",
                    "created_at": "2026-12-18T00:00:00+00:00",
                }
            ]
        ),
        encoding="utf-8",
    )
    res = siro_create_ticket(
        order_id="DH-2026-002",
        issue_type="doi_tra",
        note="Tạo phiếu mới sau khi xóa phiếu 1-4",
        idempotency_key="new-key-002",
        tickets_file=tickets_file,
    )
    assert res["ok"] is True
    assert res["ticket"]["ticket_id"] == "TK-0006"


def test_siro_save_memory_tool_and_session_recall(tmp_path):
    mem_file = tmp_path / "memory.json"
    store = CustomerMemoryStore(mem_file)

    err = siro_save_memory("contact_preference", "Sau 19h", customer_id=None, memory_store=store)
    assert err["ok"] is False and err["error"] == "missing_customer_id"

    # Agent gọi siro_save_memory trong phiên 1
    c1 = FakeClient(
        [
            _fake_resp('{"intent": "order_lookup", "order_id": "DH-2026-001"}'),
            _fake_resp(
                tool_calls=[
                    {
                        "id": "m1",
                        "name": "siro_save_memory",
                        "arguments": '{"key": "contact_preference", "value": "Gọi sau 20h", "durable": true}',
                    }
                ],
                finish_reason="tool_calls",
            ),
            _fake_resp("Đã lưu sở thích liên hệ sau 20h cho bạn."),
        ]
    )
    s1 = HelpdeskSession(session_id="sess-save-1", memory_store=store, client=c1)
    r1 = s1.send("Đơn DH-2026-001 nhớ gọi mình sau 20h nhé.")
    assert r1.stop_reason == "completed"
    assert store.recall("KH-001")[0]["value"] == "Gọi sau 20h"
    assert store.recall("KH-001")[0]["source"] == "sess-save-1"


def test_memory_block_not_duplicated_and_selective_by_intent(tmp_path):
    mem_file = tmp_path / "memory.json"
    store = CustomerMemoryStore(mem_file)
    store.upsert_fact("KH-001", "contact_preference", "Sau 19h tối", source="s0", record_date="2026-12-18")
    store.upsert_fact("KH-001", "budget", "10 triệu", source="s0", record_date="2026-12-18")

    client = FakeClient(
        [
            _fake_resp('{"intent": "order_lookup", "order_id": "DH-2026-001"}'),
            _fake_resp("Đơn DH-2026-001 đang giao."),
            _fake_resp('{"intent": "order_lookup", "order_id": "DH-2026-004"}'),
            _fake_resp("Đơn DH-2026-004 đã giao."),
        ]
    )
    session = HelpdeskSession(session_id="sess-nodup", customer_id="KH-001", memory_store=store, client=client)
    session.send("Xem đơn DH-2026-001")
    session.send("Xem thêm đơn DH-2026-004")

    # Turn 1 (index 1 trong received_messages vì index 0 là classify_intent) chỉ nạp contact_preference (không nạp budget)
    turn1_user_msg = client.received_messages[1][-1]["content"]
    assert "Sau 19h tối" in turn1_user_msg
    assert "10 triệu" not in turn1_user_msg

    # Turn 2 (index 3) KHÔNG lặp lại [Customer Memory] vì không có thay đổi
    turn2_user_msg = client.received_messages[3][-1]["content"]
    assert "[Customer Memory" not in turn2_user_msg


def test_session_isolation_blocks_cross_customer_order_access(tmp_path):
    # Direct tool check
    denied = siro_lookup_order(order_id="DH-2026-002", allowed_customer_id="KH-001")
    assert denied["ok"] is False
    assert denied["error"] == "access_denied_customer_mismatch"

    # Session đã gắn KH-001 cố tra đơn DH-2026-002 (của KH-002)
    client = FakeClient(
        [
            _fake_resp('{"intent": "order_lookup", "order_id": "DH-2026-002"}'),
            _fake_resp(
                tool_calls=[{"id": "c1", "name": "siro_lookup_order", "arguments": '{"order_id": "DH-2026-002"}'}],
                finish_reason="tool_calls",
            ),
            _fake_resp("Xin lỗi, đơn DH-2026-002 không thuộc tài khoản của bạn."),
        ]
    )
    session = HelpdeskSession(
        session_id="sess-iso",
        customer_id="KH-001",
        memory_store=CustomerMemoryStore(tmp_path / "mem.json"),
        client=client,
    )
    res = session.send("Xem giúp tôi đơn DH-2026-002")
    assert session.customer_id == "KH-001"
    tool_span = [s for s in res.trace if s["event"] == "tool_call"][0]
    assert tool_span["observation"]["ok"] is False
    assert tool_span["observation"]["error"] == "access_denied_customer_mismatch"


def test_intent_schema_error_handled_gracefully_and_fast_model_routing():
    client = FakeClient(
        [
            _fake_resp("not-json-1"),
            _fake_resp("not-json-2"),
            _fake_resp("not-json-3"),
        ]
    )
    res = run_helpdesk_agent(
        "Xin chào",
        client=client,
        model="Qwen-27B",
        fast_model="Qwen-7B-Fast",
        classify_first=True,
    )
    assert res.stop_reason == "intent_schema_error"
    assert client.received_models == ["Qwen-7B-Fast", "Qwen-7B-Fast", "Qwen-7B-Fast"]
    assert res.trace[0]["event"] == "intent_classification_failed"


def test_compact_history_and_token_budget():
    big_tool_json = json.dumps({"ok": True, "message": "Loaded skill", "content": "X" * 1200})
    history = [
        {"role": "system", "content": "STATIC_SYS"},
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "tool_call_id": "t1", "content": big_tool_json},
        {"role": "assistant", "content": "Ans 1"},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "content": "Ans 2"},
        {"role": "user", "content": "Turn 3"},
        {"role": "assistant", "content": "Ans 3"},
    ]
    compacted = compact_history(history, keep_recent_turns=2, max_old_tool_chars=200)
    assert compacted[0]["content"] == "STATIC_SYS"
    assert len(compacted) == len(history)
    assert "_compacted" in compacted[3]["content"]
    assert len(compacted[3]["content"]) < 200

    # Kiểm tra dừng khi vượt token budget
    client = FakeClient(
        [
            _fake_resp(
                tool_calls=[{"id": "c1", "name": "siro_lookup_inventory", "arguments": '{"query": "Keychron"}'}],
                finish_reason="tool_calls",
                pt=900,
                ct=200,
            )
        ]
    )
    res = run_helpdesk_agent("Tra kho", client=client, classify_first=False, max_token_budget=1000)
    assert res.stop_reason == "token_budget_exceeded"


def test_brand_voice_guidelines_included_in_system_prompt():
    assert "mình" in BRAND_VOICE_GUIDELINES
    assert "bạn" in BRAND_VOICE_GUIDELINES
    assert BRAND_VOICE_GUIDELINES in SYSTEM_PROMPT
    assert "<available_skills>" in SYSTEM_PROMPT


def test_sliding_window_summarizes_very_long_history():
    history = [{"role": "system", "content": "STATIC_SYS"}]
    for i in range(1, 16):
        history.append({"role": "user", "content": f"Câu hỏi lượt {i}"})
        history.append({"role": "assistant", "content": f"Trả lời lượt {i}"})

    compacted = compact_history(history, max_history_turns=5)
    assert compacted[0]["content"] == "STATIC_SYS"
    assert "[Tóm tắt hội thoại trước đó]" in compacted[1]["content"]
    user_msgs = [m for m in compacted if m["role"] == "user"]
    assert len(user_msgs) == 5
    assert user_msgs[0]["content"] == "Câu hỏi lượt 11"


def test_transient_api_error_retries_and_recovers(monkeypatch):
    monkeypatch.setattr("src.agent.time.sleep", lambda _s: None)
    attempts = {"n": 0}

    def flaky_create(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("transient network glitch")
        return _fake_resp("Đã kết nối lại thành công.")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=flaky_create)))
    res = run_helpdesk_agent("Xin chào", client=client, classify_first=False)
    assert attempts["n"] == 2
    assert res.stop_reason == "completed"
    assert "thành công" in res.answer


def test_fast_regex_classifier_skips_extra_llm_call_for_simple_lookup():
    assert fast_classify_intent("Kiểm tra đơn DH-2026-001 giúp mình").intent == "order_lookup"
    assert fast_classify_intent("Đơn DH-2026-001 bị lỗi muốn đổi trả") is None

    # Khi bật use_fast_regex_classifier=True, FakeClient chỉ cần 1 response cho vòng chính (không gọi classify LLM)
    client = FakeClient([_fake_resp("Đơn DH-2026-001 đang giao.")])
    res = run_helpdesk_agent(
        "Xem đơn DH-2026-001",
        client=client,
        classify_first=True,
        use_fast_regex_classifier=True,
    )
    assert res.stop_reason == "completed"
    assert res.classification is not None and res.classification.order_id == "DH-2026-001"
    assert res.trace[0]["model"] == "regex_fast_path"
    assert len(client.received_messages) == 1
    # Kiểm tra [Intent] đã bỏ các trường null (exclude_none=True)
    assert '"phone":null' not in client.received_messages[0][-1]["content"]


def test_multi_order_lookup_returns_compact_summary_and_faq_cache_saves_llm_call():
    multi = siro_lookup_order(phone="0900000001")
    assert multi["ok"] is True
    assert multi["summary_mode"] is True
    assert "shipping_address" not in multi["orders"][0]
    assert "item_count" in multi["orders"][0]

    single = siro_lookup_order(order_id="DH-2026-001")
    assert single["ok"] is True
    assert single["summary_mode"] is False
    assert "shipping_address" in single["orders"][0]

    faq_cache = FAQResponseCache(ttl_seconds=300)
    client = FakeClient(
        [
            _fake_resp('{"intent": "policy_question"}'),
            _fake_resp("Phí ship nội thành TP.HCM là 30.000đ, miễn phí cho đơn từ 1.000.000đ."),
            _fake_resp('{"intent": "policy_question"}'),
            # Lượt 2 trùng câu hỏi FAQ -> KHÔNG cần response cho vòng chính (0 LLM call chính)
        ]
    )
    r1 = run_helpdesk_agent("Phí ship bao nhiêu?", client=client, response_cache=faq_cache)
    r2 = run_helpdesk_agent("  phí ship bao nhiêu  ", client=client, response_cache=faq_cache)
    assert r1.steps_used == 1
    assert r2.steps_used == 0
    assert r2.answer == r1.answer
    assert faq_cache.hits == 1
    assert r2.trace[-1]["event"] == "faq_cache_hit"


def test_pr_review_fixes_security_cache_isolation_and_runtime_settings(tmp_path, monkeypatch):
    # 1. Shared FAQ cache không bao giờ lưu/dùng câu trả lời khi có Customer Memory cá nhân hóa
    mem_store = CustomerMemoryStore(tmp_path / "mem.json")
    mem_store.upsert_fact("KH-001", "budget", "5 triệu", source="s1", record_date="2026-12-18")
    faq_cache = FAQResponseCache(ttl_seconds=300)
    c_mem = FakeClient(
        [
            _fake_resp('{"intent": "inventory_check"}'),
            _fake_resp("Với ngân sách 5 triệu của bạn, chọn Keychron K2 Pro nhé."),
            _fake_resp('{"intent": "inventory_check"}'),
            _fake_resp("SiroTech có nhiều bàn phím từ 2.490.000đ."),
        ]
    )
    r_kh1 = run_helpdesk_agent(
        "Tư vấn bàn phím",
        client=c_mem,
        customer_id="KH-001",
        memory_store=mem_store,
        response_cache=faq_cache,
    )
    r_guest = run_helpdesk_agent("Tư vấn bàn phím", client=c_mem, response_cache=faq_cache)
    assert "5 triệu" in r_kh1.answer
    assert "5 triệu" not in r_guest.answer
    assert faq_cache.hits == 0

    # 2. siro_save_memory chặn lưu mật khẩu / API key / secret
    bad_key = siro_save_memory("password", "my-pass-123", customer_id="KH-001", memory_store=mem_store)
    bad_val = siro_save_memory("note", "key là sk-1234567890abcdef", customer_id="KH-001", memory_store=mem_store)
    assert bad_key["ok"] is False and bad_key["error"] == "sensitive_data_blocked"
    assert bad_val["ok"] is False and bad_val["error"] == "sensitive_data_blocked"

    # 3. REFERENCE_DATE và TOOL_CACHE_TTL_SECONDS đọc động từ env
    monkeypatch.setenv("REFERENCE_DATE", "2027-01-15")
    saved = siro_save_memory("os", "Linux", customer_id="KH-001", memory_store=mem_store)
    assert saved["ok"] is True
    assert saved["record"]["date"] == "2027-01-15"

    clear_tool_cache()
    monkeypatch.setenv("TOOL_CACHE_TTL_SECONDS", "0")
    inv_file = tmp_path / "inv.json"
    inv_file.write_text(
        json.dumps([{"sku": "KB-1", "product_name": "Keychron", "category": "Bàn phím", "stock_qty": 3}]),
        encoding="utf-8",
    )
    siro_lookup_inventory("Keychron", inventory_file=inv_file)
    siro_lookup_inventory("Keychron", inventory_file=inv_file)
    assert READ_ONLY_TOOL_CACHE.hits == 0

    # 4. Final response vượt token budget bị chặn cứng + đọc MAX_TOKEN_BUDGET từ env
    monkeypatch.setenv("MAX_TOKEN_BUDGET", "500")
    c_budget = FakeClient([_fake_resp("Trả lời dài...", pt=400, ct=200)])
    r_budget = run_helpdesk_agent("Xin chào", client=c_budget, classify_first=False)
    assert r_budget.stop_reason == "token_budget_exceeded"

    # 5. LLM_FAST_MODEL và timeout truyền xuống provider
    monkeypatch.setenv("MAX_TOKEN_BUDGET", "32000")
    monkeypatch.setenv("LLM_FAST_MODEL", "Qwen-7B-EnvFast")
    seen_timeouts: list[float | None] = []
    seen_models: list[str] = []

    def inspect_create(**kwargs):
        seen_models.append(kwargs.get("model", ""))
        seen_timeouts.append(kwargs.get("timeout"))
        return _fake_resp('{"intent": "general_support"}') if len(seen_models) == 1 else _fake_resp("Chào bạn!")

    c_inspect = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=inspect_create)))
    r_env = run_helpdesk_agent("Chào", client=c_inspect, model="Qwen-27B", timeout_seconds=15.0)
    assert r_env.stop_reason == "completed"
    assert seen_models == ["Qwen-7B-EnvFast", "Qwen-27B"]
    assert all(t is not None and 0 < t <= 15.0 for t in seen_timeouts)
