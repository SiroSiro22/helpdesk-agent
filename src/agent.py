"""Core Helpdesk Agent (Chặng 1 + Nâng cấp nền tảng tối ưu token, bảo mật phiên & audit log)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from src.cache_manager import (
    CacheTelemetry,
    FAQResponseCache,
    KeepWarmDecision,
    KeepWarmManager,
    compute_prefix_hash,
    extract_cached_tokens,
)
from src.config import (
    DEFAULT_AUDIT_LOG_FILE,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    HANDOFFS_FILE,
    INTENT_CLASSIFIER_SYSTEM_TEMPLATE,
    INVENTORY_FILE,
    ORDERS_FILE,
    POLICIES_DIR,
    REFUNDS_FILE,
    TICKETS_FILE,
    build_system_prompt,
    get_settings,
)
from src.handoff import create_handoff, format_handoff_message, is_explicit_handoff_request
from src.mcp_service import MCPToolExecutor
from src.memory import CustomerMemoryStore, relevant_keys_for_intent
from src.observability.audit_log import AuditLogger, write_trace_jsonl
from src.rag.citation import CITATION_RE, verify_citations
from src.rag.indexer import DEFAULT_POLICY_INDEX_FILE
from src.schemas import IntentClassification
from src.security.injection_guard import BLOCKED_INJECTION_REPLY, check_prompt_injection
from src.security.reviewer import review_answer
from src.tools import (
    TOOLS_SPEC,
    LocalToolExecutor,
    ToolExecutor,
)
from src.workflows.refund_graph import DEFAULT_REFUND_CHECKPOINT_DB, resume_refund_workflow

# Các stop_reason chuẩn (gồm cả trạng thái chuẩn bị cho Chặng 2: #7, #8, #10)
STOP_REASONS = (
    "completed",
    "truncated_max_tokens",
    "step_budget_exceeded",
    "tool_budget_exceeded",
    "token_budget_exceeded",
    "timeout_exceeded",
    "loop_detected",
    "intent_schema_error",
    "blocked_injection",
    "awaiting_approval",
    "escalated_handoff",
)


# Giữ SYSTEM_PROMPT hoàn toàn bất biến trong suốt phiên để tối ưu Prompt Caching (KV Cache Hit)
SYSTEM_PROMPT = build_system_prompt()


def get_llm_client() -> tuple[OpenAI, str]:
    settings = get_settings()
    if not settings.api_key:
        raise ValueError("Chưa cấu hình FITAI_API_KEY (hoặc OPENAI_API_KEY) trong file .env")
    return OpenAI(base_url=settings.base_url, api_key=settings.api_key), settings.main_model


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


_TRANSIENT_API_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
    TimeoutError,
    ConnectionError,
)

_ORDER_ID_RE = re.compile(r"\bDH-\d{4}-\d{3}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)\d[\d\s.\-]{7,10}\d(?!\d)")
_NON_LOOKUP_HINTS = (
    "đổi", "trả", "bảo hành", "lỗi", "hỏng", "hoàn tiền", "refund", "hủy", "huỷ", "chính sách", "tồn kho", "còn hàng", "giá",
)


def _chat_completion_with_retry(
    client: OpenAI,
    *,
    max_api_retries: int = 2,
    base_delay: float = 0.5,
    deadline: float | None = None,
    **kwargs: Any,
) -> Any:
    """Gọi chat.completions.create kèm retry/exponential backoff và giới hạn timeout theo deadline."""
    for attempt in range(max_api_retries + 1):
        call_kwargs = dict(kwargs)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Vượt quá thời gian xử lý tối đa.")
            call_kwargs["timeout"] = max(0.1, remaining)
        try:
            return client.chat.completions.create(**call_kwargs)
        except _TRANSIENT_API_ERRORS:
            if attempt == max_api_retries:
                raise
            delay = base_delay * (2**attempt)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Vượt quá thời gian xử lý tối đa.")
                delay = min(delay, remaining)
            time.sleep(delay)


def fast_classify_intent(user_text: str) -> IntentClassification | None:
    """Phân loại nhanh không cần gọi LLM cho các câu tra đơn rõ ràng (vẫn validate qua Pydantic)."""
    low = user_text.lower()
    if any(kw in low for kw in _NON_LOOKUP_HINTS):
        return None
    oid_m = _ORDER_ID_RE.search(user_text)
    phone_m = _PHONE_RE.search(user_text)
    if not oid_m and not phone_m:
        return None
    try:
        return IntentClassification.model_validate(
            {
                "intent": "order_lookup",
                "order_id": oid_m.group(0).upper() if oid_m else None,
                "phone": phone_m.group(0) if phone_m else None,
                "confidence": 0.95,
            }
        )
    except ValidationError:
        return None


def _strip_schema_titles(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_schema_titles(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_strip_schema_titles(item) for item in node]
    return node


def classify_intent(
    user_text: str,
    client: OpenAI,
    model: str = DEFAULT_MODEL,
    max_retries: int = 2,
    deadline: float | None = None,
) -> IntentClassification:
    """Tính năng #1: Phân loại ý định & trích xuất order_id/phone qua Pydantic, retry tối đa 2 lần."""
    schema_json = json.dumps(
        _strip_schema_titles(IntentClassification.model_json_schema()),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": INTENT_CLASSIFIER_SYSTEM_TEMPLATE.format(schema_json=schema_json),
        },
        {"role": "user", "content": user_text},
    ]

    for attempt in range(max_retries + 1):
        resp = _chat_completion_with_retry(
            client, model=model, messages=messages, temperature=0, deadline=deadline
        )
        raw = _strip_code_fence(resp.choices[0].message.content or "")
        try:
            return IntentClassification.model_validate_json(raw)
        except ValidationError as err:
            if attempt == max_retries:
                raise
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": f"JSON sai schema ở lỗi sau:\n{err}\nHãy trả lại duy nhất JSON thuần hợp lệ.",
                }
            )
    raise RuntimeError("Không thể phân loại ý định sau các lần retry.")


class LoopDetector:
    """Tính năng #2: Phát hiện lặp dựa trên 3 tín hiệu (hành động, observation, chuỗi lỗi)."""

    def __init__(
        self,
        max_same_action: int = 2,
        max_same_observation: int = 2,
        max_consecutive_errors: int = 3,
    ) -> None:
        self.max_same_action = max_same_action
        self.max_same_observation = max_same_observation
        self.max_consecutive_errors = max_consecutive_errors
        self._action_counts: dict[str, int] = {}
        self._obs_counts: dict[str, int] = {}
        self._error_streak = 0

    def check_action(self, tool_name: str, args: dict[str, Any]) -> str | None:
        sig = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        self._action_counts[sig] = self._action_counts.get(sig, 0) + 1
        if self._action_counts[sig] > self.max_same_action:
            return f"Lặp hành động '{sig}' quá {self.max_same_action} lần."
        return None

    def check_observation(self, tool_name: str, observation: str, is_error: bool) -> str | None:
        obs_sig = f"{tool_name}=>{observation}"
        self._obs_counts[obs_sig] = self._obs_counts.get(obs_sig, 0) + 1
        if self._obs_counts[obs_sig] > self.max_same_observation:
            return f"Tool '{tool_name}' trả về cùng kết quả quá {self.max_same_observation} lần."

        if is_error:
            self._error_streak += 1
            if self._error_streak >= self.max_consecutive_errors:
                return f"Gọi tool lỗi liên tiếp {self._error_streak} lần."
        else:
            self._error_streak = 0
        return None


def compact_history(
    messages: list[dict[str, Any]],
    *,
    keep_recent_turns: int = 2,
    max_old_tool_chars: int = 400,
    max_history_turns: int = 12,
) -> list[dict[str, Any]]:
    """Nén lịch sử hội thoại để chặn phình token trên phiên dài:

    1. Sliding Window: nếu vượt quá `max_history_turns` lượt user, tóm gọn các lượt cũ nhất
       thành 1 dòng `[Tóm tắt hội thoại trước đó]` ngay sau `SYSTEM_PROMPT`.
    2. Tool-Output Pruning: rút gọn các `role == "tool"` dài quá `max_old_tool_chars` ở các lượt
       cũ hơn `keep_recent_turns` lượt gần nhất.
    - Không bao giờ sửa `messages[0]` (SYSTEM_PROMPT) để giữ ổn định Prefix Cache.
    """
    working = [dict(m) for m in messages]
    user_indices = [i for i, m in enumerate(working) if m.get("role") == "user"]

    # 1. Sliding Window cho hội thoại cực dài (> max_history_turns)
    if len(user_indices) > max_history_turns:
        keep_from = user_indices[-max_history_turns]
        has_system = bool(working and working[0].get("role") == "system")
        head = [working[0]] if has_system else []
        dropped = working[1 if has_system else 0 : keep_from]
        summary_lines: list[str] = []
        for msg in dropped:
            role = msg.get("role")
            if role in {"user", "assistant"}:
                text = str(msg.get("content", "")).strip().splitlines()[0] if msg.get("content") else ""
                if text:
                    prefix = "Khách" if role == "user" else "Agent"
                    summary_lines.append(f"- {prefix}: {text[:100]}")
        summary_msg = {
            "role": "assistant",
            "content": "[Tóm tắt hội thoại trước đó]\n" + "\n".join(summary_lines[-8:]),
        }
        working = head + [summary_msg] + working[keep_from:]
        user_indices = [i for i, m in enumerate(working) if m.get("role") == "user"]

    if len(user_indices) <= keep_recent_turns:
        return working

    # 2. Nén tool output quá dài của những lượt cũ
    cutoff_idx = user_indices[-keep_recent_turns]
    compacted: list[dict[str, Any]] = []
    for idx, msg in enumerate(working):
        if idx < cutoff_idx and msg.get("role") == "tool":
            content = str(msg.get("content", ""))
            if len(content) > max_old_tool_chars:
                summary = _summarize_tool_payload(content)
                compacted.append({**msg, "content": summary})
                continue
        compacted.append(msg)
    return compacted


def _summarize_tool_payload(content: str) -> str:
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            stub: dict[str, Any] = {"_compacted": True, "ok": parsed.get("ok")}
            for field_name in ("message", "error", "verdict", "skill", "path", "count"):
                if field_name in parsed:
                    stub[field_name] = parsed[field_name]
            return json.dumps(stub, ensure_ascii=False)
    except Exception:
        pass
    return json.dumps(
        {"_compacted": True, "preview": content[:180] + "..."},
        ensure_ascii=False,
    )


def _memory_signature(facts: list[dict[str, Any]]) -> str:
    if not facts:
        return ""
    canonical = [(f.get("key"), f.get("value"), f.get("source"), f.get("date")) for f in facts]
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class AgentRunResult:
    run_id: str
    query: str
    classification: IntentClassification | None
    answer: str
    stop_reason: str
    steps_used: int
    tool_calls_used: int
    customer_id: str | None = None
    recalled_memory: list[dict[str, Any]] = field(default_factory=list)
    memory_signature: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    handoff: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    citation_check: dict[str, Any] | None = None


def _assistant_to_dict(msg: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        data["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return data


def _resolve_customer_id(
    customer_id: str | None,
    classification: IntentClassification | None,
    orders_file: Path,
) -> str | None:
    """Suy ra customer_id từ phiên đã gắn hoặc từ order_id/phone trong orders.json.

    Nếu phiên đã có `customer_id`, luôn giữ nguyên để tránh nhảy sang khách hàng khác (Session Isolation).
    """
    if customer_id and customer_id.strip():
        return customer_id.strip().upper()
    if classification is None or (not classification.order_id and not classification.phone):
        return None
    if not orders_file.exists():
        return None
    orders = json.loads(orders_file.read_text(encoding="utf-8"))
    for order in orders:
        if classification.order_id and order["order_id"].upper() == classification.order_id:
            return order.get("customer_id")
        if classification.phone and order["phone"] == classification.phone:
            return order.get("customer_id")
    return None


def run_helpdesk_agent(
    user_query: str,
    client: OpenAI | None = None,
    model: str | None = None,
    *,
    fast_model: str | None = None,
    session_id: str | None = None,
    customer_id: str | None = None,
    enforce_customer_isolation: bool = True,
    memory_store: CustomerMemoryStore | None = None,
    last_injected_memory_sig: str = "",
    conversation_history: list[dict[str, Any]] | None = None,
    max_steps: int = 6,
    max_tool_calls: int = 10,
    max_token_budget: int | None = None,
    timeout_seconds: float | None = None,
    max_same_action: int = 2,
    max_same_observation: int = 2,
    classify_first: bool = True,
    use_fast_regex_classifier: bool | None = None,
    max_history_turns: int | None = None,
    enable_injection_guard: bool = True,
    enable_reviewer: bool = True,
    use_mcp: bool | None = None,
    orders_file: Path = ORDERS_FILE,
    inventory_file: Path = INVENTORY_FILE,
    tickets_file: Path = TICKETS_FILE,
    refunds_file: Path = REFUNDS_FILE,
    checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
    policies_dir: Path = POLICIES_DIR,
    policy_index_file: Path = DEFAULT_POLICY_INDEX_FILE,
    handoffs_file: Path = HANDOFFS_FILE,
    trace_file: Path | None = None,
    tool_executor: ToolExecutor | None = None,
    response_cache: FAQResponseCache | None = None,
) -> AgentRunResult:
    settings = get_settings(load_env_file=False)
    env_fast_model = (os.getenv("LLM_FAST_MODEL") or "").strip()
    if client is None:
        client, resolved_model = get_llm_client()
        model = model or resolved_model
        classifier_model = fast_model or settings.fast_model or model
    else:
        model = model or DEFAULT_MODEL
        classifier_model = fast_model or env_fast_model or model

    effective_token_budget = max_token_budget if max_token_budget is not None else settings.max_token_budget
    effective_timeout = timeout_seconds if timeout_seconds is not None else settings.run_timeout_seconds

    run_id = uuid.uuid4().hex[:12]
    t_start = time.monotonic()
    deadline = t_start + effective_timeout
    audit = AuditLogger(
        run_id=run_id,
        session_id=session_id,
        trace_file=trace_file,
        log_content=settings.trace_log_content,
    )

    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    tool_calls_used = 0
    classification: IntentClassification | None = None
    recalled_memory: list[dict[str, Any]] = []
    mem_sig = last_injected_memory_sig
    resolved_cid = customer_id.strip().upper() if customer_id and customer_id.strip() else None
    retrieved_chunks: list[dict[str, Any]] = []
    rag_used = False
    rag_has_evidence: bool | None = None
    pending_approval: dict[str, Any] | None = None
    citation_check: dict[str, Any] | None = None
    citation_repair_used = False

    has_prior_user_turns = bool(
        conversation_history and any(m.get("role") == "user" for m in conversation_history)
    )
    history_limit = max_history_turns if max_history_turns is not None else settings.max_history_turns
    if conversation_history:
        messages = compact_history(list(conversation_history), max_history_turns=history_limit)
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def finalize(
        answer: str,
        stop_reason: str,
        steps_used: int,
        *,
        handoff_record: dict[str, Any] | None = None,
    ) -> AgentRunResult:
        audit.flush()
        return AgentRunResult(
            run_id=run_id,
            query=user_query,
            classification=classification,
            answer=answer,
            stop_reason=stop_reason,
            steps_used=steps_used,
            tool_calls_used=tool_calls_used,
            customer_id=resolved_cid,
            recalled_memory=recalled_memory,
            memory_signature=mem_sig,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            handoff=handoff_record,
            trace=audit.spans,
            messages=messages,
            pending_approval=pending_approval,
            retrieved_chunks=retrieved_chunks,
            citation_check=citation_check,
        )

    # Bước -1 (#8): Chặn Prompt Injection ngay đầu vào (0 LLM call, ghi audit log)
    if enable_injection_guard:
        inj = check_prompt_injection(user_query)
        if inj.blocked:
            audit.record(
                "prompt_injection_blocked",
                step=0,
                category=inj.category,
                rules=list(inj.matched_rules),
                reason=inj.reason,
            )
            return finalize(BLOCKED_INJECTION_REPLY, "blocked_injection", 0)

    # Bước -0.5 (#10): Khách hàng chủ động yêu cầu gặp nhân viên thật -> tạo phiếu Handoff
    if is_explicit_handoff_request(user_query):
        ho = create_handoff(
            session_id=session_id or f"run-{run_id}",
            customer_id=resolved_cid,
            reason="Khách hàng chủ động yêu cầu kết nối nhân viên hỗ trợ thật",
            user_query=user_query,
            handoffs_file=handoffs_file,
        )
        audit.record("handoff_created", step=0, handoff_id=ho["handoff_id"], reason=ho["reason"])
        return finalize(format_handoff_message(ho), "escalated_handoff", 0, handoff_record=ho)

    if classify_first:
        regex_enabled = (
            use_fast_regex_classifier
            if use_fast_regex_classifier is not None
            else settings.use_fast_regex_classifier
        )
        fast_hit = fast_classify_intent(user_query) if regex_enabled else None
        if fast_hit is not None:
            classification = fast_hit
            audit.record("intent_classified", step=0, model="regex_fast_path", data=classification.model_dump())
        else:
            try:
                classification = classify_intent(
                    user_query, client=client, model=classifier_model, max_retries=2, deadline=deadline
                )
                audit.record("intent_classified", step=0, model=classifier_model, data=classification.model_dump())
            except (TimeoutError, APITimeoutError):
                reason = f"Vượt quá thời gian xử lý tối đa ({effective_timeout}s) ở bước phân loại ý định."
                audit.record("timeout_exceeded", step=0, detail=reason)
                return finalize(f"[HẾT THỜI GIAN] {reason} Chuyển nhân viên hỗ trợ.", "timeout_exceeded", 0)
            except ValidationError as err:
                audit.record("intent_classification_failed", step=0, error=str(err))
                return finalize(
                    "Xin lỗi, hệ thống không thể phân tích yêu cầu đúng định dạng sau 2 lần thử lại. "
                    "Bạn vui lòng diễn đạt lại ngắn gọn (kèm mã đơn DH-YYYY-NNN hoặc SĐT nếu có).",
                    "intent_schema_error",
                    0,
                )

    was_bound = resolved_cid is not None
    resolved_cid = _resolve_customer_id(resolved_cid, classification, orders_file)

    # Selective Memory Recall theo intent + chống chèn lặp memory_block qua nhiều lượt
    memory_block = ""
    if memory_store is not None and resolved_cid:
        rel_keys = relevant_keys_for_intent(classification.intent if classification else None)
        recalled_memory = memory_store.recall(resolved_cid, relevant_keys=rel_keys)
        new_sig = _memory_signature(recalled_memory)
        if recalled_memory and new_sig != last_injected_memory_sig:
            memory_block = memory_store.format_for_context(resolved_cid, relevant_keys=rel_keys)
            mem_sig = new_sig
            audit.record(
                "memory_recalled",
                step=0,
                customer_id=resolved_cid,
                count=len(recalled_memory),
                relevant_keys=rel_keys,
            )

    user_parts = [user_query]
    if memory_block:
        user_parts.append(memory_block)
    if classification is not None:
        user_parts.append(f"[Intent]: {classification.model_dump_json(exclude_none=True)}")
    messages.append({"role": "user", "content": "\n\n".join(user_parts)})

    # Chỉ dùng FAQ/Public Response Cache khi hoàn toàn không có ngữ cảnh cá nhân (tránh rò rỉ Memory giữa phiên)
    can_use_shared_cache = (
        response_cache is not None
        and classification is not None
        and not classification.order_id
        and not classification.phone
        and not memory_block
        and not recalled_memory
        and not has_prior_user_turns
    )
    if can_use_shared_cache and response_cache is not None and classification is not None:
        cached_ans = response_cache.get(classification.intent, user_query)
        if cached_ans is not None:
            messages.append({"role": "assistant", "content": cached_ans})
            audit.record("faq_cache_hit", step=0, intent=classification.intent)
            return finalize(cached_ans, "completed", 0)

    allowed_cid = resolved_cid if (enforce_customer_isolation and (was_bound or resolved_cid)) else None
    effective_use_mcp = use_mcp if use_mcp is not None else settings.use_mcp
    if tool_executor is not None:
        executor: ToolExecutor = tool_executor
    elif effective_use_mcp:
        executor = MCPToolExecutor(
            orders_file=orders_file,
            inventory_file=inventory_file,
            tickets_file=tickets_file,
            refunds_file=refunds_file,
            checkpoint_db=checkpoint_db,
            audit_log_file=trace_file,
            policies_dir=policies_dir,
            policy_index_file=policy_index_file,
            memory_store=memory_store,
            customer_id=resolved_cid,
            allowed_customer_id=allowed_cid,
            session_id=session_id or f"run-{run_id}",
        )
    else:
        executor = LocalToolExecutor(
            orders_file=orders_file,
            inventory_file=inventory_file,
            tickets_file=tickets_file,
            refunds_file=refunds_file,
            checkpoint_db=checkpoint_db,
            audit_log_file=trace_file,
            policies_dir=policies_dir,
            policy_index_file=policy_index_file,
            memory_store=memory_store,
            customer_id=resolved_cid,
            allowed_customer_id=allowed_cid,
            session_id=session_id or f"run-{run_id}",
        )

    detector = LoopDetector(
        max_same_action=max_same_action,
        max_same_observation=max_same_observation,
    )
    reviewer_retries = 0

    for step in range(1, max_steps + 1):
        if time.monotonic() > deadline:
            reason = f"Vượt quá thời gian xử lý tối đa ({effective_timeout}s)."
            audit.record("timeout_exceeded", step=step, detail=reason)
            return finalize(f"[HẾT THỜI GIAN] {reason} Chuyển nhân viên hỗ trợ.", "timeout_exceeded", step - 1)

        try:
            resp = _chat_completion_with_retry(
                client,
                model=model,
                messages=messages,
                tools=TOOLS_SPEC,
                temperature=0,
                deadline=deadline,
            )
        except (TimeoutError, APITimeoutError):
            reason = f"Vượt quá thời gian xử lý tối đa ({effective_timeout}s)."
            audit.record("timeout_exceeded", step=step, detail=reason)
            return finalize(f"[HẾT THỜI GIAN] {reason} Chuyển nhân viên hỗ trợ.", "timeout_exceeded", step - 1)

        choice = resp.choices[0]
        msg = choice.message
        usage = getattr(resp, "usage", None)
        if usage is not None:
            prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            cached_tokens += extract_cached_tokens(usage)
            completion_tokens += getattr(usage, "completion_tokens", 0) or 0

        messages.append(_assistant_to_dict(msg))

        if (prompt_tokens + completion_tokens) > effective_token_budget:
            reason = f"Vượt ngân sách token ({prompt_tokens + completion_tokens}/{effective_token_budget})."
            audit.record("token_budget_exceeded", step=step, detail=reason)
            return finalize(f"[HẾT NGÂN SÁCH TOKEN] {reason} Chuyển nhân viên hỗ trợ.", "token_budget_exceeded", step)

        if not msg.tool_calls:
            stop_reason = "truncated_max_tokens" if choice.finish_reason == "length" else "completed"
            final_text = (msg.content or "").strip()
            if rag_used:
                citation_check = verify_citations(
                    final_text,
                    retrieved_chunks,
                    has_relevant_evidence=rag_has_evidence,
                )
                audit.record(
                    "citation_verified",
                    step=step,
                    passed=citation_check["passed"],
                    cited_ids=citation_check["cited_ids"],
                    invalid_ids=citation_check["invalid_ids"],
                    abstained=citation_check["abstained"],
                    reasons=citation_check["reasons"],
                )
                if not citation_check["passed"] and stop_reason == "completed":
                    if not rag_has_evidence:
                        # Out-of-scope: cưỡng chế Escape Hatch xác định, tuyệt đối không bịa chính sách/citation
                        final_text = (
                            "Xin lỗi bạn, hiện không có thông tin về nội dung này trong tài liệu chính sách của SiroTech. "
                            "Bạn vui lòng liên hệ hotline **1900-0000** hoặc email `support@sirotech.example` "
                            "để nhân viên hỗ trợ trực tiếp."
                        )
                        messages[-1]["content"] = final_text
                        citation_check = verify_citations(
                            final_text,
                            retrieved_chunks,
                            has_relevant_evidence=False,
                        )
                        audit.record("citation_repaired", step=step, mode="escape_hatch_enforced", passed=citation_check["passed"])
                    elif not citation_repair_used and step < max_steps:
                        # Cho phép tối đa 1 lượt tự sửa trích dẫn bằng phản hồi cụ thể từ Citation Verifier
                        citation_repair_used = True
                        valid_tags = ", ".join(f"[{c['id']}]" for c in retrieved_chunks if c.get("id"))
                        repair_msg = (
                            "Kiểm chứng trích dẫn thất bại: "
                            + "; ".join(citation_check["reasons"])
                            + f" Chỉ được dùng đúng các mã có trong dữ liệu đã tra cứu: {valid_tags}. "
                            "Hãy viết lại câu trả lời ngắn gọn, chính xác và gắn đúng mã [doc_id#n]."
                        )
                        messages.append({"role": "user", "content": repair_msg})
                        audit.record("citation_repair_requested", step=step, valid_tags=valid_tags)
                        continue
                    else:
                        # Fallback xác định: gỡ mọi mã bịa và gắn nguồn hợp lệ từ chunks đã truy xuất
                        valid_ids_pool = {c["id"] for c in retrieved_chunks if c.get("id")}
                        cleaned = CITATION_RE.sub(
                            lambda m: m.group(0) if m.group(1) in valid_ids_pool else "",
                            final_text,
                        ).strip()
                        recheck = verify_citations(cleaned, retrieved_chunks, has_relevant_evidence=True)
                        if not recheck["valid_ids"] and retrieved_chunks:
                            top_tags = " ".join(f"[{c['id']}]" for c in retrieved_chunks[:2] if c.get("id"))
                            cleaned = f"{cleaned}\n\nNguồn tham khảo: {top_tags}"
                        final_text = cleaned
                        messages[-1]["content"] = final_text
                        citation_check = verify_citations(
                            final_text,
                            retrieved_chunks,
                            has_relevant_evidence=True,
                        )
                        audit.record("citation_repaired", step=step, mode="deterministic_sanitize", passed=citation_check["passed"])

            # Bước Reviewer/Verifier (#10): chặn câu trả lời sai chính sách trước khi gửi khách
            if stop_reason == "completed" and enable_reviewer:
                tool_spans = [s for s in audit.spans if s.get("event") == "tool_call"]
                rev = review_answer(final_text, tool_spans=tool_spans, user_query=user_query)
                if not rev.approved:
                    audit.record(
                        "reviewer_blocked",
                        step=step,
                        violations=list(rev.violations),
                        feedback=rev.feedback,
                    )
                    if reviewer_retries < 1 and step < max_steps:
                        reviewer_retries += 1
                        messages.append({"role": "user", "content": f"[Reviewer]: {rev.feedback}"})
                        continue
                    ho = create_handoff(
                        session_id=session_id or f"run-{run_id}",
                        customer_id=resolved_cid,
                        reason=f"Reviewer chặn câu trả lời vi phạm chính sách ({', '.join(rev.violations)})",
                        user_query=user_query,
                        context_summary=final_text[:300],
                        violations=list(rev.violations),
                        handoffs_file=handoffs_file,
                    )
                    audit.record("handoff_created", step=step, handoff_id=ho["handoff_id"], reason=ho["reason"])
                    return finalize(format_handoff_message(ho), "escalated_handoff", step, handoff_record=ho)
            if (
                stop_reason == "completed"
                and can_use_shared_cache
                and response_cache is not None
                and classification is not None
                and (citation_check is None or citation_check.get("passed") is True)
            ):
                response_cache.set(classification.intent, user_query, final_text)
            audit.record(
                "final_answer",
                step=step,
                finish_reason=choice.finish_reason,
                tool_calls_requested=[],
            )
            return finalize(final_text, stop_reason, step)

        for call_idx, call in enumerate(msg.tool_calls):
            if time.monotonic() > deadline:
                reason = f"Vượt quá thời gian xử lý tối đa ({effective_timeout}s) trước khi gọi tool."
                audit.record("timeout_exceeded", step=step, detail=reason)
                return finalize(f"[HẾT THỜI GIAN] {reason} Chuyển nhân viên hỗ trợ.", "timeout_exceeded", step)

            tool_calls_used += 1
            if tool_calls_used > max_tool_calls:
                tool_calls_used -= 1
                reason = f"Hết ngân sách gọi tool ({max_tool_calls} lượt)."
                audit.record("tool_budget_exceeded", step=step, detail=reason)
                return finalize(f"[DỪNG] {reason} Chuyển nhân viên hỗ trợ.", "tool_budget_exceeded", step)

            fn_name = call.function.name
            raw_args = call.function.arguments or "{}"

            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed_args, dict):
                    raise ValueError("arguments phải là JSON object")
            except Exception as err:
                obs_dict: dict[str, Any] = {
                    "ok": False,
                    "error": "invalid_json_arguments",
                    "hint": f"JSON tham số bị lỗi ({err}). Hãy gửi lại JSON object hợp lệ.",
                }
                is_error = True
                parsed_args = {"_raw": raw_args}
                elapsed_ms = 0
            else:
                loop_reason = detector.check_action(fn_name, parsed_args)
                if loop_reason:
                    audit.record("loop_detected", step=step, tool=fn_name, args=parsed_args, detail=loop_reason)
                    return finalize(
                        f"[DỪNG DO LẶP] {loop_reason} Chuyển nhân viên hỗ trợ.",
                        "loop_detected",
                        step,
                    )

                t0 = time.monotonic()
                obs_dict = executor.execute(fn_name, parsed_args)
                elapsed_ms = round((time.monotonic() - t0) * 1000)
                is_error = obs_dict.get("ok") is False

            obs_json = json.dumps(obs_dict, ensure_ascii=False)
            audit.record(
                "tool_call",
                step=step,
                tool=fn_name,
                args=parsed_args,
                observation=obs_dict,
                is_error=is_error,
                duration_ms=elapsed_ms,
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": obs_json})

            if fn_name == "siro_search_policy" and obs_dict.get("ok") is True:
                rag_used = True
                if obs_dict.get("chunks"):
                    seen_ids = {c.get("id") for c in retrieved_chunks}
                    for ch in obs_dict["chunks"]:
                        if ch.get("id") not in seen_ids:
                            retrieved_chunks.append(ch)
                            seen_ids.add(ch.get("id"))
                ev = obs_dict.get("has_relevant_evidence")
                rag_has_evidence = bool(ev) if rag_has_evidence is None else (rag_has_evidence or bool(ev))

            if fn_name == "siro_refund_order" and obs_dict.get("status") == "awaiting_approval":
                # Đảm bảo mọi tool_call anh em trong cùng batch đều có role='tool' khớp tool_call_id (tránh HTTP 400 ở lượt sau)
                for deferred_call in msg.tool_calls[call_idx + 1 :]:
                    deferred_payload = {
                        "ok": False,
                        "error": "deferred_awaiting_approval",
                        "hint": "Phiên đang tạm dừng tại cổng phê duyệt quản lý (interrupt) cho yêu cầu hoàn tiền.",
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": deferred_call.id,
                            "content": json.dumps(deferred_payload, ensure_ascii=False),
                        }
                    )
                pending_approval = obs_dict
                wait_msg = str(
                    obs_dict.get("message")
                    or "Yêu cầu hoàn tiền đang tạm dừng (interrupt) chờ quản lý phê duyệt."
                )
                messages.append({"role": "assistant", "content": wait_msg})
                audit.record(
                    "awaiting_approval",
                    step=step,
                    tool=fn_name,
                    thread_id=obs_dict.get("thread_id"),
                    approval_request=obs_dict.get("approval_request"),
                )
                return finalize(wait_msg, "awaiting_approval", step)

            post_loop = detector.check_observation(fn_name, obs_json, is_error=is_error)
            if post_loop:
                audit.record("loop_detected", step=step, tool=fn_name, args=parsed_args, detail=post_loop)
                return finalize(
                    f"[DỪNG DO LẶP] {post_loop} Chuyển nhân viên hỗ trợ.",
                    "loop_detected",
                    step,
                )

    budget_msg = f"Đã chạy đủ {max_steps} bước nhưng chưa hoàn thành."
    audit.record("step_budget_exceeded", step=max_steps, detail=budget_msg)
    return finalize(f"[HẾT NGÂN SÁCH] {budget_msg} Chuyển nhân viên hỗ trợ.", "step_budget_exceeded", max_steps)


class HelpdeskSession:
    """Quản lý hội thoại nhiều lượt + Persistent Memory xuyên phiên + Cô lập khách hàng."""

    def __init__(
        self,
        *,
        session_id: str,
        customer_id: str | None = None,
        memory_store: CustomerMemoryStore | None = None,
        client: OpenAI | None = None,
        model: str | None = None,
        fast_model: str | None = None,
        orders_file: Path = ORDERS_FILE,
        inventory_file: Path = INVENTORY_FILE,
        tickets_file: Path = TICKETS_FILE,
        refunds_file: Path = REFUNDS_FILE,
        checkpoint_db: Path = DEFAULT_REFUND_CHECKPOINT_DB,
        policies_dir: Path = POLICIES_DIR,
        policy_index_file: Path = DEFAULT_POLICY_INDEX_FILE,
        handoffs_file: Path = HANDOFFS_FILE,
        trace_file: Path | None = None,
        auto_audit_log: bool = False,
        enforce_customer_isolation: bool = True,
        use_mcp: bool | None = None,
        tool_executor: ToolExecutor | None = None,
        response_cache: FAQResponseCache | None = None,
    ) -> None:
        self.session_id = session_id
        self.customer_id = customer_id.strip().upper() if customer_id else None
        self.memory_store = memory_store or CustomerMemoryStore()
        self.client = client
        self.model = model
        self.fast_model = fast_model
        self.orders_file = orders_file
        self.inventory_file = inventory_file
        self.tickets_file = tickets_file
        self.refunds_file = refunds_file
        self.checkpoint_db = checkpoint_db
        self.policies_dir = policies_dir
        self.policy_index_file = policy_index_file
        self.handoffs_file = handoffs_file
        self.trace_file = trace_file or (DEFAULT_AUDIT_LOG_FILE if auto_audit_log else None)
        self.enforce_customer_isolation = enforce_customer_isolation
        self.use_mcp = use_mcp
        self.tool_executor = tool_executor
        self.response_cache = response_cache
        self.history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._last_injected_memory_sig: str = ""
        self.pending_approval: dict[str, Any] | None = None
        self.cache_telemetry = CacheTelemetry(prefix_hash=compute_prefix_hash(SYSTEM_PROMPT, TOOLS_SPEC))
        self.keep_warm = KeepWarmManager()

    def check_or_send_keep_warm(
        self,
        *,
        prefix_tokens: int,
        tab_alive: bool,
        p_return: float | None = None,
        idle_seconds: float | None = None,
        dry_run: bool = False,
    ) -> KeepWarmDecision:
        """Đánh giá 4 cổng và gửi Keep-Warm Ping (tối đa 3 lần) khi user treo máy nhưng chưa thoát app."""
        decision = self.keep_warm.send_ping_if_worth(
            client=self.client,
            model=self.model or DEFAULT_MODEL,
            prefix_messages=self.history,
            tools_spec=TOOLS_SPEC,
            prefix_tokens=prefix_tokens,
            tab_alive=tab_alive,
            p_return=p_return,
            idle_seconds=idle_seconds,
            dry_run=dry_run,
        )
        if decision.should_ping:
            self.cache_telemetry.keep_warm_pings_sent += 1
        return decision

    def remember(
        self,
        key: str,
        value: str,
        *,
        record_date: str | None = None,
        durable: bool = True,
    ) -> dict[str, Any] | None:
        """Lưu fact bền vững gắn với source=session_id và date."""
        if not self.customer_id:
            raise ValueError("Chưa xác định customer_id để lưu Memory.")
        return self.memory_store.upsert_fact(
            self.customer_id,
            key,
            value,
            source=self.session_id,
            record_date=record_date,
            durable=durable,
        )

    def send(
        self,
        user_query: str,
        *,
        max_steps: int = 6,
        max_tool_calls: int = 10,
        max_token_budget: int | None = None,
        timeout_seconds: float | None = None,
        classify_first: bool = True,
    ) -> AgentRunResult:
        # Người dùng hoạt động lại -> reset bộ đếm Keep-Warm ping và kiểm tra ổn định Prefix Cache
        self.keep_warm.reset_on_user_activity()
        self.cache_telemetry.check_prefix(self.history[0]["content"], TOOLS_SPEC)
        res = run_helpdesk_agent(
            user_query,
            client=self.client,
            model=self.model,
            fast_model=self.fast_model,
            session_id=self.session_id,
            customer_id=self.customer_id,
            enforce_customer_isolation=self.enforce_customer_isolation,
            memory_store=self.memory_store,
            last_injected_memory_sig=self._last_injected_memory_sig,
            conversation_history=self.history,
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
            max_token_budget=max_token_budget,
            timeout_seconds=timeout_seconds,
            classify_first=classify_first,
            orders_file=self.orders_file,
            inventory_file=self.inventory_file,
            tickets_file=self.tickets_file,
            refunds_file=self.refunds_file,
            checkpoint_db=self.checkpoint_db,
            policies_dir=self.policies_dir,
            policy_index_file=self.policy_index_file,
            handoffs_file=self.handoffs_file,
            trace_file=self.trace_file,
            use_mcp=self.use_mcp,
            tool_executor=self.tool_executor,
            response_cache=self.response_cache,
        )
        self.cache_telemetry.record_usage(res.prompt_tokens, res.cached_tokens)
        if res.customer_id and not self.customer_id:
            self.customer_id = res.customer_id
        # Cập nhật history & memory signature cho các trạng thái hợp lệ (completed hoặc awaiting_approval)
        if res.stop_reason in {"completed", "awaiting_approval"}:
            self.history = res.messages
            self._last_injected_memory_sig = res.memory_signature
        if res.stop_reason == "awaiting_approval" and res.pending_approval:
            self.pending_approval = res.pending_approval
        return res

    def resolve_refund_approval(
        self,
        *,
        approved: bool,
        approver: str = "manager",
        note: str = "",
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Tiếp tục yêu cầu hoàn tiền đang tạm dừng ở LangGraph interrupt()."""
        target_thread = thread_id or (self.pending_approval or {}).get("thread_id")
        if not target_thread:
            return {
                "ok": False,
                "error": "no_pending_approval",
                "hint": "Phiên hiện tại không có yêu cầu hoàn tiền nào đang chờ phê duyệt.",
            }
        db_path = Path((self.pending_approval or {}).get("checkpoint_db") or self.checkpoint_db)
        outcome = resume_refund_workflow(
            target_thread,
            approved=approved,
            approver=approver,
            note=note,
            checkpoint_db=db_path,
        )
        if outcome.get("ok"):
            self.pending_approval = None
            if outcome.get("message"):
                self.history.append({"role": "assistant", "content": outcome["message"]})
        return outcome


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "STOP_REASONS",
    "SYSTEM_PROMPT",
    "AgentRunResult",
    "HelpdeskSession",
    "LoopDetector",
    "build_system_prompt",
    "classify_intent",
    "compact_history",
    "get_llm_client",
    "run_helpdesk_agent",
    "write_trace_jsonl",
]
