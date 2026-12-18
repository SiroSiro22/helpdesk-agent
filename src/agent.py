"""Core Helpdesk Agent (Chặng 1: Tính năng #1, #2, #3, #4)."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from src.cache_manager import (
    CacheTelemetry,
    KeepWarmDecision,
    KeepWarmManager,
    compute_prefix_hash,
    extract_cached_tokens,
)
from src.memory import CustomerMemoryStore
from src.schemas import IntentClassification
from src.skills import DEFAULT_SKILLS_DIR, discover_skills, render_skill_catalog
from src.tools import (
    INVENTORY_FILE,
    ORDERS_FILE,
    TICKETS_FILE,
    TOOL_HANDLERS,
    TOOLS_SPEC,
    execute_tool,
)

DEFAULT_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"
DEFAULT_MODEL = "Qwen-27B"


def build_system_prompt(skills_dir: Path = DEFAULT_SKILLS_DIR) -> str:
    """Dựng SYSTEM_PROMPT tĩnh kèm <available_skills> (Mức 1 Discovery) — bất biến để giữ Prefix Cache."""
    catalog = render_skill_catalog(discover_skills(skills_dir))
    return (
        "Bạn là trợ lý CSKH của cửa hàng thiết bị công nghệ hư cấu SiroTech. "
        "Nguyên tắc bắt buộc:\n"
        "1. Luôn dùng siro_lookup_order khi tra đơn hàng và siro_lookup_inventory khi tra tồn kho/giá.\n"
        "2. Nếu yêu cầu của khách khớp một Skill trong <available_skills>, hãy gọi siro_load_skill(skill_name) "
        "để đọc quy trình trước khi hành động và tuân thủ bước Verification bằng script xác định.\n"
        "3. Chỉ gọi siro_create_ticket SAU KHI đã kiểm tra đơn tồn tại và có đủ lý do rõ ràng từ khách; "
        "luôn truyền idempotency_key ổn định để chống tạo trùng.\n"
        "4. TUYỆT ĐỐI không tự ý hoàn tiền (hoàn tiền là thao tác mức 3 cần quản lý phê duyệt).\n"
        "5. Chỉ trả lời dựa trên dữ liệu Tool và Customer Memory cung cấp, không tự bịa số liệu.\n"
        "6. Nếu gặp lỗi từ Tool, hãy đọc trường 'hint' để tự sửa tham số; nếu không thể xử lý, báo rõ cho khách.\n"
        "7. Trả lời ngắn gọn, lịch sự, rõ ràng bằng tiếng Việt.\n\n"
        f"{catalog}"
    )


# Giữ SYSTEM_PROMPT hoàn toàn bất biến trong suốt phiên để tối ưu Prompt Caching (KV Cache Hit)
SYSTEM_PROMPT = build_system_prompt()


def get_llm_client() -> tuple[OpenAI, str]:
    load_dotenv()
    api_key = os.getenv("FITAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Chưa cấu hình FITAI_API_KEY (hoặc OPENAI_API_KEY) trong file .env")
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    model = os.getenv("LLM_MODEL") or os.getenv("MODEL_NAME") or DEFAULT_MODEL
    return OpenAI(base_url=base_url, api_key=api_key), model


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def classify_intent(
    user_text: str,
    client: OpenAI,
    model: str = DEFAULT_MODEL,
    max_retries: int = 2,
) -> IntentClassification:
    """Tính năng #1: Phân loại ý định & trích xuất order_id/phone qua Pydantic, retry tối đa 2 lần."""
    schema_json = json.dumps(IntentClassification.model_json_schema(), ensure_ascii=False)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "Phân loại yêu cầu khách hàng của SiroTech và trích xuất order_id, phone, product_query nếu có. "
                f"Chỉ trả về JSON thuần hợp lệ đúng schema sau:\n{schema_json}"
            ),
        },
        {"role": "user", "content": user_text},
    ]

    for attempt in range(max_retries + 1):
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0)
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
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)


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
    """Suy ra customer_id từ tham số trực tiếp hoặc từ order_id / phone trong orders.json."""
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


def write_trace_jsonl(trace_path: Path, spans: list[dict[str, Any]]) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as fh:
        for span in spans:
            fh.write(json.dumps(span, ensure_ascii=False) + "\n")


def run_helpdesk_agent(
    user_query: str,
    client: OpenAI | None = None,
    model: str | None = None,
    *,
    customer_id: str | None = None,
    memory_store: CustomerMemoryStore | None = None,
    conversation_history: list[dict[str, Any]] | None = None,
    max_steps: int = 6,
    max_tool_calls: int = 10,
    max_same_action: int = 2,
    max_same_observation: int = 2,
    classify_first: bool = True,
    orders_file: Path = ORDERS_FILE,
    inventory_file: Path = INVENTORY_FILE,
    tickets_file: Path = TICKETS_FILE,
    trace_file: Path | None = None,
) -> AgentRunResult:
    if client is None:
        client, resolved_model = get_llm_client()
        model = model or resolved_model
    else:
        model = model or DEFAULT_MODEL

    run_id = uuid.uuid4().hex[:12]
    seq = 0
    trace: list[dict[str, Any]] = []

    def record_span(event: str, **payload: Any) -> None:
        nonlocal seq
        seq += 1
        trace.append(
            {
                "run_id": run_id,
                "seq": seq,
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "event": event,
                **payload,
            }
        )

    classification: IntentClassification | None = None
    if classify_first:
        classification = classify_intent(user_query, client=client, model=model, max_retries=2)
        record_span("intent_classified", step=0, data=classification.model_dump())

    resolved_cid = _resolve_customer_id(customer_id, classification, orders_file)
    recalled_memory: list[dict[str, Any]] = []
    memory_block = ""
    if memory_store is not None and resolved_cid:
        recalled_memory = memory_store.recall(resolved_cid)
        memory_block = memory_store.format_for_context(resolved_cid)
        if recalled_memory:
            record_span("memory_recalled", step=0, customer_id=resolved_cid, count=len(recalled_memory))

    # Dựng mảng messages giữ prefix tĩnh (SYSTEM_PROMPT -> Append-only History -> Dynamic User Turn)
    if conversation_history:
        messages = list(conversation_history)
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    user_parts = [user_query]
    if memory_block:
        user_parts.append(memory_block)
    if classification is not None:
        user_parts.append(f"[Intent]: {classification.model_dump_json()}")
    messages.append({"role": "user", "content": "\n\n".join(user_parts)})

    detector = LoopDetector(
        max_same_action=max_same_action,
        max_same_observation=max_same_observation,
    )
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    tool_calls_used = 0

    def finalize(answer: str, stop_reason: str, steps_used: int) -> AgentRunResult:
        if trace_file is not None:
            write_trace_jsonl(trace_file, trace)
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
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            trace=trace,
            messages=messages,
        )

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SPEC,
            temperature=0,
        )
        choice = resp.choices[0]
        msg = choice.message
        usage = getattr(resp, "usage", None)
        if usage is not None:
            prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            cached_tokens += extract_cached_tokens(usage)
            completion_tokens += getattr(usage, "completion_tokens", 0) or 0

        messages.append(_assistant_to_dict(msg))

        if not msg.tool_calls:
            stop_reason = "truncated_max_tokens" if choice.finish_reason == "length" else "completed"
            record_span(
                "final_answer",
                step=step,
                finish_reason=choice.finish_reason,
                tool_calls_requested=[],
            )
            return finalize((msg.content or "").strip(), stop_reason, step)

        for call in msg.tool_calls:
            tool_calls_used += 1
            if tool_calls_used > max_tool_calls:
                tool_calls_used -= 1
                reason = f"Hết ngân sách gọi tool ({max_tool_calls} lượt)."
                record_span("tool_budget_exceeded", step=step, detail=reason)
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
                    record_span("loop_detected", step=step, tool=fn_name, args=parsed_args, detail=loop_reason)
                    return finalize(
                        f"[DỪNG DO LẶP] {loop_reason} Chuyển nhân viên hỗ trợ.",
                        "loop_detected",
                        step,
                    )

                t0 = time.monotonic()
                obs_dict = execute_tool(
                    fn_name,
                    parsed_args,
                    orders_file=orders_file,
                    inventory_file=inventory_file,
                    tickets_file=tickets_file,
                )
                elapsed_ms = round((time.monotonic() - t0) * 1000)
                is_error = obs_dict.get("ok") is False

            obs_json = json.dumps(obs_dict, ensure_ascii=False)
            record_span(
                "tool_call",
                step=step,
                tool=fn_name,
                args=parsed_args,
                observation=obs_dict,
                is_error=is_error,
                duration_ms=elapsed_ms,
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": obs_json})

            post_loop = detector.check_observation(fn_name, obs_json, is_error=is_error)
            if post_loop:
                record_span("loop_detected", step=step, tool=fn_name, args=parsed_args, detail=post_loop)
                return finalize(
                    f"[DỪNG DO LẶP] {post_loop} Chuyển nhân viên hỗ trợ.",
                    "loop_detected",
                    step,
                )

    budget_msg = f"Đã chạy đủ {max_steps} bước nhưng chưa hoàn thành."
    record_span("step_budget_exceeded", step=max_steps, detail=budget_msg)
    return finalize(f"[HẾT NGÂN SÁCH] {budget_msg} Chuyển nhân viên hỗ trợ.", "step_budget_exceeded", max_steps)


class HelpdeskSession:
    """Quản lý hội thoại nhiều lượt + Persistent Memory xuyên phiên (Tính năng #3)."""

    def __init__(
        self,
        *,
        session_id: str,
        customer_id: str | None = None,
        memory_store: CustomerMemoryStore | None = None,
        client: OpenAI | None = None,
        model: str | None = None,
        orders_file: Path = ORDERS_FILE,
        inventory_file: Path = INVENTORY_FILE,
        tickets_file: Path = TICKETS_FILE,
        trace_file: Path | None = None,
    ) -> None:
        self.session_id = session_id
        self.customer_id = customer_id.strip().upper() if customer_id else None
        self.memory_store = memory_store or CustomerMemoryStore()
        self.client = client
        self.model = model
        self.orders_file = orders_file
        self.inventory_file = inventory_file
        self.tickets_file = tickets_file
        self.trace_file = trace_file
        self.history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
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
        classify_first: bool = True,
    ) -> AgentRunResult:
        # Người dùng hoạt động lại -> reset bộ đếm Keep-Warm ping và kiểm tra ổn định Prefix Cache
        self.keep_warm.reset_on_user_activity()
        self.cache_telemetry.check_prefix(self.history[0]["content"], TOOLS_SPEC)
        res = run_helpdesk_agent(
            user_query,
            client=self.client,
            model=self.model,
            customer_id=self.customer_id,
            memory_store=self.memory_store,
            conversation_history=self.history,
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
            classify_first=classify_first,
            orders_file=self.orders_file,
            inventory_file=self.inventory_file,
            tickets_file=self.tickets_file,
            trace_file=self.trace_file,
        )
        self.cache_telemetry.record_usage(res.prompt_tokens, res.cached_tokens)
        if res.customer_id and not self.customer_id:
            self.customer_id = res.customer_id
        # Chỉ cập nhật history nếu kết thúc bình thường; lỗi/dừng cưỡng bức giữ sạch lượt trước
        if res.stop_reason == "completed":
            self.history = res.messages
        return res
