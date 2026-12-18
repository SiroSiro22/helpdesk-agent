"""Prompt Caching Guard, Cache Telemetry & Keep-Warm Ping Manager (Buổi 2).

Bao gồm:
1. PrefixStabilityGuard: phát hiện sớm lỗi Prefix Cache Invalidation (đổi system prompt / thứ tự tools).
2. KeepWarmManager: quyết định gửi keep-alive ping tối đa 3 lần theo công thức kỳ vọng:
      P_k * (C_cold - C_warm) > C_ping
   kèm 4 điều kiện cổng (prefix đủ dài, tab còn mở, ping_count < max_pings, kỳ vọng có lời).
3. compare_warm_vs_switch_model: tính tay bài toán Warm-cache Affinity vs Model Flexibility (Slide 52-53).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

# Xác suất quay lại giảm dần theo các mốc TTL (4.5p, 9p, 13.5p, 18p+) khi tab vẫn đang mở
DEFAULT_RETURN_PROBS: tuple[float, ...] = (0.60, 0.30, 0.14, 0.06)


def compute_prefix_hash(system_prompt: str, tools_spec: list[dict[str, Any]]) -> str:
    """Tính SHA-256 của phần prefix tĩnh (System Prompt + Tool Schemas theo đúng thứ tự)."""
    payload = json.dumps(
        {"system_prompt": system_prompt, "tools_spec": tools_spec},
        ensure_ascii=False,
        sort_keys=False,  # Giữ nguyên thứ tự tools vì đổi thứ tự cũng gây Prefix Cache Invalidation!
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class CacheTelemetry:
    """Theo dõi mức độ trúng cache & phát hiện Prefix Cache Invalidation qua các lượt."""

    prefix_hash: str
    turns: int = 0
    prefix_invalidations: int = 0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    keep_warm_pings_sent: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def check_prefix(self, system_prompt: str, tools_spec: list[dict[str, Any]]) -> bool:
        """Trả True nếu prefix vẫn bất biến; False nếu bị Prefix Cache Invalidation."""
        current = compute_prefix_hash(system_prompt, tools_spec)
        if current != self.prefix_hash:
            self.prefix_invalidations += 1
            self.events.append(
                {
                    "event": "prefix_cache_invalidation",
                    "old_hash": self.prefix_hash,
                    "new_hash": current,
                }
            )
            self.prefix_hash = current
            return False
        return True

    def record_usage(self, prompt_tokens: int, cached_tokens: int = 0) -> None:
        self.turns += 1
        self.total_prompt_tokens += max(0, prompt_tokens)
        self.total_cached_tokens += max(0, cached_tokens)

    @property
    def cache_hit_rate(self) -> float:
        if self.total_prompt_tokens == 0:
            return 0.0
        return round(self.total_cached_tokens / self.total_prompt_tokens, 4)


def extract_cached_tokens(usage: Any) -> int:
    """Đọc cached_tokens từ chuẩn OpenAI / vLLM usage.prompt_tokens_details."""
    if usage is None:
        return 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
    if details is None:
        return 0
    if isinstance(details, dict):
        return int(details.get("cached_tokens", 0) or 0)
    return int(getattr(details, "cached_tokens", 0) or 0)


def estimate_return_probability(
    idle_seconds: float,
    ttl_seconds: float = 300.0,
    historical_gaps_sec: list[float] | None = None,
) -> float:
    """Ước lượng P_k = P(user nhắn tiếp trong (t, t+TTL] | đã im lặng tới t).

    - Nếu có dữ liệu log thực tế `historical_gaps_sec`: tính thống kê thực nghiệm.
    - Nếu chưa có log: dùng đường cong suy giảm chuẩn theo số chu kỳ TTL.
    """
    if historical_gaps_sec:
        alive_at_t = [g for g in historical_gaps_sec if g >= idle_seconds]
        if not alive_at_t:
            return 0.0
        returned_next_window = [g for g in alive_at_t if g <= idle_seconds + ttl_seconds]
        return round(len(returned_next_window) / len(alive_at_t), 4)

    cycle_idx = max(0, int(idle_seconds // max(1.0, ttl_seconds * 0.9)))
    if cycle_idx < len(DEFAULT_RETURN_PROBS):
        return DEFAULT_RETURN_PROBS[cycle_idx]
    # Suy giảm tiếp nếu vượt quá bảng mặc định
    return round(DEFAULT_RETURN_PROBS[-1] * (0.5 ** (cycle_idx - len(DEFAULT_RETURN_PROBS) + 1)), 4)


@dataclass
class KeepWarmDecision:
    should_ping: bool
    reason: str
    ping_index: int
    p_return: float
    break_even_prob: float
    c_cold_usd: float
    c_ping_usd: float
    expected_saving_usd: float


class KeepWarmManager:
    """Bộ quản lý gửi Keep-Warm Ping giữ ấm KV Cache khi người dùng tạm treo máy (chưa thoát app)."""

    def __init__(
        self,
        *,
        price_input_per_1m: float = 5.0,
        price_cached_per_1m: float = 0.5,
        ttl_seconds: float = 300.0,
        min_prefix_tokens: int = 10_000,
        max_pings: int = 3,
    ) -> None:
        self.price_input_per_1m = price_input_per_1m
        self.price_cached_per_1m = price_cached_per_1m
        self.ttl_seconds = ttl_seconds
        self.min_prefix_tokens = min_prefix_tokens
        self.max_pings = max_pings
        self.ping_count = 0
        self.total_ping_cost_usd = 0.0

    @property
    def break_even_probability(self) -> float:
        """Ngưỡng xác suất hòa vốn: C_ping / (C_cold - C_warm)."""
        diff = self.price_input_per_1m - self.price_cached_per_1m
        if diff <= 0:
            return 1.0
        return round(self.price_cached_per_1m / diff, 4)

    def reset_on_user_activity(self) -> None:
        """Reset bộ đếm ping khi người dùng quay lại gửi tin nhắn thật."""
        self.ping_count = 0

    def evaluate(
        self,
        *,
        prefix_tokens: int,
        tab_alive: bool,
        p_return: float | None = None,
        idle_seconds: float | None = None,
        historical_gaps_sec: list[float] | None = None,
    ) -> KeepWarmDecision:
        """Kiểm tra đủ 4 cổng quyết định trước khi gửi ping thứ k."""
        c_cold = (prefix_tokens / 1_000_000) * self.price_input_per_1m
        c_warm = (prefix_tokens / 1_000_000) * self.price_cached_per_1m
        c_ping = c_warm
        prob = (
            p_return
            if p_return is not None
            else estimate_return_probability(
                idle_seconds if idle_seconds is not None else self.ping_count * self.ttl_seconds * 0.9,
                ttl_seconds=self.ttl_seconds,
                historical_gaps_sec=historical_gaps_sec,
            )
        )
        expected_saving = prob * (c_cold - c_warm)
        bep = self.break_even_probability
        next_idx = self.ping_count + 1

        if not tab_alive:
            return KeepWarmDecision(False, "tab_closed", next_idx, 0.0, bep, round(c_cold, 6), round(c_ping, 6), 0.0)
        if prefix_tokens < self.min_prefix_tokens:
            return KeepWarmDecision(
                False, "prefix_too_short", next_idx, prob, bep, round(c_cold, 6), round(c_ping, 6), round(expected_saving, 6)
            )
        if self.ping_count >= self.max_pings:
            return KeepWarmDecision(
                False, "max_pings_reached", next_idx, prob, bep, round(c_cold, 6), round(c_ping, 6), round(expected_saving, 6)
            )
        if expected_saving <= c_ping:
            return KeepWarmDecision(
                False,
                "negative_expected_value",
                next_idx,
                prob,
                bep,
                round(c_cold, 6),
                round(c_ping, 6),
                round(expected_saving, 6),
            )

        return KeepWarmDecision(
            True,
            "approved_keep_warm",
            next_idx,
            prob,
            bep,
            round(c_cold, 6),
            round(c_ping, 6),
            round(expected_saving, 6),
        )

    def send_ping_if_worth(
        self,
        *,
        client: OpenAI | None,
        model: str,
        prefix_messages: list[dict[str, Any]],
        tools_spec: list[dict[str, Any]],
        prefix_tokens: int,
        tab_alive: bool,
        p_return: float | None = None,
        idle_seconds: float | None = None,
        dry_run: bool = False,
    ) -> KeepWarmDecision:
        """Gửi request giữ ấm siêu nhẹ (max_tokens=1) nếu vượt qua cả 4 cổng."""
        decision = self.evaluate(
            prefix_tokens=prefix_tokens,
            tab_alive=tab_alive,
            p_return=p_return,
            idle_seconds=idle_seconds,
        )
        if not decision.should_ping:
            return decision

        if not dry_run and client is not None:
            # Gửi đúng prefix giữ nguyên thứ tự + max_tokens=1 để gia hạn TTL với chi phí tối thiểu
            ping_messages = list(prefix_messages) + [{"role": "user", "content": "."}]
            client.chat.completions.create(
                model=model,
                messages=ping_messages,
                tools=tools_spec,
                max_tokens=1,
                temperature=0,
            )

        self.ping_count += 1
        self.total_ping_cost_usd = round(self.total_ping_cost_usd + decision.c_ping_usd, 6)
        return decision


def compare_warm_vs_switch_model(
    *,
    cached_prefix_tokens: int,
    new_input_tokens: int,
    output_tokens: int,
    model_a_prices: tuple[float, float, float],  # (input, cached_input, output) per 1M
    model_b_prices: tuple[float, float, float],
) -> dict[str, Any]:
    """So sánh chi phí lượt kế tiếp giữa giữ Model A (Warm) vs đổi sang Model B (Cold)."""
    in_a, cached_a, out_a = model_a_prices
    in_b, _cached_b, out_b = model_b_prices
    total_in = cached_prefix_tokens + new_input_tokens

    cost_a = (
        (cached_prefix_tokens / 1_000_000) * cached_a
        + (new_input_tokens / 1_000_000) * in_a
        + (output_tokens / 1_000_000) * out_a
    )
    cost_b = (total_in / 1_000_000) * in_b + (output_tokens / 1_000_000) * out_b
    return {
        "warm_model_a_usd": round(cost_a, 6),
        "cold_model_b_usd": round(cost_b, 6),
        "recommended": "stay_warm_model_a" if cost_a <= cost_b else "switch_model_b",
        "savings_usd": round(abs(cost_b - cost_a), 6),
    }


def _normalize_faq_key(text: str) -> str:
    s = text.strip().lower().replace("đ", "d")
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


class FAQResponseCache:
    """Bộ đệm câu trả lời công khai (chính sách / tồn kho) giữa nhiều khách hàng để cắt 100% LLM call lặp."""

    CACHEABLE_INTENTS = frozenset({"policy_question", "inventory_check"})

    def __init__(self, ttl_seconds: float = 300.0, max_entries: int = 256) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._store: dict[str, tuple[float, str]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, intent: str, query: str) -> str | None:
        if intent not in self.CACHEABLE_INTENTS:
            return None
        key = f"{intent}:{_normalize_faq_key(query)}"
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        expires_at, answer = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return answer

    def set(self, intent: str, query: str, answer: str) -> None:
        if intent not in self.CACHEABLE_INTENTS or not answer.strip():
            return
        key = f"{intent}:{_normalize_faq_key(query)}"
        if len(self._store) >= self.max_entries:
            self._store.pop(next(iter(self._store)), None)
        self._store[key] = (time.monotonic() + self.ttl_seconds, answer)

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0
