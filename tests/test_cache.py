"""Tests cho Prompt Caching Guard, CacheTelemetry & Keep-Warm Ping Manager."""

from types import SimpleNamespace

from src.cache_manager import (
    CacheTelemetry,
    KeepWarmManager,
    compare_warm_vs_switch_model,
    compute_prefix_hash,
    estimate_return_probability,
)
from src.tools import TOOLS_SPEC


def test_prefix_stability_detects_invalidation_on_change_or_reorder():
    h1 = compute_prefix_hash("Static prompt", TOOLS_SPEC)
    tel = CacheTelemetry(prefix_hash=h1)

    # Giữ nguyên -> ổn định
    assert tel.check_prefix("Static prompt", TOOLS_SPEC) is True
    assert tel.prefix_invalidations == 0

    # Gắn timestamp đầu prompt -> phát hiện Prefix Cache Invalidation
    assert tel.check_prefix("[19:15:00] Static prompt", TOOLS_SPEC) is False
    assert tel.prefix_invalidations == 1

    # Đổi thứ tự tools -> cũng phát hiện Prefix Cache Invalidation
    reordered = list(reversed(TOOLS_SPEC))
    assert tel.check_prefix("[19:15:00] Static prompt", reordered) is False
    assert tel.prefix_invalidations == 2


def test_keep_warm_4_gates_and_max_3_pings():
    kw = KeepWarmManager(
        price_input_per_1m=5.0,
        price_cached_per_1m=0.5,
        min_prefix_tokens=10_000,
        max_pings=3,
    )
    assert kw.break_even_probability == 0.1111  # 1 / 9

    # Cổng 1: Tab đã đóng -> chặn ngay
    d_closed = kw.evaluate(prefix_tokens=50_000, tab_alive=False, p_return=0.80)
    assert d_closed.should_ping is False and d_closed.reason == "tab_closed"

    # Cổng 2: Prefix ngắn -> chặn
    d_short = kw.evaluate(prefix_tokens=3_000, tab_alive=True, p_return=0.80)
    assert d_short.should_ping is False and d_short.reason == "prefix_too_short"

    # Cổng 4: Xác suất dưới ngưỡng hòa vốn 11.1% -> chặn
    d_low = kw.evaluate(prefix_tokens=50_000, tab_alive=True, p_return=0.08)
    assert d_low.should_ping is False and d_low.reason == "negative_expected_value"

    # Gửi thành công tối đa 3 lần ping (phút 4.5, 9, 13.5), lần thứ 4 bị chặn bởi max_pings
    calls = []

    class FakePingClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace()

    client = FakePingClient()
    for p in (0.60, 0.30, 0.14):
        dec = kw.send_ping_if_worth(
            client=client,
            model="Qwen-27B",
            prefix_messages=[{"role": "system", "content": "S"}],
            tools_spec=TOOLS_SPEC,
            prefix_tokens=50_000,
            tab_alive=True,
            p_return=p,
        )
        assert dec.should_ping is True
        assert dec.reason == "approved_keep_warm"

    assert kw.ping_count == 3
    assert len(calls) == 3
    assert all(c["max_tokens"] == 1 for c in calls)
    assert kw.total_ping_cost_usd == 0.075  # 3 * $0.025

    # Lần thứ 4 -> bị chặn bởi max_pings_reached dù p_return cao
    d4 = kw.send_ping_if_worth(
        client=client,
        model="Qwen-27B",
        prefix_messages=[{"role": "system", "content": "S"}],
        tools_spec=TOOLS_SPEC,
        prefix_tokens=50_000,
        tab_alive=True,
        p_return=0.50,
    )
    assert d4.should_ping is False and d4.reason == "max_pings_reached"

    # Khi user nhắn lại -> reset bộ đếm ping
    kw.reset_on_user_activity()
    assert kw.ping_count == 0


def test_empirical_return_probability_and_warm_vs_switch_slide52():
    # 10 phiên còn mở ở t=270s: 6 phiên nhắn lại trước 570s -> P = 0.6
    gaps = [100, 280, 300, 350, 400, 500, 560, 700, 900, 1200, 1500]
    p = estimate_return_probability(idle_seconds=270, ttl_seconds=300, historical_gaps_sec=gaps)
    assert p == 0.6

    # Kiểm chứng đúng bài toán Slide 52-53: Warm Model A ($0.055) rẻ hơn Switch Model B ($0.057)
    cmp = compare_warm_vs_switch_model(
        cached_prefix_tokens=50_000,
        new_input_tokens=2_000,
        output_tokens=1_000,
        model_a_prices=(5.0, 0.5, 20.0),
        model_b_prices=(1.0, 0.1, 5.0),
    )
    assert cmp["warm_model_a_usd"] == 0.055
    assert cmp["cold_model_b_usd"] == 0.057
    assert cmp["recommended"] == "stay_warm_model_a"
