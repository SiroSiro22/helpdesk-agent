"""Demo Prompt Caching (Keep-Warm 3 pings) & Agent Skill `doi-tra-bao-hanh` (verdict PASSED)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cache_manager import KeepWarmManager, compare_warm_vs_switch_model  # noqa: E402
from src.tools import siro_create_ticket, siro_load_skill, siro_run_return_verifier  # noqa: E402


def main() -> None:
    print("=== 1. DEMO KEEP-WARM PING (TỐI ĐA 3 LẦN, NGƯỠNG HÒA VỐN 11.1%) ===")
    kw = KeepWarmManager(price_input_per_1m=5.0, price_cached_per_1m=0.5, min_prefix_tokens=10_000, max_pings=3)
    for minute, p_ret in ((4.5, 0.60), (9.0, 0.30), (13.5, 0.14), (18.0, 0.06)):
        dec = kw.send_ping_if_worth(
            client=None,
            model="Qwen-27B",
            prefix_messages=[],
            tools_spec=[],
            prefix_tokens=50_000,
            tab_alive=True,
            p_return=p_ret,
            dry_run=True,
        )
        print(
            f"  Phút {minute:>4.1f} | P={p_ret:.2f} | ping={dec.should_ping!s:<5} "
            f"| reason={dec.reason:<23} | saving=${dec.expected_saving_usd:.4f} vs ping=${dec.c_ping_usd:.4f}"
        )
    print(f"  -> Tổng ping đã gửi: {kw.ping_count}/3 | Tổng phí giữ ấm: ${kw.total_ping_cost_usd:.4f}")
    cmp = compare_warm_vs_switch_model(
        cached_prefix_tokens=50_000,
        new_input_tokens=2_000,
        output_tokens=1_000,
        model_a_prices=(5.0, 0.5, 20.0),
        model_b_prices=(1.0, 0.1, 5.0),
    )
    print(f"  -> Warm Model A vs Switch Model B: {json.dumps(cmp, ensure_ascii=False)}\n")

    print("=== 2. DEMO AGENT SKILL `doi-tra-bao-hanh` (PROGRESSIVE DISCLOSURE + VERIFIER) ===")
    skill = siro_load_skill("doi-tra-bao-hanh")
    print(f"  [Level 2 Activation] Loaded {skill['skill']}/{skill['path']} ({skill['chars']} chars)")
    with tempfile.TemporaryDirectory() as tmp:
        tf = Path(tmp) / "tickets.json"
        pre = siro_run_return_verifier(
            order_id="DH-2026-009", is_defect=False, target_sku="KB-K2PRO", reference_date="2026-12-18", tickets_file=tf
        )
        print(
            f"  [Pre-check] eligible={pre['eligible']} | fee_5%={pre['restocking_fee_vnd']:,}đ "
            f"| diff={pre['price_diff_vnd']:,}đ | total_pay={pre['customer_pays_vnd']:,}đ"
        )
        tk = siro_create_ticket(
            order_id="DH-2026-009",
            issue_type="doi_tra",
            note="Đổi Hub Anker sang Keychron K2 Pro",
            idempotency_key="demo-DH-2026-009-doi_tra",
            tickets_file=tf,
        )
        print(f"  [Create Ticket] {tk['ticket']['ticket_id']} (deduplicated={tk['deduplicated']})")
        post = siro_run_return_verifier(
            order_id="DH-2026-009",
            is_defect=False,
            target_sku="KB-K2PRO",
            reference_date="2026-12-18",
            check_ticket=True,
            tickets_file=tf,
        )
        print(f"  [Final Verification] verdict={post['verdict']} | tickets={post['ticket_check']}")


if __name__ == "__main__":
    main()
