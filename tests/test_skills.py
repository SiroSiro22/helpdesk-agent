"""Tests cho Tính năng #5: Agent Skill (Progressive Disclosure 3 mức + verify_return.py)."""

from src.agent import SYSTEM_PROMPT
from src.skills import discover_skills, load_skill_content
from src.tools import siro_create_ticket, siro_load_skill, siro_run_return_verifier


def test_progressive_disclosure_level1_catalog_is_concise():
    skills = discover_skills()
    assert [s.name for s in skills] == ["doi-tra-bao-hanh"]
    assert "KHÔNG dùng" in skills[0].description

    # Mức 1 Discovery: SYSTEM_PROMPT chứa metadata nhưng KHÔNG chứa toàn thân quy trình chi tiết
    assert "<available_skills>" in SYSTEM_PROMPT
    assert "doi-tra-bao-hanh" in SYSTEM_PROMPT
    assert "Workflow (6 bước bắt buộc)" not in SYSTEM_PROMPT


def test_load_skill_levels_2_and_3_and_block_traversal():
    # Mức 2: đọc SKILL.md
    s2 = siro_load_skill("doi-tra-bao-hanh")
    assert s2["ok"] is True
    assert s2["path"] == "SKILL.md"
    assert "Workflow (6 bước bắt buộc)" in s2["content"]
    assert "PASSED" in s2["content"]

    # Mức 3: đọc references/
    s3 = siro_load_skill("doi-tra-bao-hanh", "references/return-policy.md")
    assert s3["ok"] is True
    assert "5%" in s3["content"]

    # Chặn path traversal đọc file ngoài thư mục skill (vd .env)
    blocked = load_skill_content("doi-tra-bao-hanh", "../../.env.example")
    assert blocked["ok"] is False
    assert blocked["error"] == "path_outside_skill_sandbox"
    assert "hint" in blocked


def test_verify_return_eligible_voluntary_upgrade_and_ticket_dod(tmp_path):
    tickets_file = tmp_path / "tickets.json"

    # DH-2026-009 (delivered 2026-12-17, total 890,000đ) đổi lên KB-K2PRO (2,490,000đ) -> 1 ngày <= 7 ngày
    pre = siro_run_return_verifier(
        order_id="DH-2026-009",
        is_defect=False,
        target_sku="KB-K2PRO",
        reference_date="2026-12-18",
        check_ticket=False,
        tickets_file=tickets_file,
    )
    assert pre["verdict"] == "PASSED"
    assert pre["eligible"] is True
    assert pre["days_since_delivery"] == 1
    assert pre["restocking_fee_vnd"] == 44500  # 5% * 890,000
    assert pre["price_diff_vnd"] == 1600000  # 2,490,000 - 890,000
    assert pre["customer_pays_vnd"] == 1644500

    # Chưa tạo ticket mà gọi check_ticket=True -> FAILED!
    missing_tk = siro_run_return_verifier(
        order_id="DH-2026-009",
        is_defect=False,
        target_sku="KB-K2PRO",
        reference_date="2026-12-18",
        check_ticket=True,
        tickets_file=tickets_file,
    )
    assert missing_tk["verdict"] == "FAILED"

    # Tạo đúng 1 ticket rồi verify lại -> PASSED!
    created = siro_create_ticket(
        order_id="DH-2026-009",
        issue_type="doi_tra",
        note="Đổi Hub Anker sang Keychron K2 Pro",
        idempotency_key="req-DH-2026-009-doi_tra",
        tickets_file=tickets_file,
    )
    assert created["ok"] is True

    verified = siro_run_return_verifier(
        order_id="DH-2026-009",
        is_defect=False,
        target_sku="KB-K2PRO",
        reference_date="2026-12-18",
        check_ticket=True,
        tickets_file=tickets_file,
    )
    assert verified["verdict"] == "PASSED"
    assert verified["ticket_check"]["matching_count"] == 1


def test_verify_return_rejects_clearance_overdue_and_in_transit(tmp_path):
    tickets_file = tmp_path / "tickets.json"

    # Hàng clearance (DH-2026-008: CHG-GAN100-DEMO) không đổi theo nhu cầu
    clearance = siro_run_return_verifier(
        order_id="DH-2026-008", is_defect=False, reference_date="2026-12-18", tickets_file=tickets_file
    )
    assert clearance["eligible"] is False and clearance["verdict"] == "FAILED"

    # Nhưng nếu lỗi kỹ thuật (is_defect=True) thì vẫn được bảo hành 0đ phí
    clearance_defect = siro_run_return_verifier(
        order_id="DH-2026-008", is_defect=True, reference_date="2026-12-18", tickets_file=tickets_file
    )
    assert clearance_defect["eligible"] is True and clearance_defect["restocking_fee_vnd"] == 0

    # Đơn DH-2026-007 giao 2026-11-28 -> 20 ngày (> 7 ngày và > 15 ngày) -> từ chối
    overdue = siro_run_return_verifier(
        order_id="DH-2026-007", is_defect=False, reference_date="2026-12-18", tickets_file=tickets_file
    )
    assert overdue["eligible"] is False and overdue["days_since_delivery"] == 20

    # Đơn DH-2026-001 đang giao (in_transit) -> từ chối
    in_transit = siro_run_return_verifier(
        order_id="DH-2026-001", is_defect=False, reference_date="2026-12-18", tickets_file=tickets_file
    )
    assert in_transit["eligible"] is False
