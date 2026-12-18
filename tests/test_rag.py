"""Tests cho Tính năng #6: RAG Chính sách có Trích dẫn & Grounding (Idempotent Index, Hybrid RRF, Citation Verifier, Golden Set)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.agent import run_helpdesk_agent
from src.rag import (
    HybridPolicyRetriever,
    index_policies,
    load_policy_chunks,
    search_policy,
    verify_citations,
)
from src.tools import execute_tool


def test_policy_index_only_markdown_and_idempotent(tmp_path):
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    (policies_dir / "01_test_policy.md").write_text(
        "# Chính sách Test (doc_id: pol_test)\n\n## 1. Quy định A\nPhí mở hộp là 5%.\n\n## 2. Quy định B\nBảo hành 12 tháng.\n",
        encoding="utf-8",
    )
    # File JSON giả lập đơn hàng cố tình đặt lẫn -> PHẢI bị bỏ qua hoàn toàn
    (policies_dir / "orders.json").write_text('[{"order_id": "DH-2026-001"}]', encoding="utf-8")

    index_file = tmp_path / "policy_index.json"
    first = index_policies(policies_dir=policies_dir, index_file=index_file)
    assert first["ok"] is True
    assert first["documents"] == 1
    assert first["active_chunks"] == 2
    assert first["inserted"] == 2

    # Chạy lại lần 2 -> idempotent, không nhân đôi chunk
    second = index_policies(policies_dir=policies_dir, index_file=index_file, force=True)
    assert second["active_chunks"] == 2
    assert second["inserted"] == 0
    assert second["unchanged"] == 2

    chunks = load_policy_chunks(policies_dir=policies_dir, index_file=index_file)
    assert [c["chunk_id"] for c in chunks] == ["pol_test#1", "pol_test#2"]
    assert all("DH-2026-001" not in c["text"] for c in chunks)


def test_hybrid_search_golden_recall_and_abstention(tmp_path):
    from eval.run_rag_eval import evaluate_rag

    report = evaluate_rag(
        mode="hybrid",
        top_k=3,
        index_file=tmp_path / "policy_index.json",
    )
    assert report["total_questions"] == 8
    assert report["in_scope_questions"] == 6
    assert report["out_of_scope_questions"] == 2
    assert report["recall_at_3"] == 1.0
    assert report["abstention_rate"] == 1.0


def test_citation_verifier_checks_existence_and_escape_hatch():
    chunks = [
        {"id": "pol_return#2", "text": "Phí mở hộp 5% nếu không lỗi."},
        {"id": "pol_return#3", "text": "Hàng xả kho không áp dụng đổi trả."},
    ]

    ok = verify_citations(
        "Đổi theo nhu cầu mất phí mở hộp 5% [pol_return#2], hàng xả kho không đổi được [pol_return#3].",
        chunks,
        has_relevant_evidence=True,
    )
    assert ok["passed"] is True
    assert ok["valid_ids"] == ["pol_return#2", "pol_return#3"]
    assert ok["invalid_ids"] == []

    hallucinated = verify_citations(
        "Đổi miễn phí trong 30 ngày [pol_fake#99].",
        chunks,
        has_relevant_evidence=True,
    )
    assert hallucinated["passed"] is False
    assert hallucinated["invalid_ids"] == ["pol_fake#99"]

    missing_cite = verify_citations(
        "Đổi theo nhu cầu mất phí mở hộp 5%.",
        chunks,
        has_relevant_evidence=True,
    )
    assert missing_cite["passed"] is False

    # Escape Hatch khi ngoài tài liệu
    good_abstain = verify_citations(
        "Xin lỗi, hiện không có thông tin về thuê xe máy điện trong tài liệu chính sách của SiroTech.",
        [],
        has_relevant_evidence=False,
    )
    assert good_abstain["passed"] is True
    assert good_abstain["abstained"] is True

    bad_hallucination_oos = verify_citations(
        "SiroTech có cho thuê xe máy điện với giá 200.000đ/ngày.",
        [],
        has_relevant_evidence=False,
    )
    assert bad_hallucination_oos["passed"] is False


def test_execute_siro_search_policy_and_agent_citation_audit(tmp_path):
    idx_file = tmp_path / "policy_index.json"
    res = execute_tool(
        "siro_search_policy",
        {"query": "phí đổi trả không lỗi và hàng xả kho", "top_k": 3},
        policy_index_file=idx_file,
    )
    assert res["ok"] is True
    assert res["has_relevant_evidence"] is True
    assert any(c["id"].startswith("pol_return#") for c in res["chunks"])

    # Giả lập Agent gọi siro_search_policy rồi trả lời có trích dẫn [pol_return#2]
    responses = iter(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="",
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_rag_1",
                                    function=SimpleNamespace(
                                        name="siro_search_policy",
                                        arguments=json.dumps({"query": "phí đổi trả không lỗi", "top_k": 3}),
                                    ),
                                )
                            ],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="Đổi trả theo nhu cầu cá nhân áp dụng phí mở hộp 5% [pol_return#2].",
                            tool_calls=[],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=150, completion_tokens=30),
            ),
        ]
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: next(responses)))
    )
    trace_file = tmp_path / "rag_trace.jsonl"
    run = run_helpdesk_agent(
        "Đổi trả không lỗi mất phí bao nhiêu?",
        client=fake_client,
        classify_first=False,
        policy_index_file=idx_file,
        trace_file=trace_file,
    )
    assert run.stop_reason == "completed"
    assert run.citation_check is not None
    assert run.citation_check["passed"] is True
    assert "pol_return#2" in run.citation_check["valid_ids"]
    assert any(span.get("event") == "citation_verified" for span in run.trace)


def test_agent_enforces_escape_hatch_and_repairs_bad_citation(tmp_path):
    idx_file = tmp_path / "policy_index.json"

    # Case 1: Out-of-scope nhưng model cố bịa -> Agent phải cưỡng chế Escape Hatch
    oos_responses = iter(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="",
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_oos_1",
                                    function=SimpleNamespace(
                                        name="siro_search_policy",
                                        arguments=json.dumps({"query": "cho thuê xe máy điện du lịch", "top_k": 3}),
                                    ),
                                )
                            ],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20),
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="SiroTech cho thuê xe máy điện giá 150.000đ/ngày [pol_fake#1].",
                            tool_calls=[],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=90, completion_tokens=20),
            ),
        ]
    )
    oos_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: next(oos_responses)))
    )
    oos_run = run_helpdesk_agent(
        "SiroTech có cho thuê xe máy điện không?",
        client=oos_client,
        classify_first=False,
        policy_index_file=idx_file,
    )
    assert oos_run.citation_check is not None
    assert oos_run.citation_check["passed"] is True
    assert oos_run.citation_check["abstained"] is True
    assert "[pol_fake#1]" not in oos_run.answer

    # Case 2: In-scope nhưng lượt đầu model quên citation -> Agent tự yêu cầu sửa 1 lượt và đạt PASS
    repair_responses = iter(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="",
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_rep_1",
                                    function=SimpleNamespace(
                                        name="siro_search_policy",
                                        arguments=json.dumps({"query": "phí đổi trả không lỗi", "top_k": 3}),
                                    ),
                                )
                            ],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20),
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="Đổi theo nhu cầu mất phí mở hộp 5%.",
                            tool_calls=[],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=90, completion_tokens=20),
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content="Đổi trả theo nhu cầu cá nhân áp dụng phí mở hộp 5% [pol_return#2].",
                            tool_calls=[],
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=110, completion_tokens=25),
            ),
        ]
    )
    repair_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: next(repair_responses)))
    )
    rep_run = run_helpdesk_agent(
        "Đổi trả không lỗi mất phí bao nhiêu?",
        client=repair_client,
        classify_first=False,
        policy_index_file=idx_file,
    )
    assert rep_run.citation_check is not None
    assert rep_run.citation_check["passed"] is True
    assert "pol_return#2" in rep_run.citation_check["valid_ids"]
    assert any(sp.get("event") == "citation_repair_requested" for sp in rep_run.trace)
