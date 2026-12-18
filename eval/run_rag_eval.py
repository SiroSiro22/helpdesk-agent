"""Chạy đánh giá bộ Golden RAG 8 câu (Tính năng #6): Recall@3, MRR@3, Abstention Rate, so sánh BM25 vs Hybrid RRF."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import POLICIES_DIR, RUNS_DIR
from src.rag.indexer import DEFAULT_POLICY_INDEX_FILE, index_policies, load_policy_chunks
from src.rag.retriever import HybridPolicyRetriever, SearchMode

DEFAULT_GOLDEN_FILE = PROJECT_ROOT / "eval" / "golden_rag.json"
DEFAULT_OUTPUT_FILE = RUNS_DIR / "rag_eval.json"


def evaluate_rag(
    *,
    golden_file: Path = DEFAULT_GOLDEN_FILE,
    mode: SearchMode = "hybrid",
    top_k: int = 3,
    policies_dir: Path = POLICIES_DIR,
    index_file: Path = DEFAULT_POLICY_INDEX_FILE,
) -> dict[str, Any]:
    index_info = index_policies(policies_dir=policies_dir, index_file=index_file)
    chunks = load_policy_chunks(policies_dir=policies_dir, index_file=index_file)
    retriever = HybridPolicyRetriever(chunks)
    cases: list[dict[str, Any]] = json.loads(golden_file.read_text(encoding="utf-8"))

    in_scope_total = 0
    in_scope_hits = 0
    mrr_sum = 0.0
    abstain_total = 0
    abstain_hits = 0
    details: list[dict[str, Any]] = []

    for case in cases:
        res = retriever.search(case["query"], top_k=top_k, mode=mode)
        got_chunks = [c["id"] for c in res.get("chunks", [])]
        got_docs = [c["doc_id"] for c in res.get("chunks", [])]
        has_evidence = bool(res.get("has_relevant_evidence"))

        if case.get("expect_abstain"):
            abstain_total += 1
            passed = (not has_evidence) and (len(got_chunks) == 0)
            if passed:
                abstain_hits += 1
            details.append(
                {
                    "id": case["id"],
                    "type": "out_of_scope",
                    "passed": passed,
                    "has_relevant_evidence": has_evidence,
                    "retrieved_chunks": got_chunks,
                    "top_scores": res.get("top_scores"),
                }
            )
        else:
            in_scope_total += 1
            expected_docs = set(case.get("expected_doc_ids", []))
            expected_chunks = set(case.get("expected_chunk_ids", []))
            chunk_hit = any(cid in expected_chunks for cid in got_chunks) if expected_chunks else False
            doc_hit = any(did in expected_docs for did in got_docs) if expected_docs else False
            passed = has_evidence and (chunk_hit or doc_hit)
            if passed:
                in_scope_hits += 1
            rr = 0.0
            for rank, cid in enumerate(got_chunks, start=1):
                if cid in expected_chunks or (got_docs[rank - 1] in expected_docs):
                    rr = 1.0 / rank
                    break
            mrr_sum += rr
            details.append(
                {
                    "id": case["id"],
                    "type": "in_scope",
                    "passed": passed,
                    "expected_chunks": sorted(expected_chunks),
                    "retrieved_chunks": got_chunks,
                    "reciprocal_rank": round(rr, 4),
                }
            )

    recall_at_k = (in_scope_hits / in_scope_total) if in_scope_total else 0.0
    mrr_at_k = (mrr_sum / in_scope_total) if in_scope_total else 0.0
    abstention_rate = (abstain_hits / abstain_total) if abstain_total else 1.0
    overall_pass = (in_scope_hits + abstain_hits) / len(cases) if cases else 0.0

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "top_k": top_k,
        "index_stats": index_info,
        "total_questions": len(cases),
        "in_scope_questions": in_scope_total,
        "out_of_scope_questions": abstain_total,
        f"recall_at_{top_k}": round(recall_at_k, 4),
        f"mrr_at_{top_k}": round(mrr_at_k, 4),
        "abstention_rate": round(abstention_rate, 4),
        "overall_accuracy": round(overall_pass, 4),
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Đánh giá bộ Golden RAG 8 câu của SiroTech.")
    parser.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_FILE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()

    report = evaluate_rag(golden_file=args.golden, mode=args.mode, top_k=args.top_k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"=== SiroTech RAG Golden Eval ({args.mode}, top_k={args.top_k}) ===")
    print(f"Indexed: {report['index_stats']['documents']} docs -> {report['index_stats']['active_chunks']} chunks")
    print(f"Recall@{args.top_k} (in-scope {report['in_scope_questions']} câu): {report[f'recall_at_{args.top_k}']:.1%}")
    print(f"MRR@{args.top_k}: {report[f'mrr_at_{args.top_k}']:.4f}")
    print(f"Abstention Rate (ngoài tài liệu {report['out_of_scope_questions']} câu): {report['abstention_rate']:.1%}")
    print(f"Overall ({report['total_questions']} câu): {report['overall_accuracy']:.1%}")
    for d in report["details"]:
        mark = "PASS" if d["passed"] else "FAIL"
        print(f"  [{mark}] {d['id']} ({d['type']}): retrieved={d['retrieved_chunks']}")
    print(f"Saved report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
