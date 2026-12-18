"""Tính năng #6: RAG Chính sách SiroTech (Idempotent Indexer, Hybrid BM25+Vector RRF, Citation Verifier)."""

from src.rag.citation import CITATION_RE, extract_citations, is_abstention, verify_citations
from src.rag.indexer import (
    DEFAULT_POLICY_INDEX_FILE,
    PolicyChunk,
    PolicyIndexer,
    index_policies,
    load_policy_chunks,
)
from src.rag.retriever import HybridPolicyRetriever, search_policy

__all__ = [
    "CITATION_RE",
    "DEFAULT_POLICY_INDEX_FILE",
    "HybridPolicyRetriever",
    "PolicyChunk",
    "PolicyIndexer",
    "extract_citations",
    "index_policies",
    "is_abstention",
    "load_policy_chunks",
    "search_policy",
    "verify_citations",
]
