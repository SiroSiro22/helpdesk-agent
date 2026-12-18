"""Hybrid Retriever (BM25 + TF-IDF Subword Vector + RRF k=60) cho kho RAG Chính sách SiroTech.

- BM25 bắt chính xác mã SKU, con số (7 ngày, 15 ngày, 5%, 1.500.000đ, VAT, COD).
- Vector Cosine (từ + character n-gram 3..5) bắt diễn đạt tiếng Việt đồng nghĩa / không dấu / gõ tắt.
- Reciprocal Rank Fusion (RRF, k=60) hợp nhất thứ hạng ổn định không cần chuẩn hoá thang điểm.
- Ngưỡng Escape Hatch: nếu không có chunk nào đủ độ liên quan -> báo rõ để Agent từ chối khéo, không bịa.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from src.config.settings import POLICIES_DIR
from src.rag.indexer import DEFAULT_POLICY_INDEX_FILE, PolicyIndexer, load_policy_chunks

SearchMode = Literal["hybrid", "bm25", "vector"]

_RETRIEVER_CACHE: dict[tuple[str, str], tuple[tuple[tuple[str, int, int], ...], HybridPolicyRetriever]] = {}

_TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹđĐ_%-]+")

# Stopwords tiếng Việt phổ biến trong câu hỏi để tránh trùng giả trên câu ngoài tài liệu
_VI_STOPWORDS = frozenset(
    {
        "la", "va", "cua", "cho", "co", "khong", "duoc", "nhu", "the", "nao", "bao", "nhieu",
        "hay", "thi", "tai", "voi", "ve", "trong", "khi", "neu", "tu", "den", "cac", "mot",
        "nhung", "nay", "kia", "do", "bi", "se", "da", "dang", "con", "het", "minh", "ban",
        "toi", "em", "anh", "chi", "shop", "cua", "hang", "sirotech", "hoi", "xin", "giup",
        "a", "oi", "nha", "nhe", "vay", "sao", "gi", "ai", "dau", "nao", "coi", "xem",
        "biết", "không", "được", "như", "thế", "nào", "nhiêu", "với", "trong", "nếu", "đến",
        "các", "một", "những", "này", "đó", "bị", "sẽ", "đã", "đang", "còn", "hết", "mình",
        "bạn", "tôi", "cửa", "hàng", "hỏi", "giúp", "vậy", "gì", "đâu",
    }
)


def _fold_accents(text: str) -> str:
    text = text.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _tokenize_bm25(text: str) -> list[str]:
    """Tạo token có dấu + không dấu (bỏ stopwords chung) để bắt cả từ khóa chính xác lẫn không dấu."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip("_-")
        if len(clean) < 2 and not clean.isdigit():
            continue
        folded = _fold_accents(clean)
        if clean in _VI_STOPWORDS or folded in _VI_STOPWORDS:
            continue
        out.append(folded)
        if clean != folded:
            out.append(clean)
    return out


def _vector_features(text: str) -> Counter[str]:
    """Tạo vector đặc trưng gồm từ (unigram + bigram) và character n-gram (3..4) trên bản chuẩn hoá."""
    folded = _fold_accents(text)
    words = [
        w.strip("_-")
        for w in _TOKEN_RE.findall(folded)
        if (len(w.strip("_-")) >= 2 or w.strip("_-").isdigit()) and w.strip("_-") not in _VI_STOPWORDS
    ]
    feats: Counter[str] = Counter()
    for w in words:
        feats[f"w:{w}"] += 2.0
        if len(w) >= 3:
            padded = f"<{w}>"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    feats[f"c{n}:{padded[i:i+n]}"] += 0.35
    for i in range(len(words) - 1):
        feats[f"bg:{words[i]}_{words[i+1]}"] += 2.5
    return feats


class HybridPolicyRetriever:
    """Bộ truy xuất Hybrid (BM25 + Vector Cosine + RRF k=60) trên tập chunk chính sách."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        *,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        min_bm25_score: float = 3.0,
        min_vector_score: float = 0.16,
    ) -> None:
        self.chunks = chunks
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.rrf_k = rrf_k
        self.min_bm25_score = min_bm25_score
        self.min_vector_score = min_vector_score

        self._n = len(chunks)
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df_bm25: Counter[str] = Counter()

        self._doc_vecs: list[dict[str, float]] = []
        self._doc_norms: list[float] = []
        self._df_vec: Counter[str] = Counter()

        raw_vecs: list[Counter[str]] = []
        for ch in chunks:
            text = f"{ch.get('heading_path', '')}\n{ch.get('text', '')}"
            toks = _tokenize_bm25(text)
            c_toks = Counter(toks)
            self._doc_tokens.append(c_toks)
            self._doc_lens.append(len(toks))
            for t in c_toks:
                self._df_bm25[t] += 1

            vf = _vector_features(text)
            raw_vecs.append(vf)
            for f in vf:
                self._df_vec[f] += 1

        self._avgdl = (sum(self._doc_lens) / self._n) if self._n else 1.0

        # Precompute TF-IDF L2-normalized vectors
        for vf in raw_vecs:
            vec: dict[str, float] = {}
            sq_sum = 0.0
            for feat, tf in vf.items():
                idf = math.log((self._n + 1) / (self._df_vec[feat] + 1)) + 1.0
                val = (1.0 + math.log(tf)) * idf
                vec[feat] = val
                sq_sum += val * val
            self._doc_vecs.append(vec)
            self._doc_norms.append(math.sqrt(sq_sum) or 1.0)

    def _score_bm25(self, query: str) -> list[float]:
        q_tokens = _tokenize_bm25(query)
        if not q_tokens or self._n == 0:
            return [0.0] * self._n
        scores = [0.0] * self._n
        for qt in set(q_tokens):
            df = self._df_bm25.get(qt, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
            for i, c_toks in enumerate(self._doc_tokens):
                tf = c_toks.get(qt, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[i]
                denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * dl / self._avgdl)
                scores[i] += idf * (tf * (self.bm25_k1 + 1.0)) / denom
        return scores

    def _score_vector(self, query: str) -> list[float]:
        qf = _vector_features(query)
        if not qf or self._n == 0:
            return [0.0] * self._n
        q_vec: dict[str, float] = {}
        q_sq = 0.0
        for feat, tf in qf.items():
            df = self._df_vec.get(feat, 0)
            if df == 0:
                continue
            idf = math.log((self._n + 1) / (df + 1)) + 1.0
            val = (1.0 + math.log(tf)) * idf
            q_vec[feat] = val
            q_sq += val * val
        if q_sq <= 0.0:
            return [0.0] * self._n
        q_norm = math.sqrt(q_sq)

        scores = [0.0] * self._n
        for i, d_vec in enumerate(self._doc_vecs):
            dot = sum(qv * d_vec[f] for f, qv in q_vec.items() if f in d_vec)
            scores[i] = dot / (q_norm * self._doc_norms[i])
        return scores

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        mode: SearchMode = "hybrid",
    ) -> dict[str, Any]:
        clean_q = (query or "").strip()
        if not clean_q:
            return {
                "ok": False,
                "error": "empty_policy_query",
                "hint": "Cần cung cấp câu hỏi hoặc từ khóa chính sách (ví dụ: 'phí đổi trả không lỗi' hoặc 'xuất hoá đơn VAT').",
            }
        if not self.chunks:
            return {
                "ok": True,
                "query": clean_q,
                "mode": mode,
                "top_k": top_k,
                "chunks": [],
                "has_relevant_evidence": False,
                "abstention_hint": "Kho tài liệu chính sách đang trống. Không bịa thông tin.",
                "message": "Không tìm thấy tài liệu chính sách nào.",
            }

        k = max(1, min(int(top_k), 10))
        bm25_scores = self._score_bm25(clean_q)
        vec_scores = self._score_vector(clean_q)

        bm25_ranked = sorted(range(self._n), key=lambda i: bm25_scores[i], reverse=True)
        vec_ranked = sorted(range(self._n), key=lambda i: vec_scores[i], reverse=True)

        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}
        vec_rank = {idx: rank for rank, idx in enumerate(vec_ranked, start=1)}

        fused_scores: list[tuple[int, float]] = []
        for i in range(self._n):
            if mode == "bm25":
                score = bm25_scores[i]
            elif mode == "vector":
                score = vec_scores[i]
            else:
                # Chỉ cộng đóng góp RRF cho các nhánh có điểm > 0
                rrf = 0.0
                if bm25_scores[i] > 0:
                    rrf += 1.0 / (self.rrf_k + bm25_rank[i])
                if vec_scores[i] > 0:
                    rrf += 1.0 / (self.rrf_k + vec_rank[i])
                score = rrf
            fused_scores.append((i, score))

        fused_scores.sort(
            key=lambda item: (item[1], bm25_scores[item[0]], vec_scores[item[0]]),
            reverse=True,
        )

        # Kiểm tra độ liên quan của kết quả tốt nhất để kích hoạt Escape Hatch khi câu hỏi ngoài tài liệu
        top_idx = fused_scores[0][0]
        top_bm25 = bm25_scores[top_idx]
        top_vec = vec_scores[top_idx]
        q_folded_tokens = {
            _fold_accents(t.strip("_-"))
            for t in _TOKEN_RE.findall(clean_q.lower())
            if (len(t.strip("_-")) >= 2 or t.strip("_-").isdigit())
            and _fold_accents(t.strip("_-")) not in _VI_STOPWORDS
        }
        top_doc_toks = self._doc_tokens[top_idx]
        top_coverage = (
            sum(1 for qt in q_folded_tokens if top_doc_toks.get(qt, 0) > 0) / len(q_folded_tokens)
            if q_folded_tokens
            else 0.0
        )
        strong_short_match = (top_coverage >= 0.6 and top_vec >= 0.12) or (
            0 < len(q_folded_tokens) <= 2 and top_coverage == 1.0 and top_bm25 >= self.min_bm25_score
        )
        if mode == "bm25":
            has_evidence = (top_bm25 >= self.min_bm25_score) and (
                top_vec >= (self.min_vector_score * 0.75) or strong_short_match
            )
        elif mode == "vector":
            has_evidence = (top_vec >= self.min_vector_score) or strong_short_match
        else:
            has_evidence = (top_bm25 >= self.min_bm25_score) and (
                top_vec >= self.min_vector_score or strong_short_match
            )

        if not has_evidence:
            return {
                "ok": True,
                "query": clean_q,
                "mode": mode,
                "top_k": k,
                "chunks": [],
                "has_relevant_evidence": False,
                "top_scores": {"bm25": round(top_bm25, 4), "vector": round(top_vec, 4)},
                "abstention_hint": (
                    "Không tìm thấy quy định khớp trong tài liệu chính sách SiroTech. "
                    "Hãy từ chối khéo, nói rõ ngoài phạm vi tài liệu chính sách hiện có và gợi ý liên hệ hotline 1900-0000; "
                    "TUYỆT ĐỐI không bịa chính sách hoặc bịa mã trích dẫn [doc#n]."
                ),
                "message": "Không có tài liệu chính sách phù hợp (kích hoạt Escape Hatch).",
            }

        selected: list[dict[str, Any]] = []
        for idx, fused in fused_scores[:k]:
            if bm25_scores[idx] <= 0 and vec_scores[idx] <= 0:
                continue
            ch = self.chunks[idx]
            selected.append(
                {
                    "id": ch["chunk_id"],
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "heading_path": ch["heading_path"],
                    "source_file": ch["source_file"],
                    "status": ch.get("status", "active"),
                    "text": ch["text"],
                    "score": round(fused, 5),
                    "bm25_score": round(bm25_scores[idx], 4),
                    "vector_score": round(vec_scores[idx], 4),
                }
            )

        return {
            "ok": True,
            "query": clean_q,
            "mode": mode,
            "top_k": k,
            "chunks": selected,
            "has_relevant_evidence": bool(selected),
            "abstention_hint": None,
            "message": f"Tìm thấy {len(selected)} đoạn chính sách phù hợp. Hãy trích dẫn đúng mã [chunk_id] cho mọi ý trả lời.",
        }


def clear_retriever_cache() -> None:
    """Xoá cache retriever trong tiến trình (hữu ích khi test hoặc nạp lại kho chính sách)."""
    _RETRIEVER_CACHE.clear()


def search_policy(
    query: str,
    top_k: int = 3,
    *,
    mode: SearchMode = "hybrid",
    policies_dir: Path = POLICIES_DIR,
    index_file: Path = DEFAULT_POLICY_INDEX_FILE,
) -> dict[str, Any]:
    """Hợp đồng hàm công khai của module src/rag/: tìm đoạn chính sách SiroTech kèm mã [doc_id#n]."""
    indexer = PolicyIndexer(policies_dir=policies_dir, index_file=index_file)
    sig = tuple(indexer._source_signature())
    cache_key = (str(policies_dir.resolve()), str(index_file.resolve()))
    cached = _RETRIEVER_CACHE.get(cache_key)
    if cached is not None and cached[0] == sig and index_file.is_file():
        retriever = cached[1]
    else:
        chunks = indexer.load_active_chunks()
        retriever = HybridPolicyRetriever(chunks)
        _RETRIEVER_CACHE[cache_key] = (sig, retriever)
    return retriever.search(query, top_k=top_k, mode=mode)
