# SiroTech Helpdesk Agent — Đồ Án 1 Tuần (Agentic Engineering, HCMUS CNTN)

Hệ thống **Helpdesk Agent** cho doanh nghiệp hư cấu **SiroTech** (cửa hàng bán thiết bị công nghệ: bàn phím cơ, chuột, tai nghe, màn hình, SSD, phụ kiện). Toàn bộ dữ liệu đơn hàng, sản phẩm, khách hàng và tài liệu chính sách đều **100% hư cấu**.

---

## 1. Kiến trúc hệ thống (Agent = Model + Harness)

```mermaid
flowchart LR
    U["Khách hàng"] --> C["#1 Intent Classifier (Pydantic + Retry <= 2)"]
    C --> M["#3 Persistent Memory (source, date, superseded)"]
    M --> K["Prompt Cache Guard & Keep-Warm (max 3 pings)"]
    K --> L["#2 Agent Loop (Step/Tool Budget + LoopDetector)"]
    L --> S["#5 Agent Skill (doi-tra-bao-hanh + verify_return.py)"]
    L --> T["#4 Tools (4-part Contract + idempotency_key + ok/error/hint)"]
    S --> TR["Trace JSONL (runs/)"]
    T --> TR
```

- **Đã hoàn thành:**
  - Bộ dữ liệu giả lập chuẩn đề: **22 đơn hàng**, **12 sản phẩm**, **7 tài liệu chính sách/FAQ**.
  - **Tính năng #1:** Pydantic Intent Classification + Retry ≤ 2 lần.
  - **Tính năng #2:** Tra đơn, tồn kho qua Tool + ngân sách bước + `LoopDetector` 3 tín hiệu.
  - **Tính năng #3:** Hội thoại nhiều lượt + Persistent Memory (`source`, `date`, `superseded`).
  - **Tính năng #4:** Tool ghi `siro_create_ticket` chống trùng `idempotency_key` + Tool Contract 4 phần + lỗi `{"ok", "error", "hint"}`.
  - **Prompt Caching & Keep-Warm (`src/cache_manager.py`):** Kiểm tra ổn định prefix (`CacheTelemetry`), theo dõi `cached_tokens`, Keep-Warm Ping có 4 cổng điều kiện & giới hạn tối đa **3 lần ping** theo ngưỡng hòa vốn $P_k > 11{,}1\%$, và so sánh Warm vs Switch Model.
  - **Tính năng #5 (phần Skill):** Skill `skills/doi-tra-bao-hanh/` theo **Progressive Disclosure 3 mức** (`SKILL.md` + `references/` + script xác định `scripts/verify_return.py` trả `verdict = PASSED/FAILED`).
- **Sắp triển khai tiếp:** Tính năng `#6` (RAG `[doc#n]` + kiểm bằng code + Golden set 8 câu đo `Recall@3`), `#7` (LangGraph `interrupt()` duyệt hoàn tiền), `#8` (Chặn Injection + Audit Log), `#9` (FastMCP Server), `#10` (Reviewer + Handoff), và bộ Eval 10 case $k \ge 3$.

---

## 2. Bảng phân quyền Tool (Least Privilege — Mức tác dụng phụ 0 → 3)

| Tool | Mức tác dụng phụ | Quyền | Phạm vi | Cần duyệt? |
|---|---|---|---|---|
| `siro_lookup_order` | **0** (Chỉ đọc, cục bộ) | Đọc | Chỉ đơn khớp `order_id` hoặc `phone` trong `data/orders.json` | Không |
| `siro_lookup_inventory` | **0** (Chỉ đọc, cục bộ) | Đọc | Đọc danh mục `data/inventory.json` (tối đa 10 mục/lần) | Không |
| `siro_load_skill` | **0** (Chỉ đọc, cục bộ) | Đọc | Chỉ đọc `SKILL.md` và `references/` trong thư mục `skills/` (chặn `..`) | Không |
| `siro_run_return_verifier` | **0** (Chỉ đọc, xác định) | Đọc/Tính | Chạy `verify_return.py` kiểm điều kiện, tính phí 5%/chênh lệch & xác minh ticket | Không |
| `siro_create_ticket` | **2** (Ghi, hoàn tác được) | Ghi | Ghi phiếu vào `data/tickets.json`, chống trùng `idempotency_key`; **cấm hoàn tiền** | Không |
| `siro_refund_order` *(Chặng 3)* | **3** (Ghi, không hoàn tác) | Ghi tài chính | Hoàn tiền giả lập qua LangGraph `interrupt()` + Checkpointer | **Bắt buộc** |

---

## 3. Cách cài đặt & chạy

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp -n .env.example .env
# Mở file .env và điền FITAI_API_KEY (không commit .env lên GitHub!)

# Chạy toàn bộ kiểm thử tự động
.venv/bin/pytest -v

# Chạy demo Chặng 1 (Memory xuyên phiên & Ticket)
.venv/bin/python scripts/demo_stage1.py --mock

# Chạy demo Prompt Caching (Keep-Warm 3 pings) & Agent Skill đổi trả
.venv/bin/python scripts/demo_cache_and_skill.py

# Chạy trực tiếp script xác minh đổi trả bằng CLI
.venv/bin/python skills/doi-tra-bao-hanh/scripts/verify_return.py --order DH-2026-009 --target-sku KB-K2PRO
```
