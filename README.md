# SiroTech Helpdesk Agent — Đồ Án 1 Tuần (Agentic Engineering, HCMUS CNTN)

Hệ thống **Helpdesk Agent** cho doanh nghiệp hư cấu **SiroTech** (cửa hàng bán thiết bị công nghệ: bàn phím cơ, chuột, tai nghe, màn hình, SSD, phụ kiện). Toàn bộ dữ liệu đơn hàng, sản phẩm, khách hàng và tài liệu chính sách đều **100% hư cấu**.

---

## 1. Kiến trúc hệ thống (Agent = Model + Harness)

```mermaid
flowchart LR
    U["Khách hàng"] --> C["#1 Intent Classifier (Pydantic + Retry <= 2)"]
    C --> M["#3 Persistent Memory (source, date, superseded)"]
    M --> L["#2 Agent Loop (Step/Tool Budget + LoopDetector)"]
    L --> T["#4 Tools (4-part Contract + idempotency_key + ok/error/hint)"]
    T --> TR["Trace JSONL (runs/)"]
```

- **Chặng 1 (Đã hoàn thành):** Dữ liệu giả lập chuẩn đề (22 đơn, 12 sản phẩm, 7 tài liệu chính sách/FAQ), Tính năng `#1` (Pydantic Intent + Retry ≤ 2), `#2` (Tra đơn/tồn kho + LoopDetector + Budget), `#3` (Hội thoại nhiều lượt + Persistent Memory có `source`, `date`, `superseded`), `#4` (Tool ghi `siro_create_ticket` chống trùng + lỗi `{"ok", "error", "hint"}`).
- **Các chặng tiếp theo:** Chặng 2 (`#5` Skill đổi trả & `#6` RAG `[doc#n]` + Golden set 8 câu), Chặng 3 (`#7` LangGraph `interrupt()` Approval Gate & `#8` Chặn Injection + Audit Log), Chặng 4 (`#9` FastMCP Server, `#10` Reviewer/Handoff & Eval 10 case $k \ge 3$).

---

## 2. Bảng phân quyền Tool (Least Privilege — Mức tác dụng phụ 0 → 3)

| Tool | Mức tác dụng phụ | Quyền | Phạm vi | Cần duyệt? |
|---|---|---|---|---|
| `siro_lookup_order` | **0** (Chỉ đọc, cục bộ) | Đọc | Chỉ đơn khớp `order_id` hoặc `phone` trong `data/orders.json` | Không |
| `siro_lookup_inventory` | **0** (Chỉ đọc, cục bộ) | Đọc | Đọc danh mục `data/inventory.json` (tối đa 10 mục/lần) | Không |
| `siro_create_ticket` | **2** (Ghi, hoàn tác được) | Ghi | Ghi phiếu vào `data/tickets.json`, chống trùng `idempotency_key`; **cấm hoàn tiền** | Không |
| `siro_refund_order` *(Chặng 3)* | **3** (Ghi, không hoàn tác) | Ghi tài chính | Hoàn tiền giả lập qua LangGraph `interrupt()` + Checkpointer | **Bắt buộc** |

---

## 3. Dữ liệu giả lập (`data/`)

- `data/orders.json`: **22 đơn hàng hư cấu** (`DH-2026-001` → `DH-2026-022`), đủ trạng thái `pending`, `processing`, `in_transit`, `delivered`, `cancelled`, `returned`.
- `data/inventory.json`: **12 sản phẩm hư cấu** (`KB-K2PRO` → `CHG-GAN100-DEMO`), đủ trạng thái `in_stock`, `low_stock`, `out_of_stock` và hàng `is_clearance`.
- `data/policies/`: **7 tài liệu chính sách & FAQ Markdown** độc lập dùng cho RAG (tách riêng khỏi đơn hàng/tồn kho).
- `data/tickets.json` & `data/memory.json`: Lưu phiếu hỗ trợ và Persistent Memory.

---

## 4. Cách cài đặt & chạy

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp -n .env.example .env
# Mở file .env và điền FITAI_API_KEY (không commit .env lên GitHub!)

# Chạy toàn bộ kiểm thử tự động
.venv/bin/pytest -q

# Chạy demo Chặng 1 (chế độ mock không cần API key)
.venv/bin/python scripts/demo_stage1.py --mock

# Chạy demo Chặng 1 gọi LLM thật (cần điền .env)
.venv/bin/python scripts/demo_stage1.py
```

---

## 5. Giới hạn đã biết (hiện tại ở Chặng 1)
- Chưa nối RAG trích dẫn `[doc#n]` cho câu hỏi chính sách (sẽ triển khai ở Chặng 2).
- Chưa nối LangGraph `interrupt()` duyệt hoàn tiền và MCP Server (sẽ triển khai ở Chặng 3–4).
