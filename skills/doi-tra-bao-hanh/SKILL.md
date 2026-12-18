---
name: doi-tra-bao-hanh
description: >
  Xử lý yêu cầu đổi hàng, trả hàng hoặc bảo hành lỗi kỹ thuật cho đơn hàng đã giao tại SiroTech.
  Dùng khi khách yêu cầu đổi mẫu, trả hàng, báo lỗi phần cứng/kỹ thuật hoặc hỏi điều kiện đổi trả của một đơn cụ thể.
  KHÔNG dùng khi khách chỉ tra tiến độ giao hàng đơn thuần, hỏi tồn kho mua mới, hoặc hỏi giờ mở cửa/phí ship chung.
allowed-tools: siro_lookup_order, siro_lookup_inventory, siro_create_ticket, siro_load_skill, siro_run_return_verifier
---

# Quy trình xử lý Đổi trả & Bảo hành SiroTech

## Workflow (6 bước bắt buộc)
1. **Xác nhận đủ thông tin đầu vào:** Cần có mã đơn hàng (`DH-YYYY-NNN`), lý do cụ thể (lỗi kỹ thuật hay đổi theo nhu cầu), và mẫu muốn đổi sang (nếu đổi mẫu). Nếu thiếu mã đơn hoặc lý do, hỏi lại khách — **không tự tạo ticket**.
2. **Tra cứu đơn hàng thật:** Gọi `siro_lookup_order` để lấy trạng thái (`status`), ngày giao (`delivered_at`) và danh sách SKU của đơn.
3. **Nạp quy định chi tiết khi cần:** Gọi `siro_load_skill("doi-tra-bao-hanh", "references/return-policy.md")` để áp đúng điều kiện 7 ngày / 15 ngày, phí mở hộp 5% và ngoại lệ hàng xả kho (`is_clearance`).
4. **Tính toán & kiểm điều kiện bằng script xác định:** Gọi `siro_run_return_verifier(order_id=..., is_defect=..., target_sku=...)`. **Tuyệt đối không tự tính nhẩm** số ngày, phí mở hộp 5% hay tiền chênh lệch!
   - Nếu script trả `eligible = false` → dừng, giải thích rõ lý do cho khách và **không tạo ticket**.
   - Nếu khách đòi hoàn tiền trực tiếp → **không gọi `siro_create_ticket` với `refund`**; báo cần chuyển quy trình quản lý duyệt hoàn tiền (mức 3).
5. **Tạo phiếu hỗ trợ chống trùng:** Khi `eligible = true`, gọi `siro_create_ticket` với `issue_type` là `"doi_tra"` hoặc `"bao_hanh"` và `idempotency_key` cố định dạng `req-<order_id>-<issue_type>`.
6. **Verification bắt buộc trước khi báo xong:** Gọi lại `siro_run_return_verifier(..., check_ticket=True)` để xác minh `data/tickets.json` có **đúng 1 phiếu hợp lệ** cho đơn hàng. **Chỉ thông báo "Đã tiếp nhận yêu cầu" khi bước này trả về `verdict = "PASSED"`.** Tham khảo bố cục trả lời trong `references/response-template.md`.
