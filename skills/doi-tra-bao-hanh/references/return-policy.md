# Quy tắc nghiệp vụ Đổi trả & Bảo hành SiroTech (Reference)

## 1. Hạn mức thời gian (tính từ `delivered_at`)
- **Đổi trả theo nhu cầu cá nhân (`is_defect = false`):** Tối đa **7 ngày** kể từ ngày giao thành công.
- **Bảo hành 1 đổi 1 lỗi nhà sản xuất (`is_defect = true`):** Tối đa **15 ngày** kể từ ngày giao thành công (sau 15 ngày chuyển bảo hành sửa chữa chính hãng trong thời hạn bảo hành SKU).

## 2. Quy tắc tính phí (luôn do `verify_return.py` tính)
- **Lỗi nhà sản xuất (`is_defect = true`):** Phí mở hộp **0%** (0đ).
- **Không lỗi / đổi trả theo nhu cầu (`is_defect = false`):** Phí mở hộp **5%** trên `total_vnd` của đơn hàng.
- **Đổi sang mẫu khác (`target_sku`):** Kiểm tra `target_sku` còn tồn kho (`stock_qty > 0`).
  - `price_diff_vnd = max(0, target_price - original_price)`
  - `customer_pays_vnd = restocking_fee_vnd + price_diff_vnd`

## 3. Các trường hợp từ chối tạo phiếu đổi trả
1. Đơn chưa giao xong (`pending`, `processing`, `in_transit`) hoặc đã đóng (`cancelled`, `returned`).
2. Hàng trưng bày xả kho (`is_clearance = true`, ví dụ `CHG-GAN100-DEMO`) yêu cầu đổi trả theo nhu cầu (chỉ hỗ trợ bảo hành nếu có lỗi kỹ thuật).
3. Quá hạn 7 ngày (với đổi trả theo nhu cầu) hoặc quá hạn 15 ngày (với 1 đổi 1 lỗi NSX).
4. Khách yêu cầu hoàn tiền trực tiếp: không tự hoàn qua `siro_create_ticket`, phải chuyển luồng duyệt hoàn tiền (mức tác dụng phụ 3).
