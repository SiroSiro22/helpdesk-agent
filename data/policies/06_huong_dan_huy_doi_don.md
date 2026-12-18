# Hướng dẫn Huỷ đơn & Đổi thông tin giao hàng SiroTech (doc_id: pol_cancel_modify)

## 1. Điều kiện huỷ đơn hàng
- Đơn hàng ở trạng thái **`pending` (Chờ xác nhận)** hoặc **`processing` (Đang đóng gói tại kho)**: có thể tạo yêu cầu huỷ đơn hoặc đổi địa chỉ/SĐT nhận hàng trực tiếp.
- Đơn hàng đã chuyển sang trạng thái **`in_transit` (Đang giao hàng)**: không thể huỷ tức thì trên hệ thống; nhân viên hỗ trợ cần tạo phiếu điều phối (`order_cancel_modify`) để liên hệ đơn vị vận chuyển hoàn hàng.
- Đơn hàng đã **`delivered` (Đã giao thành công)**: không thể huỷ đơn, khách vui lòng chuyển sang quy trình **Đổi trả** trong vòng 7 ngày.

## 2. Đổi địa chỉ hoặc số điện thoại nhận hàng
- Nếu đơn chưa bàn giao đơn vị vận chuyển (`pending`), việc đổi địa chỉ được thực hiện miễn phí trong vòng 2 giờ làm việc.
- Nếu đổi sang khu vực khác tỉnh thành, phí vận chuyển và ngày giao dự kiến có thể thay đổi tương ứng.
