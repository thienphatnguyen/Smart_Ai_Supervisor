# Smart AI Supervisor (GIAMSATHS)

Hệ thống giám sát hành vi học sinh trong lớp học theo thời gian thực sử dụng kiến trúc **Hybrid AI** (Local real-time tracking + Google Gemini 2.5 Flash xác minh ngữ nghĩa).

## Kiến trúc chính

- **Tầng cục bộ thời gian thực (`main.py`, `custom_bytetrack.yaml`)**:
  - `CaptureThread` → `LatestSlot` → `InferThread` (`yolo11s-pose.pt` + ByteTrack + `yolo11s.pt` **Person Fusion**).
  - `PoseBehaviorStateMachine`: Ước lượng góc `Yaw` / `Pitch`, phát hiện điện thoại gần cổ tay và chuyển trạng thái có hysteresis.
  - `FaceThread`: Nhận diện khuôn mặt trên **Head-Crop** cắt từ khung gốc full-res, bỏ phiếu khóa danh tính (`>= 3` lần khớp) và `Re-link` theo IoU.
  - `VideoWidget`: Hiển thị ~30 FPS bằng `QPainter` + `QImage`, làm mượt EMA, hỗ trợ bảng thống kê hiệu năng phím `F3`.
- **Tầng xác minh ngữ nghĩa đám mây (`GeminiBehaviorEngine`, `GeminiAudioEngine`)**:
  - Đánh dấu đối tượng nghi vấn bằng **Set-of-Mark (`#track_id`)** gửi **Gemini 2.5 Flash**.
  - Ghi âm 10s (`16 kHz`) phân tích âm thanh lớp học.
- **Hệ thống Web & CSDL (`index.php`, `api.php`, `db.php`, `config.php`)**:
  - Đồng bộ sự kiện vi phạm kèm ảnh bằng chứng lên PHP REST API & SQLite (`WAL`).

## Cài đặt & Chạy nhanh

1. Tạo môi trường ảo và cài đặt phụ thuộc:
   ```bash
   python3 -m venv venv
   ./venv/bin/python -m pip install -r requirements.txt
   ```
2. Sao chép `key.example` thành `key` và điền Gemini API Key của bạn (hoặc đặt biến môi trường `GEMINI_API_KEY`).
3. Khởi chạy ứng dụng:
   ```bash
   export OPENCV_AVFOUNDATION_SKIP_AUTH=1   # macOS
   ./venv/bin/python main.py
   ```
   Hoặc trên macOS có thể chạy trực tiếp tệp `MoApp.command`.

## Tài liệu nghiên cứu

Xem chi tiết thiết kế kiến trúc, cấu hình và đánh giá trong tệp [Bao_cao_NCKH_Giam_Sat_Hoc_Sinh.pdf](Bao_cao_NCKH_Giam_Sat_Hoc_Sinh.pdf).
