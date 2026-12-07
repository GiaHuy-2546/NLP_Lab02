# Thư mục `results/`

Chứa toàn bộ kết quả thực nghiệm của 6 mô hình trên 9,000 ảnh kiểm thử OPRB (đều đủ 9,000 ảnh hợp lệ, `status = ok`).

## Cấu trúc thư mục
- Các thư mục con theo từng mô hình (đều có cấu trúc 7 file giống nhau):
  - `rapidocr/`: RapidOCR (`PP-OCRv4`)
  - `doctr_db_resnet50_crnn/`: docTR (`db_resnet50` + `crnn_vgg16_bn`)
  - `easyocr/`: EasyOCR (`CRAFT` + `english_g2`)
  - `qwen2_5_vl_3b/`: Qwen2.5-VL-3B-Instruct
  - `smolvlm_500m/`: SmolVLM-500M-Instruct
  - `florence2_large/`: Florence-2-large (`<OCR>`)
- File tổng hợp chung dùng cho báo cáo (được xuất từ dữ liệu thật của 6 mô hình):
  - `report_metrics_summary.json`
  - `report_metrics_summary.txt`

## Ý nghĩa 7 file trong mỗi thư mục mô hình
- `per_image_results.csv`: Kết quả chi tiết từng ảnh (9,000 dòng), đã gộp và lọc trùng `sample_id`.
- `part_0000_9000.csv`: Dữ liệu thô đầy đủ từ 0 đến 9,000 ảnh (khớp với `per_image_results.csv`, dùng tương thích nếu chạy lại bước gộp trong notebook).
- `summary_by_category.csv`: Trung bình các chỉ số tách theo `text` (6,000 ảnh) và `nontext` (3,000 ảnh).
- `summary_by_occlusion_type.csv`: Trung bình các chỉ số theo 6 kiểu che khuất (`Through_Dust`, `Black_Ink`, `White_Burnt`, `White_Whitener`, `Through_Stamp`, `Sim`).
- `summary_by_density.csv`: Trung bình các chỉ số theo mức mật độ che khuất (`0p5pct`, `1p0pct`, `2p0pct` và nhóm không áp dụng mật độ).
- `evaluation_plots.png`: Biểu đồ CER/WER nhanh sinh ra ở cuối notebook.
- `run_config.json`: Cấu hình chạy (GPU, batch size, số tham số) và các chỉ số tổng hợp chính.

## Các cột chính trong `per_image_results.csv`
- `category`: `text` hoặc `nontext`.
- `sample_id`: Mã định danh ảnh (tên file gốc không phần mở rộng).
- `occlusion_type`: 1 trong 6 dạng che khuất (`Through_Dust`, `Black_Ink`, `White_Burnt`, `White_Whitener`, `Through_Stamp`, `Sim`).
- `occlusion_density`: `0p5pct` (0.5%), `1p0pct` (1.0%), `2p0pct` (2.0%) hoặc trống (`N/A`) với `Through_Stamp` và `Sim`.
- `ground_truth`, `prediction`: Văn bản chuẩn và văn bản mô hình đọc được.
- `cer`, `wer`: Tỉ lệ lỗi ký tự và tỉ lệ lỗi từ (`jiwer`).
- `token_precision`, `token_recall`, `token_f1`: Độ chính xác, độ phủ và Token F1 (bag-of-words không xét thứ tự).
- `gt_words`, `pred_words`: Số từ sau chuẩn hóa ở văn bản chuẩn và dự đoán.
- `latency_sec`: Thời gian xử lý trung bình cho 1 ảnh (giây).
- `status`: Trạng thái (`ok` hoặc `error`).
