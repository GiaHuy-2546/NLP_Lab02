# NLP Lab 02 - OPRB Document OCR Benchmark

Đánh giá hiệu năng và tính bền vững của các mô hình Vision-Language Models (VLM) và Optical Character Recognition (OCR) trên tập dữ liệu ảnh tài liệu bị che khuất **OPRB (Occluded Pages Restoration Benchmark)**.

## Cấu trúc thư mục
- `LabOCR.pdf`: Đặc tả chi tiết đề bài và yêu cầu nộp báo cáo.
- `OPRB_Qwen2_5_VL_3B_DualAcc_12h.ipynb`: **Notebook chính (Production)** cho **Model #1 (VLM: Qwen2.5-VL-3B-Instruct)** — chạy ở chế độ `Native FP16 + batch=2 + AntiLoop + Time-Guard 11.2h`, hỗ trợ chia khoảng `START_IDX..END_IDX` để **2 tài khoản Kaggle chạy song song trong 1 phiên 12h** và tự động đồng bộ/gộp kết quả qua GitHub.
- `OPRB_DocTR_Evaluation.ipynb`: **Model #2 (OCR Model: docTR `db_resnet50` + `crnn_vgg16_bn`)** — pipeline thuần PyTorch đồng nhất 100% tập ảnh, metric và cơ chế GitHub sync (`results/doctr_db_resnet50_crnn/`), chạy trọn bộ 9.000 ảnh trong ~1–2 giờ trên `T4 x2`.
- `OPRB_EasyOCR_Evaluation.ipynb`: **Model #3 (OCR Model: EasyOCR `CRAFT` + `english_g2`)** — chạy song song 2 tiến trình GPU độc lập (`CUDA_VISIBLE_DEVICES=0/1`) tránh lỗi DataParallel, lưu kết quả vào `results/easyocr/`.
- `OPRB_RapidOCR_Evaluation.ipynb`: **Model #4 (OCR Model: RapidOCR `PP-OCRv4`)** — chạy bằng PyTorch backend (`EngineType.TORCH`) trên cả 2 GPU T4 tránh lỗi CUDA 13, lưu kết quả vào `results/rapidocr/`.
- `OPRB_SmolVLM_500M_Evaluation.ipynb`: **Model #5 (Lightweight VLM: `HuggingFaceTB/SmolVLM-500M-Instruct`)** — chạy Native FP16, `batch=4/GPU`, AntiLoop + Time-Guard 11.2h, lưu kết quả vào `results/smolvlm_500m/`.
- `OPRB_Florence2_Large_Evaluation.ipynb`: **Model #6 (Lightweight VLM: `florence-community/Florence-2-large`)** — chạy Native FP16 với task prompt `<OCR>`, `batch=4/GPU`, lưu kết quả vào `results/florence2_large/`.
- `OPRB_Qwen2_5_VL_3B_Fast_Evaluation.ipynb`: Notebook bản thử nghiệm tối ưu FP16 + stratified sharding.
- `OPRB_Qwen2_5_VL_3B_Sample_Evaluation.ipynb`: Notebook bản thử nghiệm 4-bit NF4 ban đầu.
- `OPRB_Qwen2_5_VL_3B_Test_Evaluation.ipynb`: Notebook tham khảo gốc của môn học.
- `results/`: Thư mục lưu kết quả thực nghiệm (`results/qwen2_5_vl_3b/part_*.csv` và file tổng hợp).

## Hướng dẫn chạy 2 Tài khoản Kaggle song song trong 1 phiên 12h
1. Upload file `OPRB_Qwen2_5_VL_3B_DualAcc_12h.ipynb` lên cả 2 tài khoản Kaggle.
2. Cấu hình Kaggle trên cả 2 acc:
   - **Accelerator**: `GPU T4 x2`
   - **Internet**: `On`
   - **Add-ons → Secrets**: Tạo secret `GITHUB_TOKEN` (PAT có quyền `repo`).
3. Tại **Cell 3** của từng tài khoản, chỉ cần đặt khoảng ảnh không trùng nhau:
   - **Acc 1 (chạy từ đầu):** `START_IDX = 0`, `END_IDX = 1800` *(hoặc `0 .. 2000`)*
   - **Acc 2 (chạy khoảng tiếp theo):** `START_IDX = 1800`, `END_IDX = 3600` *(hoặc `2000 .. 4000`)*
4. Bấm **Save Version → Save & Run All (Commit)** đồng thời trên cả 2 tài khoản!
   - Cứ mỗi 100 ảnh, mỗi acc tự push file riêng (`part_0000_1800.csv` và `part_1800_3600.csv`) lên GitHub.
   - Cell 10 & 11 tự động gộp toàn bộ các file `part_*.csv` thành bộ kết quả tổng hợp và biểu đồ.
