# NLP Lab 02 - OPRB Document OCR Benchmark

Đánh giá 6 mô hình OCR và Vision-Language Model nhẹ (dạng pretrained) trên 9,000 ảnh của bộ dữ liệu OPRB.

## Cấu trúc thư mục
- `LabOCR.pdf`: Đề bài và yêu cầu báo cáo.
- `report.tex`: Báo cáo LaTeX (bản nguồn cho Overleaf).
- `notebooks/`: 6 notebook chạy đánh giá trên Kaggle (`GPU T4 x2`, đồng bộ GitHub qua secret `GITHUB_TOKEN`):
  - `OPRB_RapidOCR_Evaluation.ipynb`: RapidOCR (`PP-OCRv4`, PyTorch backend).
  - `OPRB_DocTR_Evaluation.ipynb`: docTR (`db_resnet50` + `crnn_vgg16_bn`).
  - `OPRB_EasyOCR_Evaluation.ipynb`: EasyOCR (`CRAFT` + `english_g2`, 2 subprocess theo GPU).
  - `OPRB_Qwen2_5_VL_3B_DualAcc_12h.ipynb`: Qwen2.5-VL-3B-Instruct (FP16, chia khoảng `START_IDX..END_IDX`).
  - `OPRB_SmolVLM_500M_Evaluation.ipynb`: SmolVLM-500M-Instruct (FP16).
  - `OPRB_Florence2_Large_Evaluation.ipynb`: Florence-2-large (FP16, prompt `<OCR>`).
- `results/`: Kết quả thực nghiệm trên 9,000 ảnh cho cả 6 mô hình (xem thêm `results/README.md`).
- `tools/`: Script tổng hợp dữ liệu thật và vẽ bảng/biểu đồ cho báo cáo (`python tools/generate_report_assets.py`).
- `output/`: Chứa các bảng `.csv` và biểu đồ `.png` xuất ra từ `tools/generate_report_assets.py`.
