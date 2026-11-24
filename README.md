# NLP Lab 02 - OPRB Document OCR Benchmark

Đánh giá hiệu năng và tính bền vững của các mô hình Vision-Language Models (VLM) và Optical Character Recognition (OCR) trên tập dữ liệu ảnh tài liệu bị che khuất **OPRB (Occluded Pages Restoration Benchmark)**.

## Cấu trúc thư mục:
- `LabOCR.pdf`: Đặc tả chi tiết đề bài và yêu cầu nộp báo cáo.
- `OPRB_Qwen2_5_VL_3B_Sample_Evaluation.ipynb`: Notebook đánh giá tập mẫu (50 ảnh) hỗ trợ **Dual GPU (T4x2)** trên Kaggle và **tự động đồng bộ kết quả (Resume & Push)** lên GitHub.
- `OPRB_Qwen2_5_VL_3B_Test_Evaluation.ipynb`: Notebook gốc cho việc đánh giá toàn diện.
- `results/`: Thư mục chứa kết quả thực nghiệm tự động đẩy từ Kaggle/Colab về (`per_image_results.csv`, `summary_by_category.csv`, plots, ...).

## Cách chạy trên Kaggle với Dual T4 (T4x2):
1. Tải file `OPRB_Qwen2_5_VL_3B_Sample_Evaluation.ipynb` lên Kaggle.
2. Tại menu bên phải (Settings):
   - **Accelerator**: Chọn `GPU T4 x2`.
   - **Internet**: Chọn `On`.
3. Trong mục **Add-ons -> Secrets**, tạo một secret tên `GITHUB_TOKEN` chứa GitHub Personal Access Token (với quyền `repo`), hoặc điền trực tiếp vào biến `GITHUB_TOKEN` trong Cell số 3.
4. Bấm **Run All** hoặc **Save Version (Save & Run All)**. Kết quả sẽ được tự động push về thư mục `results/` trên repo này!
