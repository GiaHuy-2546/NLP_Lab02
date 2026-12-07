"""Tạo toàn bộ bảng (.csv) và biểu đồ (.png) trong báo cáo từ dữ liệu thật ở results/.

Chạy từ thư mục gốc repo:
    python tools/generate_report_assets.py
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
OUTPUT_DIR = ROOT_DIR / "output"

MODELS = [
    ("rapidocr", "RapidOCR (PP-OCRv4)", "OCR", 15.0, "PaddleOCR phát hiện vùng chữ, chỉnh hướng và nhận dạng theo dòng."),
    ("doctr_db_resnet50_crnn", "docTR (DBNet+CRNN)", "OCR", 41.2, "Kết hợp bộ tách vùng văn bản DBNet với bộ đọc chuỗi CRNN chuyên cho tài liệu."),
    ("easyocr", "EasyOCR (CRAFT+CRNN)", "OCR", 22.2, "Phát hiện từng vùng ký tự bằng CRAFT, sau đó giải mã tuần tự theo dòng bằng CRNN."),
    ("qwen2_5_vl_3b", "Qwen2.5-VL-3B", "VLM nhẹ", 3750.0, "Mô hình VLM xử lý ảnh đa độ phân giải, đọc chữ toàn trang theo ngữ cảnh."),
    ("florence2_large", "Florence-2-large", "VLM nhẹ", 776.5, "Mô hình thị giác nhận câu lệnh OCR để sinh chuỗi văn bản toàn trang."),
    ("smolvlm_500m", "SmolVLM-500M", "VLM nhẹ", 507.5, "Mô hình đa phương thức cỡ nhỏ tiết kiệm bộ nhớ, trích xuất chữ thông qua prompt."),
]

QUALITATIVE_IDS = [
    ("Case 1 - Stamp de tieu de", "Through_Stamp__110.tar_1705.08424.gz_On_Complexity_of_Holographic_Flavours_0_ori"),
    ("Case 2 - Danh sach trich dan dai", "Sim__110.tar_1705.08165.gz_main_26_ori"),
    ("Case 3 - Trang do thi khoa hoc", "White_Burnt__1p0pct__102.tar_1408.2856.gz_FRMNRAS_13_ori"),
]


def load_all_results():
    frames = {}
    configs = {}
    for folder, name, _, _, _ in MODELS:
        p_csv = RESULTS_DIR / folder / "per_image_results.csv"
        p_cfg = RESULTS_DIR / folder / "run_config.json"
        df = pd.read_csv(p_csv)
        df = df[df["status"] == "ok"].copy()
        frames[folder] = df
        configs[folder] = json.loads(p_cfg.read_text(encoding="utf-8")) if p_cfg.exists() else {}
    return frames, configs


def export_table1_dataset(ref_df: pd.DataFrame):
    rows = []
    text_df = ref_df[ref_df["category"] == "text"]
    nontext_df = ref_df[ref_df["category"] == "nontext"]

    for occ in ["Through_Dust", "Black_Ink", "White_Burnt", "White_Whitener", "Through_Stamp", "Sim"]:
        t_n = int((text_df["occlusion_type"] == occ).sum())
        nt_n = int((nontext_df["occlusion_type"] == occ).sum())
        rows.append({"dimension": "occlusion_type", "item": occ, "text": t_n, "nontext": nt_n, "total": t_n + nt_n})

    for den in ["0p5pct", "1p0pct", "2p0pct"]:
        t_n = int((text_df["occlusion_density"] == den).sum())
        nt_n = int((nontext_df["occlusion_density"] == den).sum())
        rows.append({"dimension": "occlusion_density", "item": den, "text": t_n, "nontext": nt_n, "total": t_n + nt_n})

    t_na = int((~text_df["occlusion_density"].isin(["0p5pct", "1p0pct", "2p0pct"])).sum())
    nt_na = int((~nontext_df["occlusion_density"].isin(["0p5pct", "1p0pct", "2p0pct"])).sum())
    rows.append({"dimension": "occlusion_density", "item": "N/A", "text": t_na, "nontext": nt_na, "total": t_na + nt_na})

    for stat_name, fn in [
        ("mean", lambda s: round(float(s.mean()), 2)),
        ("median", lambda s: round(float(s.median()), 1)),
        ("std", lambda s: round(float(s.std()), 2)),
        ("min", lambda s: int(s.min())),
        ("max", lambda s: int(s.max())),
    ]:
        rows.append({
            "dimension": "gt_words",
            "item": stat_name,
            "text": fn(text_df["gt_words"]),
            "nontext": fn(nontext_df["gt_words"]),
            "total": fn(ref_df["gt_words"]),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "table1_dataset_stats.csv", index=False)


def export_table2_models(configs: dict):
    rows = []
    for folder, display_name, group, default_params, mechanism in MODELS:
        cfg_params = configs.get(folder, {}).get("approx_params_millions")
        params_m = round(float(cfg_params), 1) if cfg_params is not None else default_params
        rows.append({
            "model": display_name,
            "family": group,
            "params_millions": params_m,
            "mechanism": mechanism,
        })
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "table2_models_overview.csv", index=False)


def export_table3_overall(frames: dict, configs: dict):
    rows = []
    for folder, display_name, group, default_params, _ in MODELS:
        df = frames[folder]
        cfg_params = configs.get(folder, {}).get("approx_params_millions")
        params_m = round(float(cfg_params), 1) if cfg_params is not None else default_params
        rows.append({
            "model": display_name,
            "family": group,
            "params_millions": params_m,
            "n": len(df),
            "cer": round(float(df["cer"].mean()), 4),
            "wer": round(float(df["wer"].mean()), 4),
            "precision": round(float(df["token_precision"].mean()), 4),
            "recall": round(float(df["token_recall"].mean()), 4),
            "token_f1": round(float(df["token_f1"].mean()), 4),
            "latency_s": round(float(df["latency_sec"].mean()), 3),
            "median_cer": round(float(df["cer"].median()), 4),
            "p99_cer": round(float(df["cer"].quantile(0.99)), 4),
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUTPUT_DIR / "table3_overall_results.csv", index=False)
    return df_out


def export_table4_and_fig1(frames: dict):
    rows = []
    for folder, display_name, group, _, _ in MODELS:
        df = frames[folder]
        t = df[df["category"] == "text"]
        nt = df[df["category"] == "nontext"]
        rows.append({
            "model": display_name,
            "short_name": display_name.split(" (")[0].replace("-large", "").replace("-3B", "").replace("-500M", ""),
            "text_cer": round(float(t["cer"].mean()), 4),
            "text_wer": round(float(t["wer"].mean()), 4),
            "text_f1": round(float(t["token_f1"].mean()), 4),
            "nontext_cer": round(float(nt["cer"].mean()), 4),
            "nontext_wer": round(float(nt["wer"].mean()), 4),
            "nontext_f1": round(float(nt["token_f1"].mean()), 4),
        })
    df_t4 = pd.DataFrame(rows)
    df_t4.drop(columns=["short_name"]).to_csv(OUTPUT_DIR / "table4_text_vs_nontext.csv", index=False)

    # Sort bars in the same order as Fig 1 in report.tex
    order = ["RapidOCR", "Qwen2.5-VL", "docTR", "Florence-2", "EasyOCR", "SmolVLM"]
    plot_df = df_t4.set_index("short_name").loc[order].reset_index()

    x = np.arange(len(plot_df))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x - w / 2, plot_df["text_wer"], width=w, color="#2ca02c", label="Vùng văn bản (6,000)")
    ax.bar(x + w / 2, plot_df["nontext_wer"], width=w, color="#ff7f0e", label="Vùng phi văn bản (3,000)")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["short_name"], fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Tỉ lệ lỗi từ (WER ↓)")
    ax.set_title("So sánh WER giữa ảnh Text và Non-text")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig1_text_vs_nontext_wer.png", dpi=180)
    plt.close(fig)


def export_table5_occlusion(frames: dict):
    occ_types = ["Through_Dust", "Black_Ink", "White_Burnt", "White_Whitener", "Through_Stamp", "Sim"]
    densities = ["0p5pct", "1p0pct", "2p0pct"]
    rows = []
    for folder, display_name, _, _, _ in MODELS:
        t = frames[folder][frames[folder]["category"] == "text"]
        row = {"model": display_name}
        for occ in occ_types:
            row[occ] = round(float(t[t["occlusion_type"] == occ]["wer"].mean()), 4)
        for den in densities:
            row[den] = round(float(t[t["occlusion_density"] == den]["wer"].mean()), 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "table5_occlusion_robustness.csv", index=False)


def export_table6_qualitative(frames: dict):
    rows = []
    for case_label, sid in QUALITATIVE_IDS:
        for folder, display_name, _, _, _ in MODELS:
            sub = frames[folder][frames[folder]["sample_id"] == sid]
            if sub.empty:
                continue
            r = sub.iloc[0]
            pred_txt = str(r.get("prediction", "") or "").replace("\n", " ").strip()
            rows.append({
                "case": case_label,
                "sample_id": sid,
                "category": r["category"],
                "occlusion_type": r["occlusion_type"],
                "occlusion_density": r["occlusion_density"] if pd.notna(r["occlusion_density"]) else "N/A",
                "gt_words": int(r["gt_words"]),
                "model": display_name,
                "pred_words": int(r["pred_words"]),
                "cer": round(float(r["cer"]), 4),
                "wer": round(float(r["wer"]), 4),
                "token_f1": round(float(r["token_f1"]), 4),
                "prediction_snippet": pred_txt[:140],
            })
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "table6_qualitative_examples.csv", index=False)


def export_fig2_efficiency(overall_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ocr_df = overall_df[overall_df["family"] == "OCR"]
    vlm_df = overall_df[overall_df["family"] == "VLM nhẹ"]

    ax.scatter(ocr_df["latency_s"], ocr_df["token_f1"], c="#1f77b4", marker="o", s=65, label="Nhóm OCR cổ điển", zorder=3)
    ax.scatter(vlm_df["latency_s"], vlm_df["token_f1"], c="#d62728", marker="s", s=60, label="Nhóm VLM nhẹ", zorder=3)

    offsets = {
        "RapidOCR (PP-OCRv4)": (8, 5, "left", "15.0M"),
        "docTR (DBNet+CRNN)": (8, -9, "left", "41.2M"),
        "EasyOCR (CRAFT+CRNN)": (8, 0, "left", "22.2M"),
        "Florence-2-large": (0, 8, "center", "776.5M"),
        "SmolVLM-500M": (0, 8, "center", "507.5M"),
        "Qwen2.5-VL-3B": (-8, 0, "right", "3.75B"),
    }
    for _, r in overall_df.iterrows():
        dx, dy, ha, p_lbl = offsets[r["model"]]
        short = r["model"].split(" (")[0]
        color = "#1f77b4" if r["family"] == "OCR" else "#d62728"
        ax.annotate(
            f"{short} ({p_lbl})",
            xy=(r["latency_s"], r["token_f1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.5,
            color=color,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.45, 95)
    ax.set_ylim(0.05, 0.88)
    ax.set_xlabel("Thời gian xử lý trung bình mỗi ảnh (giây, thang log)")
    ax.set_ylabel("Token F1 ↑")
    ax.grid(True, which="major", linestyle="--", alpha=0.4)
    # Đặt legend ra phía trên ngoài khung biểu đồ để không che điểm nào
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig2_efficiency_tradeoff.png", dpi=180)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, configs = load_all_results()
    export_table1_dataset(frames["rapidocr"])
    export_table2_models(configs)
    overall_df = export_table3_overall(frames, configs)
    export_table4_and_fig1(frames)
    export_table5_occlusion(frames)
    export_table6_qualitative(frames)
    export_fig2_efficiency(overall_df)
    print(f"Đã xuất toàn bộ bảng và biểu đồ vào: {OUTPUT_DIR}")
    for p in sorted(OUTPUT_DIR.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
