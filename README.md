# DSKT Entrance Test — Khung code phân tích & mô hình hóa

Khung code Python chạy theo từng bước (từ Bước 1 đến Bước 4) bám sát đề bài trong `D:\DSKT\guide.md`. Mỗi file có đánh dấu `# %%` nên bạn có thể chạy trực tiếp bằng `python` **hoặc** mở dạng interactive cells trong VS Code / Jupyter.

## Cấu trúc thư mục

```text
dskt_entrance_test/
├── requirements.txt
├── README.md
├── src/
│   ├── config.py             # Đường dẫn dữ liệu, seed, nhóm cột, cột cần loại (chống leakage)
│   ├── utils.py              # Hàm đọc/lưu, chia tập train/val/test cố định theo SYNTH_ID
│   ├── 01_eda.py             # Bước 1: Tổng quan 7 file, trùng ID, tạo split, EDA bảng 01
│   ├── 02_missing_noise.py   # Bước 2: Đối chiếu 04 vs 05, phân tích thiếu & kiểm tra nhiễu
│   ├── modeling_common.py    # Hàm dùng chung cho Bước 3 (split, tiền xử lý, đánh giá)
│   ├── 03a_baseline.py       # Bước 3a: Baseline (Dummy_MostFrequent)
│   ├── 03b_logistic_regression.py # Bước 3b: Logistic Regression
│   ├── 03c_random_forest.py  # Bước 3c: Random Forest
│   ├── 03d_gaussian_nb.py    # Bước 3d: Gaussian Naive Bayes
│   ├── 03e_evaluate.py       # Bước 3e: Tổng hợp so sánh, biểu đồ & phân tích lỗi
│   ├── 03_modeling.py        # Chạy gộp lần lượt 03a -> 03e
│   ├── 04_experiments.py     # Bước 4: 3 thí nghiệm đối chứng tự chọn (A/B/C)
│   └── run_all.py            # Chạy toàn bộ pipeline 01 -> 04
├── report/                   # Báo cáo chuẩn paper (main.tex, main.html, main.pdf)
└── outputs/                  # Tự động tạo khi chạy
    ├── environment_info.json # Phiên bản Python, thư viện, seed, data_dir
    ├── splits/               # Danh sách SYNTH_ID cho train/val/test (tái lập 100%)
    ├── tables/               # Các bảng CSV (gồm cả tables/models/ cho từng model)
    └── figures/              # Biểu đồ PNG (300 dpi)
```

## Cài đặt & chạy

### 1. Tải mã nguồn về máy
```bash
git clone <link-github-cua-ban>
cd dskt_entrance_test
```

### 2. Tạo và kích hoạt môi trường ảo (`.venv`)

**Trên Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Trên macOS / Linux (hoặc Git Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```
*(Nếu thành công, đầu dòng lệnh trong Terminal sẽ hiện chữ `(.venv)`).*

### 3. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 4. Dữ liệu
Dữ liệu đã được tích hợp sẵn trong thư mục `data/` của repository, bạn không cần tải hay cài đặt thêm.

*(Tùy chọn)* Nếu bạn muốn trỏ code sang một thư mục dữ liệu khác ở trên máy, hãy chạy thêm lệnh sau trước khi chạy code:
* **Windows (PowerShell):**
  ```powershell
  $env:DSKT_DATA_DIR = "D:\duong-dan-den-data"

### 5. Chạy dự án
Chạy lần lượt từng bước (hoặc chạy từng model riêng ở Bước 3: `03a` -> `03e`):
```bash
python src/01_eda.py
python src/02_missing_noise.py
python src/03_modeling.py
python src/04_experiments.py
```

Hoặc chạy toàn bộ pipeline từ đầu đến cuối bằng 1 lệnh:
```bash
python src/run_all.py
```

## Cách tận dụng output để viết báo cáo (6–8 trang)

1. **Bước 1 (`01_eda.py`):**
   - Dùng `outputs/tables/01_dataset_overview.csv` và `01_id_overlap_matrix.csv` cho phần tổng quan.
   - Dùng `01_column_inventory.csv` làm nền để hỏi LLM lập từ điển dữ liệu, sau đó kiểm chứng bằng dữ liệu thật (đặc biệt nhớ lưu lại **ít nhất 1 ví dụ bạn đã kiểm tra/sửa câu trả lời của LLM** cho phụ lục!).
   - Chọn 2–3 phát hiện rõ nhất từ `01_dev_summary_by_dx.csv` và các biểu đồ trong `outputs/figures/01_*.png`.
2. **Bước 2 (`02_missing_noise.py`):**
   - Dùng `02_missing_04_vs_05_vs_06.csv`, `02_missing_by_dx_dev.csv`, `02_dx_vs_dx_ad_cn_crosstab.csv` và biểu đồ đồng thiếu.
   - Dùng `02_consistency_checks.csv`, `02_domain_range_checks_04.csv` và `02_iqr_outliers_01.csv` để báo cáo các phép kiểm tra nhiễu/bất nhất.
3. **Bước 3 (`03a`–`03e` / `03_modeling.py`):**
   - Dùng `03_validation_tuning.csv`, `03_test_metrics.csv`, ma trận nhầm lẫn và `03_error_analysis_summary.csv`.
   - Đừng quên nêu rõ cỡ mẫu `n` khi diễn giải nhóm dự đoán đúng vs sai và phân biệt *quan sát* với *giả thuyết*.
4. **Bước 4 (`04_experiments.py`):**
   - Chọn **1 thí nghiệm chính** (A: MRI gốc vs `*_ICV_ratio` vs nhân khẩu học; B: ảnh hưởng thiếu dữ liệu `04` vs `05` và cách điền thiếu; hoặc C: tổng quát hóa sang bệnh viện ngoài `06`) để phân tích sâu, rồi chốt **1 hướng nghiên cứu ưu tiên**.

## Ghi chú tái lập trước khi nộp

- Ghi rõ `SEED = 42`, file `outputs/splits/splits_by_synth_id.csv`, và file `outputs/environment_info.json` (phiên bản thư viện).
- Không dùng `DX_AD_CN`, `MMSE`, `SYNTH_ID`, `SYNTH_COHORT` làm đặc trưng đầu vào cho bài phân loại `DX`.
- Kiểm tra lại rằng mọi bước điền thiếu / chuẩn hóa đều chỉ fit trên tập `train`.
