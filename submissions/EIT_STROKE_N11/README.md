# Tóm tắt bài làm

- **Đề tài:** Based Classification Ischaemic stroke and haemorrhagic stroke from Multi-frequency electrical impedance tomography
- **Nhóm:** N11
- **Mô hình chính:** SVM, Random Forrest
- **Kết quả nổi bật:** ROC-AUCs of 0.720 for stroke detection (n = 28) and 0.804 for ischaemia versus haemorrhage discrimination (n = 18)

## Cấu trúc thư mục

- `report/` — báo cáo (PDF hoặc Markdown)
- `src/` — mã nguồn (notebook/script)
- `slides/` — slide thuyết trình (nếu có)

## Cách chạy lại (reproducibility)

(Điền các bước để giảng viên/TA chạy lại được kết quả — thư viện cần cài,
lệnh chạy, dataset lấy ở đâu.)
numpy
pandas
scipy
scikit-learn
statsmodels
scikit-posthocs
matplotlib
seaborn
jupyter
nbconvert
ipykernel
## Chạy lại

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_preprocessing.ipynb
cd ..
python src/run_ml.py          # khoảng 45 phút trên 1 CPU, ngắt được và chạy tiếp
python src/run_nested.py     # khoảng 5 phút
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 03_ml.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_compare_dnn.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_calibration_dca.ipynb
## Dùng pipeline khi huấn luyện

```python
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from eit_preprocessing import EITFeatureBuilder

d = np.load("data/processed/eit_clean.npz", allow_pickle=True)
folds = pd.read_csv("data/processed/cv_folds.csv")
pipe = make_pipeline(
    EITFeatureBuilder("spectrum", channel_mask=d["keep_channel"], freq=d["frequencies"]),
    LogisticRegression(class_weight="balanced"),
)
test = folds["fold_seed0"] == 0
pipe.fit(d["X_clean"][~test], d["y"][~test])
```

`EITFeatureBuilder` học median để điền, scaler (và ngưỡng winsorize nếu bật) chỉ từ dữ liệu `fit`, nên đặt nó trong pipeline là đủ để không rò rỉ từ test. Khi đánh giá, gộp xác suất của các record cùng bệnh nhân rồi tính metric ở mức bệnh nhân.
## Cấu trúc

```
data/raw/                 dữ liệu gốc
data/processed/
  eit_clean.npz           tensor đã làm sạch (NaN = kênh bị loại), mask outlier, mask kênh giữ lại
  eit_metadata_qc.csv     metadata từng record kèm missing %, số outlier
  cv_folds.csv            fold theo bệnh nhân, 5 seed × 4 fold
notebooks/
  01_eda.ipynb            EDA, đã chạy
  02_preprocessing.ipynb  tiền xử lý, đã chạy
  03_ml.ipynb             tổng hợp kết quả ML (đọc results/ml/), đã chạy
  04_compare_dnn.ipynb    mô hình cuối cùng (CV lồng 5 fold) và so sánh với DNN của bài báo, đã chạy
  05_calibration_dca.ipynb calibration, Brier và decision curve cho mô hình LR, đã chạy
src/
  eit_utils.py            đọc dữ liệu, gộp bệnh nhân, đường dẫn, màu
  eit_preprocessing.py    outlier, vùng kênh, EITFeatureBuilder, chia fold
  eit_ml.py               đặc trưng mức bệnh nhân, mô hình nhỏ (MLP 1 lớp ẩn, ELM, ...), CV, hoán vị
  run_ml.py               chạy thí nghiệm ML, lưu vào results/ml/ (có thể ngắt và chạy tiếp)
  run_nested.py           CV lồng 5 fold theo giao thức của bài báo (khoảng 5 phút)
  eit_eval.py             calibration slope, CITL, Brier, net benefit
results/figures/          hình xuất từ notebook
results/ml/               kết quả thô của thí nghiệm ML (lưới AUC, dự đoán out-of-fold, phân bố hoán vị)
results/tables/           bảng xuất từ notebook (thống kê mô tả, Kruskal-Wallis, Dunn, ...)
```

