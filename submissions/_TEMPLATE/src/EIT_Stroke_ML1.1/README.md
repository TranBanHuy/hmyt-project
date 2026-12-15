# EIT_Stroke_ML

Phân tích dữ liệu đo trở kháng điện (EIT, Electrical Impedance Tomography) đa tần số để phân biệt ba nhóm: healthy, ischaemia, haemorrhage. Dự án gồm ba phần: **EDA**, **tiền xử lý** và **phân loại ML** (healthy so với stroke, ischaemia so với haemorrhage).

## Dữ liệu

- `data/raw/EITDATA.json`: 34 record của 28 bệnh nhân (10 healthy, 10 ischaemia, 8 haemorrhage). Mỗi record là ma trận 930 kênh × 17 tần số (5 đến 2000 Hz). Hậu tố a/b trong `NameTag` là lần đo lặp của cùng một bệnh nhân.
- `data/raw/EITSETTINGS.json`: tần số, protocol 930 kênh, vị trí 33 điện cực.
- `data/raw/EIT_Patient_Summary.csv`: thời gian từ đột quỵ đến lúc đo, vị trí điện cực tham chiếu, kích thước tổn thương, ghi chú.
- File raw không bị sửa. Mọi file sinh ra nằm ở `data/processed/` và `results/`.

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
```

Lần chạy đầu đọc `EITDATA.json` (21 MB) và tạo cache `data/processed/eit_tensor.npz`. Tham số của pipeline (ngưỡng outlier, ngưỡng missing, số fold, seed) nằm ở ô thứ hai của `02_preprocessing.ipynb`.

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

## Kết quả chính

**EDA và tiền xử lý**

- Missing chỉ xảy ra theo cả kênh (tối đa 4,09% một record) và chỉ ở nhóm bệnh. Không dùng số kênh mất làm đặc trưng.
- Ở mức bệnh nhân, không có tần số nào cho khác biệt có ý nghĩa giữa ba nhóm (Kruskal-Wallis, q FDR = 0,34 ở mọi tần số).
- Phổ 17 tần số gần như một chiều (PC1 = 97% phương sai). Hai record cùng bệnh nhân gần nhau hơn khoảng 2,5 lần so với hai record khác bệnh nhân, nên bắt buộc chia theo bệnh nhân.

**Yếu tố gây nhiễu: điện cực tham chiếu.** 5 bệnh nhân đột quỵ (P01, P03, P04, P05, P06) được đo với tham chiếu lệch trái hoặc phải, không người khoẻ nào. Họ có điện áp trung bình thấp hơn hẳn và chính là các điểm lệch xa trong PCA. Trong nhóm tham chiếu giữa, ba nhóm gần nhau hơn nhiều. Vì vậy đặc trưng dựa vào mức điện áp có thể phân biệt nhờ vị trí tham chiếu.

**Phân loại ML** (mức bệnh nhân, CV 4 fold lặp 10 lần, 5 mô hình nhỏ không DNN × 5 bộ đặc trưng, kiểm định hoán vị max-T)

| Phân tích | Số bệnh nhân | AUC cao nhất | p max-T |
|---|---|---|---|
| A: healthy vs stroke | 28 | 0,72 | 0,17 |
| A, chỉ tham chiếu giữa | 23 | 0,75 | 0,09 |
| B: ischaemia vs haemorrhage | 18 | 0,80 | 0,22 |
| B, chỉ tham chiếu giữa | 13 | 0,84 | 0,28 |

Không phân tích nào đạt ý nghĩa sau khi tính việc chọn cấu hình tốt nhất. MLP một lớp ẩn và ELM không tốt hơn rõ rệt so với hồi quy logistic và random forest. Với 28 bệnh nhân, chưa có bằng chứng thống kê rằng các đặc trưng phổ EIT này phân loại được các nhóm. Gợi ý đáng thử tiếp: đặc trưng đã loại ảnh hưởng của tham chiếu (`chan_c`) cho bài toán A, cần thêm bệnh nhân.


**So với DNN của bài báo** (Wei, Lee, Choi; ischaemia vs haemorrhage, 5 fold theo bệnh nhân)

| | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| DNN bài báo, sau thay thế kênh lân cận | 87,8 ± 11,4 | 83,9 ± 22,1 | 93,3 ± 14,9 |
| DNN bài báo, dữ liệu thô | 79,0 ± 8,6 | 88,6 ± 25,5 | 75,6 ± 17,3 |
| Ours: LR + `refdiff` (18 bệnh nhân) | 58,3 ± 26,5 | 48,0 ± 48,4 | 66,0 ± 36,6 |
| Ours: chọn bằng CV lồng (18 bệnh nhân) | 47,3 ± 26,1 | 50,0 ± 42,4 | 44,0 ± 37,6 |

Lớp đa số chiếm 55,6%. Hai bên khác dữ liệu (frame, cohort), khác cách chọn cấu hình (bài báo không dùng CV lồng) và khác đơn vị đánh giá, nên chênh lệch không chứng minh DNN tốt hơn. Chi tiết ở `04_compare_dnn.ipynb`.

**Chuẩn định và lợi ích lâm sàng** (`05_calibration_dca.ipynb`, hồi quy logistic không trọng số lớp): ở hai cohort đầy đủ, LR + `refdiff` có Brier chuẩn hoá −0,03 đến −0,04, calibration slope 0,17 đến 0,40 (dấu hiệu overfitting) và không có net benefit ở ngưỡng dưới 0,4. `class_weight="balanced"` làm calibration-in-the-large lệch tới 0,6, nên chỉ đọc xác suất từ bản không trọng số.

## Đã bỏ so với bản trước

- 4 notebook cũ (`01_data_exploration`, `02_signal_analysis`, `03_preprocessing_completed`, `03_preprocessing_ori`): nội dung được gộp vào hai notebook mới. `03_preprocessing_ori` trùng với bản completed.
- `eit_channel_features_raw.csv` (10 MB, 15.810 cột) và các file `*_raw.npz`, `patient_level_spectra.csv`, `record_level_spectra.csv`, `signal_quality.csv`: sinh lại được từ notebook, và bảng phẳng 15.810 cột không dùng được trực tiếp cho model.
- Tỉ số giữa các tần số: điện áp trung bình đổi dấu ở tần số cao nên chia không ổn định, thay bằng hiệu.
- SMOTE: mất cân bằng nhẹ (1,25 ở mức bệnh nhân), mỗi fold train chỉ có khoảng 6 bệnh nhân haemorrhage.
- Winsorize mặc định: đã có RobustScaler, giữ lại thành tuỳ chọn.

## Hạn chế

- Thời gian từ đột quỵ đến lúc đo (cột `Stroke to EIT Interval`) chưa được dùng, vì định dạng không đồng nhất ("24 hours", "2-3 days", ">6 day").
- Dữ liệu không có nhãn xuất huyết trong hay ngoài. Bài toán B là ischaemia so với haemorrhage.
- Các cấu hình ML được chọn trước, không tinh chỉnh siêu tham số. Bảng cấu hình tốt nhất là mô tả chọn sau khi xem kết quả, chỉ p max-T mới tính được việc chọn đó.
- Bảng thông tin bệnh nhân (mục 10) lấy từ trường `Comments` bằng từ khoá, chỉ dùng để tham khảo.
- Chia vùng kênh (`region`) theo toạ độ x, y của điện cực đo. File không nêu hướng trục nên chưa gán được trái/phải hay trước/sau.
- Năm kênh nhiễu (231, 263, 295, 562, 566) bị loại theo quy tắc lặp lại ở ≥ 5 record. Chưa xác định được đây là lỗi kỹ thuật hay đặc tính hình học của protocol.
