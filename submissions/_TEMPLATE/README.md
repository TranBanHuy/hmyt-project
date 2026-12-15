Tóm tắt bài làm
•	Đề tài: EIT_STROKE (Phân loại đột quỵ thiếu máu cục bộ và xuất huyết não từ tín hiệu chụp cắt lớp trở kháng điện đa tần số bằng học máy)
•	Nhóm: N11
•	Mô hình chính: LR (Logistic Regression), SVM RBF, ELM (kèm đánh giá đối chiếu với Random Forest và MLP 1 lớp ẩn)
•	Kết quả nổi bật:
•	Phân loại Nhóm A (Khỏe mạnh vs. Đột quỵ, n = 28): ROC-AUC cao nhất đạt 0.720 (p max-T = 0.168), tăng lên 0.751 (p max-T = 0.089) khi loại bỏ 5 bệnh nhân bị nhiễu do đặt lệch điện cực tham chiếu (n = 23).
•	Phân loại Nhóm B (Thiếu máu cục bộ vs. Xuất huyết, n = 18): ROC-AUC cao nhất đạt 0.804 (p max-T = 0.218) và 0.838 trên tập bệnh nhân dùng điện cực tham chiếu giữa (n = 13, p max-T = 0.277).
•	Đánh giá Nested CV 5-fold (chuẩn hóa chống rò rỉ dữ liệu mức bệnh nhân): LR + đặc trưng refdiff đạt độ chính xác 58.3 ± 26.5% trên toàn bộ tập B (n = 18) và 78.7 ± 23.4% trên tập tham chiếu giữa (n = 13).
Cấu trúc thư mục
•	report/ — Báo cáo nghiên cứu đầy đủ (định dạng PDF/Word theo chuẩn 2 cột IEEE)
•	src/ — Mã nguồn xử lý dữ liệu, trích xuất đặc trưng (src/*.py) và 5 notebook thực nghiệm (01_eda.ipynb đến 05_calibration_dca.ipynb)
•	slides/ — Slide thuyết trình báo cáo kết quả
•	data/ — Dữ liệu thô (data/raw/) và dữ liệu đã làm sạch, chia fold (data/processed/eit_clean.npz, cv_folds.csv)
•	results/ — Các bảng số liệu và biểu đồ đầu ra
Cách chạy lại (reproducibility)
1.	Tải dữ liệu (Dataset):
•	Sử dụng bộ dữ liệu công khai của Goren et al. (2018) ("Multi-frequency electrical impedance tomography and neuroimaging data in stroke patients", Scientific Data, DOI: 10.1038/sdata.2018.112).
•	Đặt 3 tệp dữ liệu gốc (EITDATA.json, EITSETTINGS.json, EIT_Patient_Summary.csv) vào thư mục data/raw/.
2.	Cài đặt môi trường và thư viện:
•	Sử dụng Python 3.9+ (khuyến nghị tạo môi trường ảo venv).
•	Cài đặt các thư viện khoa học dữ liệu và học máy tiêu chuẩn:
pip install numpy pandas scipy scikit-learn matplotlib seaborn jupyter
3.	Thứ tự chạy mã nguồn (Seed cố định = 42):
•	01_eda.ipynb: Phân tích khám phá dữ liệu, kiểm định phi tham số và phát hiện nhiễu vị trí điện cực tham chiếu.
•	02_preprocessing_features.ipynb: Lọc kênh lỗi/nhiễu lặp lại, tạo dữ liệu sạch (data/processed/eit_clean.npz), chia fold phân tầng theo bệnh nhân (cv_folds.csv) và trích xuất 5 bộ đặc trưng (spectrum, refdiff, region, region_c, chan_c).
•	03_grid_evaluation_maxT.ipynb: Chạy đánh giá chéo 4-fold lặp lại 10 lần trên 25 cấu hình mô hình × đặc trưng và kiểm định hoán vị max-T (100 lần lặp).
•	04_nested_cv.ipynb: Chạy Nested Cross-Validation 5-fold để đối chiếu với các nghiên cứu trước đó.
•	05_calibration_dca.ipynb: Đánh giá hiệu chuẩn xác suất (Brier score, Calibration slope) và phân tích đường cong quyết định lâm sàng (DCA).
