"""Tiền xử lý EIT: outlier, chọn kênh, đặc trưng, bộ biến đổi an toàn với leakage."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler

Z_THRESHOLD = 3.5


def robust_z_outliers(X, threshold=Z_THRESHOLD):
    """Mask outlier theo robust z-score (median/MAD), tính riêng từng record và từng tần số.

    X: (n_record, n_channel, n_freq). Trả về mask bool cùng shape.
    """
    med = np.nanmedian(X, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(X - med), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = 0.6745 * (X - med) / mad
    return np.nan_to_num(np.abs(z), nan=0.0) > threshold


def region_labels(protocol, electrodes):
    """Chia 930 kênh thành 4 vùng theo toạ độ x, y của điện cực đo (trung điểm cặp đo).

    File không nêu hướng trục nên đặt tên Q1..Q4, không gắn nhãn trái/phải/trước/sau.
    """
    mid = (electrodes[protocol[:, 2] - 1] + electrodes[protocol[:, 3] - 1]) / 2
    cx, cy = np.median(mid[:, 0]), np.median(mid[:, 1])
    return (mid[:, 0] >= cx).astype(int) * 2 + (mid[:, 1] >= cy).astype(int)


class EITFeatureBuilder(BaseEstimator, TransformerMixin):
    """Biến X (n, channel, freq) thành ma trận đặc trưng phẳng.

    Mọi tham số học từ dữ liệu (median kênh để điền, ngưỡng winsorize theo tần số, scaler)
    chỉ được fit trên tập train. Dùng cùng sklearn Pipeline.
    winsorize=None (mặc định) hoặc (1, 99): cắt giá trị điện áp theo percentile của từng tần số.

    feature_set:
      "spectrum"  : phổ trung bình theo tần số (17)
      "refdiff"   : phổ trừ giá trị tại tần số tham chiếu (16)
      "region"    : phổ theo 4 vùng kênh (68)
      "spec_diff" : phổ + hiệu giữa vài cặp tần số (21)
      "channels"  : toàn bộ kênh × tần số (dùng với PCA phía sau)
    """

    def __init__(self, feature_set="spectrum", channel_mask=None, region=None,
                 freq=None, ref_freq=2000, winsorize=None, scale="robust"):
        self.feature_set = feature_set
        self.channel_mask = channel_mask
        self.region = region
        self.freq = freq
        self.ref_freq = ref_freq
        self.winsorize = winsorize
        self.scale = scale

    # ---- đặc trưng không cần học tham số ----
    def _channel_cube(self, X):
        X = np.asarray(X, float)
        return X[:, self.channel_mask_, :] if self.channel_mask_ is not None else X

    def _features(self, C):
        fi = {int(f): i for i, f in enumerate(self.freq)}
        spec = np.nanmean(C, axis=1)
        if self.feature_set == "spectrum":
            return spec
        if self.feature_set == "refdiff":
            # Dùng phép trừ, không chia: điện áp trung bình đổi dấu ở tần số cao
            # (3/34 record dương tại 2000 Hz, và trước khi loại kênh nhiễu có record chỉ còn |mean| = 0.03), nên tỉ số không ổn định.
            r = fi[self.ref_freq]
            return np.delete(spec - spec[:, [r]], r, axis=1)
        if self.feature_set == "region":
            reg = self.region[self.channel_mask_] if self.channel_mask_ is not None else self.region
            return np.hstack([np.nanmean(C[:, reg == k, :], axis=1) for k in np.unique(reg)])
        if self.feature_set == "spec_diff":
            pairs = [(5, 2000), (5, 100), (100, 1000), (1000, 2000)]
            diffs = [spec[:, fi[a]] - spec[:, fi[b]] for a, b in pairs]
            return np.column_stack([spec, *diffs])
        if self.feature_set == "channels":
            return C.reshape(C.shape[0], -1)
        raise ValueError(self.feature_set)

    def _prepare(self, X, fit):
        C = self._channel_cube(X)
        if self.winsorize:
            if fit:
                self.clip_ = np.nanpercentile(C, list(self.winsorize), axis=(0, 1))   # (2, n_freq)
            C = np.clip(C, self.clip_[0], self.clip_[1])      # NaN được giữ nguyên
        if fit:
            # median kênh × tần số trên train, dùng để điền ô NaN còn lại
            self.fill_ = np.nanmedian(C, axis=0)
        return np.where(np.isnan(C), self.fill_[None], C)

    def fit(self, X, y=None):
        self.channel_mask_ = None if self.channel_mask is None else np.asarray(self.channel_mask)
        F = self._features(self._prepare(X, fit=True))
        scalers = {"robust": RobustScaler, "standard": StandardScaler}
        self.scaler_ = scalers[self.scale]().fit(F) if self.scale else None
        return self

    def transform(self, X):
        F = self._features(self._prepare(X, fit=False))
        return self.scaler_.transform(F) if self.scaler_ is not None else F


def patient_stratified_folds(patient_ids, labels, n_splits=4, seed=0):
    """Chia fold ở mức bệnh nhân, phân tầng theo nhóm; mọi record của một bệnh nhân cùng fold.

    Trả về mảng fold (0..n_splits-1) cùng độ dài với patient_ids (một phần tử mỗi record).
    """
    df = pd.DataFrame({"p": np.asarray(patient_ids), "y": np.asarray(labels)})
    assert df.groupby("p").y.nunique().max() == 1, "một bệnh nhân có nhiều nhãn"
    pat = df.drop_duplicates("p").reset_index(drop=True)
    fold_of = {}
    for k, (_, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(pat.p, pat.y)):
        fold_of.update({p: k for p in pat.p.values[te]})
    return np.array([fold_of[p] for p in df.p])
