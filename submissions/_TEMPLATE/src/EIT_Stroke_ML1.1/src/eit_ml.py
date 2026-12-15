"""Thí nghiệm ML ở mức bệnh nhân: đặc trưng, mô hình nhỏ (không DNN), CV lặp, kiểm định hoán vị."""
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

import eit_preprocessing as pre
import eit_utils as u

warnings.filterwarnings("ignore", category=ConvergenceWarning)

FEATURE_SETS = ["spectrum", "refdiff", "region", "region_c", "chan_c"]
MODELS = ["LR", "SVM_RBF", "RF", "MLP_1layer", "ELM"]
ML_DIR = u.ROOT / "results" / "ml"


# ------------------------------------------------------------------ thông tin bệnh nhân
def tag_to_name(tag):
    m = re.match(r"^([PS])(\d+)([AB]?)r\d+$", tag)
    return ("Patient_" if m[1] == "P" else "Subject_") + m[2].zfill(2) + m[3].lower()


def patient_table(meta):
    """Một dòng mỗi bệnh nhân: nhãn, điện cực tham chiếu, kích thước tổn thương."""
    s = pd.read_csv(u.RAW_DIR / "EIT_Patient_Summary.csv")
    s["NameTag"] = s.Tag.map(tag_to_name)
    s["Size"] = s.Classification.str.extract(r"^(SMALL|BIG)")[0]
    m = meta[["NameTag", "Patient_ID", "Classification"]].merge(
        s[["NameTag", "Reference Electrode", "Size"]], on="NameTag")
    return (m.groupby("Patient_ID", sort=False)
            .agg(Classification=("Classification", "first"), Reference=("Reference Electrode", "first"),
                 Size=("Size", "first"), N_records=("NameTag", "count")).reset_index())


# ------------------------------------------------------------------ đặc trưng
def injection_ids(protocol):
    _, ids = np.unique(protocol[:, :2], axis=0, return_inverse=True)
    return ids.ravel()


def center_by_injection(X, inj):
    """Trừ median (qua các kênh đo) của từng cặp bơm, theo record và tần số.

    Mọi kênh của một cặp bơm cùng trừ điện cực tham chiếu, nên bước này loại phần dịch chung
    do vị trí điện cực tham chiếu. Chỉ còn phân bố không gian của điện áp.
    """
    out = X.copy()
    for k in np.unique(inj):
        idx = inj == k
        out[:, idx, :] -= np.nanmedian(X[:, idx, :], axis=1, keepdims=True)
    return out


def patient_features(X_clean, keep, freq, protocol, electrodes, meta):
    """Trả về (dict feature_set -> ma trận bệnh nhân × đặc trưng, danh sách Patient_ID).

    Mọi phép tính không dùng nhãn. Gộp record a/b của cùng bệnh nhân bằng trung bình.
    """
    region = pre.region_labels(protocol, electrodes)[keep]
    inj = injection_ids(protocol)
    Xk = X_clean[:, keep, :]
    Xc = center_by_injection(X_clean, inj)[:, keep, :]
    ref = list(freq.astype(int)).index(2000)

    def reg(C):
        return np.hstack([np.nanmean(C[:, region == k, :], axis=1) for k in np.unique(region)])

    spec = np.nanmean(Xk, axis=1)
    flat = Xc.reshape(len(Xc), -1)
    flat = np.where(np.isnan(flat), np.nanmedian(flat, axis=0, keepdims=True), flat)   # median kênh, không dùng nhãn
    rec = {"spectrum": spec, "refdiff": np.delete(spec - spec[:, [ref]], ref, axis=1),
           "region": reg(Xk), "region_c": reg(Xc), "chan_c": flat}
    pid = pd.Index(meta.Patient_ID.values)
    order = pd.unique(meta.Patient_ID.values)
    out = {k: np.vstack([v[pid == p].mean(axis=0) for p in order]) for k, v in rec.items()}
    return out, list(order)


# ------------------------------------------------------------------ mô hình nhỏ
class MLPEnsemble(BaseEstimator, ClassifierMixin):
    """MLP một lớp ẩn (không phải DNN), trung bình nhiều khởi tạo, có trọng số lớp."""

    def __init__(self, hidden=8, alpha=1.0, n_models=2, random_state=0):
        self.hidden, self.alpha, self.n_models, self.random_state = hidden, alpha, n_models, random_state

    def fit(self, X, y):
        self.classes_, yi = np.unique(y, return_inverse=True)
        w = (len(yi) / (len(self.classes_) * np.bincount(yi)))[yi]
        self.nets_ = [MLPClassifier((self.hidden,), activation="tanh", alpha=self.alpha, solver="lbfgs",
                                    max_iter=300, random_state=self.random_state + i).fit(X, yi, sample_weight=w)
                      for i in range(self.n_models)]
        return self

    def predict_proba(self, X):
        return np.mean([n.predict_proba(X) for n in self.nets_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class ELMClassifier(BaseEstimator, ClassifierMixin):
    """Extreme Learning Machine: lớp ẩn ngẫu nhiên cố định (tanh) và lớp ra hồi quy logistic L2."""

    def __init__(self, n_hidden=64, C=0.1, random_state=0):
        self.n_hidden, self.C, self.random_state = n_hidden, C, random_state

    def _h(self, X):
        return np.tanh(X @ self.W_ + self.b_)

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.W_ = rng.normal(size=(X.shape[1], self.n_hidden)) / np.sqrt(X.shape[1])
        self.b_ = rng.normal(size=self.n_hidden)
        self.lr_ = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000).fit(self._h(X), y)
        self.classes_ = self.lr_.classes_
        return self

    def decision_function(self, X):
        return self.lr_.decision_function(self._h(X))

    def predict(self, X):
        return self.lr_.predict(self._h(X))


def make_model(name, feature_set):
    est = {"LR": LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000),
           "SVM_RBF": SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced"),
           "RF": RandomForestClassifier(40, max_depth=3, min_samples_leaf=2, class_weight="balanced_subsample",
                                        random_state=0, n_jobs=1),
           "MLP_1layer": MLPEnsemble(), "ELM": ELMClassifier()}[name]
    if feature_set == "chan_c":
        # PCA fit trên train (nằm trong CV), sau đó mới chuẩn hoá 5 thành phần
        steps = [PCA(n_components=5, random_state=0), RobustScaler()]
    else:
        steps = [RobustScaler()]
    return make_pipeline(*steps, est)


def _score(m, X):
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


# ------------------------------------------------------------------ đánh giá
def cv_run(pipe, F, y, seeds, n_splits=4):
    """CV phân tầng lặp. Trả về điểm out-of-fold (R, n) và nhãn dự đoán (R, n)."""
    S, P = np.zeros((len(seeds), len(y))), np.zeros((len(seeds), len(y)), int)
    for r, seed in enumerate(seeds):
        for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(F, y):
            m = clone(pipe).fit(F[tr], y[tr])
            S[r, te], P[r, te] = _score(m, F[te]), m.predict(F[te])
    return S, P


def metrics(S, P, y):
    auc = np.array([roc_auc_score(y, s) for s in S])
    bacc = np.array([balanced_accuracy_score(y, p) for p in P])
    sens = np.array([(p[y == 1] == 1).mean() for p in P])
    spec = np.array([(p[y == 0] == 0).mean() for p in P])
    return dict(AUC=auc.mean(), AUC_sd=auc.std(ddof=1) if len(auc) > 1 else np.nan,
                BalAcc=bacc.mean(), Sens=sens.mean(), Spec=spec.mean())


def run_grid(feats, y, seeds, n_splits=4):
    """Chạy toàn bộ lưới mô hình × đặc trưng. Trả về bảng và dict (S, P) theo cấu hình."""
    rows, store = [], {}
    for fs in FEATURE_SETS:
        for mn in MODELS:
            S, P = cv_run(make_model(mn, fs), feats[fs], y, seeds, n_splits)
            rows.append(dict(feature_set=fs, model=mn, **metrics(S, P, y)))
            store[(fs, mn)] = (S, P)
    return pd.DataFrame(rows), store


def perm_max_auc(feats, y, seeds, n_splits, rng):
    """Một lần hoán vị nhãn: trả về AUC lớn nhất qua mọi cấu hình (kiểm định max-T, đã tính chọn cấu hình)."""
    yp = rng.permutation(y)
    best = 0.0
    for fs in FEATURE_SETS:
        for mn in MODELS:
            S, _ = cv_run(make_model(mn, fs), feats[fs], yp, seeds, n_splits)
            best = max(best, np.mean([roc_auc_score(yp, s) for s in S]))
    return best


# ------------------------------------------------------------------ CV lồng (giao thức 5 fold như bài báo)
def nested_cv(feats, y, outer_seeds, n_outer=5, n_inner=3, inner_seeds=(0, 1)):
    """CV ngoài n_outer fold theo bệnh nhân. Trong mỗi fold ngoài, chọn cấu hình tốt nhất (theo AUC của CV trong
    trên tập train) trong toàn bộ lưới. Đồng thời lưu dự đoán ngoài-fold của mọi cấu hình cố định."""
    configs = [(fs, mn) for fs in FEATURE_SETS for mn in MODELS]
    R, n = len(outer_seeds), len(y)
    S_all, P_all = np.zeros((R, len(configs), n)), np.zeros((R, len(configs), n), int)
    S_nest, P_nest, fold_id = np.zeros((R, n)), np.zeros((R, n), int), np.zeros((R, n), int)
    chosen = []
    for r, seed in enumerate(outer_seeds):
        for k, (tr, te) in enumerate(StratifiedKFold(n_outer, shuffle=True, random_state=seed).split(y, y)):
            fold_id[r, te] = k
            inner = []
            for fs, mn in configs:
                S, _ = cv_run(make_model(mn, fs), feats[fs][tr], y[tr], list(inner_seeds), n_inner)
                inner.append(np.mean([roc_auc_score(y[tr], s) for s in S]))
            best = int(np.argmax(inner))
            chosen.append((r, k, *configs[best]))
            for ci, (fs, mn) in enumerate(configs):
                m = clone(make_model(mn, fs)).fit(feats[fs][tr], y[tr])
                S_all[r, ci, te], P_all[r, ci, te] = _score(m, feats[fs][te]), m.predict(feats[fs][te])
            S_nest[r, te], P_nest[r, te] = S_all[r, best, te], P_all[r, best, te]
    return dict(configs=np.array([f"{a}|{b}" for a, b in configs]), S_all=S_all, P_all=P_all, S_nest=S_nest,
                P_nest=P_nest, fold_id=fold_id, y=y, chosen=np.array(chosen, dtype=object))
