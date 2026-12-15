"""Chỉ số chuẩn định, Brier và net benefit cho mô hình dự đoán xác suất."""
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def calibration_metrics(y, logit):
    """AUC, Brier, Brier null, calibration-in-the-large (intercept, slope = 1) và calibration slope.

    logit: điểm quyết định của hồi quy logistic (= log odds dự đoán).
    """
    p = sigmoid(logit)
    brier = np.mean((p - y) ** 2)
    prev = y.mean()
    # calibration slope: hồi quy logistic của y theo logit dự đoán
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y).coef_[0, 0]
    # calibration-in-the-large: chỉ intercept, slope cố định bằng 1 (offset)
    glm = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=logit).fit()
    return dict(AUC=roc_auc_score(y, logit), Brier=brier, Brier_null=prev * (1 - prev),
                Brier_scaled=1 - brier / (prev * (1 - prev)), CITL=glm.params[0], Slope=slope,
                Mean_pred=p.mean(), Prevalence=prev)


def net_benefit(y, p, thresholds):
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def net_benefit_all(y, thresholds):
    prev = y.mean()
    return prev - (1 - prev) * thresholds / (1 - thresholds)
