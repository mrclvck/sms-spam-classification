"""Метрики и исследовательская оценка неопределённости сравнения."""

import numpy as np
from scipy.stats import beta
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def _validate_predictions(y_true, *predictions):
    y = np.asarray(y_true)
    if y.ndim != 1 or not len(y) or not set(y) <= {"ham", "spam"}:
        raise ValueError("Ожидается непустой одномерный массив меток ham/spam.")
    arrays = []
    for prediction in predictions:
        pred = np.asarray(prediction)
        if pred.ndim != 1 or len(pred) != len(y) or not set(pred) <= {"ham", "spam"}:
            raise ValueError("Предсказания должны совпадать по длине и содержать только ham/spam.")
        arrays.append(pred)
    return y, arrays


def classification_metrics(y_true, y_pred):
    """Метрики spam и FPR среди ham; значения возвращаются долями."""
    y, (pred,) = _validate_predictions(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=["ham", "spam"]).ravel()
    if tn + fp == 0:
        raise ValueError("Для FPR необходим хотя бы один ham.")
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_spam": precision_score(y, pred, pos_label="spam", zero_division=0),
        "recall_spam": recall_score(y, pred, pos_label="spam", zero_division=0),
        "f1_spam": f1_score(y, pred, pos_label="spam", zero_division=0),
        "ham_fpr": fp / (tn + fp),
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
    }


def paired_recall_bootstrap(y_true, pred_a, pred_b, confidence=0.95,
                            n_bootstrap=20_000, random_state=42, batch_size=1000):
    """Δ recall B-A и две отдельные приближённые односторонние границы.

    Пары предсказаний переотбираются среди spam с возвращением. Интервалы
    условны на обученные модели и предполагают независимость сообщений.
    """
    if not 0 < confidence < 1 or n_bootstrap < 1 or batch_size < 1:
        raise ValueError("Проверьте confidence, n_bootstrap и batch_size.")
    y, (a, b) = _validate_predictions(y_true, pred_a, pred_b)
    mask = y == "spam"
    if not mask.any():
        raise ValueError("Для сравнения recall необходим хотя бы один spam.")
    differences = (b[mask] == "spam").astype(int) - (a[mask] == "spam").astype(int)
    rng = np.random.default_rng(random_state)
    means = []
    for start in range(0, n_bootstrap, batch_size):
        size = min(batch_size, n_bootstrap - start)
        indices = rng.integers(0, len(differences), size=(size, len(differences)))
        means.append(differences[indices].mean(axis=1))
    means = np.concatenate(means)
    return {
        "delta": float(differences.mean()),
        "lower": float(np.quantile(means, 1 - confidence)),
        "upper": float(np.quantile(means, confidence)),
        "confidence": confidence,
        "n_spam": int(mask.sum()),
    }


def fpr_upper_bound(y_true, y_pred, confidence=0.95):
    """Односторонняя граница Клоппера - Пирсона для FPR среди ham."""
    if not 0 < confidence < 1:
        raise ValueError("confidence должен находиться между 0 и 1.")
    y, (pred,) = _validate_predictions(y_true, y_pred)
    mask = y == "ham"
    count = int(mask.sum())
    if not count:
        raise ValueError("Для оценки FPR необходим хотя бы один ham.")
    errors = int((pred[mask] == "spam").sum())
    upper = 1.0 if errors == count else beta.ppf(confidence, errors + 1, count - errors)
    return {"fpr": errors / count, "upper": float(upper),
            "false_positives": errors, "n_ham": count, "confidence": confidence}
