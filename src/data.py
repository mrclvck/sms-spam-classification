"""Загрузка и воспроизводимое разделение данных SMS Spam Collection."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_sms_data(path):
    """Прочитать данные, проверить разметку и удалить точные дубликаты."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл с сообщениями не найден: {path}")
    data = pd.read_csv(
        path, sep="\t", names=["label", "text"], header=None, encoding="utf-8"
    )
    if data[["label", "text"]].isna().any().any():
        raise ValueError("Обнаружены пропущенные метки или тексты сообщений.")
    if set(data["label"].unique()) != {"ham", "spam"}:
        raise ValueError("Ожидаются ровно две метки: ham и spam.")
    if (data.groupby("text")["label"].nunique() > 1).any():
        raise ValueError("Одинаковые тексты имеют противоречивые метки.")
    return data.drop_duplicates(subset=["label", "text"]).copy()


def split_sms_data(data, test_size=0.2, random_state=42):
    """Вернуть X_train, X_test, y_train, y_test со стратификацией."""
    return train_test_split(
        data["text"], data["label"], test_size=test_size,
        random_state=random_state, stratify=data["label"],
    )
