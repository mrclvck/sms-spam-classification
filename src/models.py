"""Фабрики моделей с настройками из ноутбуков проекта."""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .features import SpamWordCounter, make_word_char_features, make_word_tfidf


def make_logistic_model(features="word_char", balanced=True):
    """Логистическая регрессия со словами, символами или счётчиком слов."""
    if features == "words":
        steps = [("tfidf", make_word_tfidf())]
    elif features == "word_char":
        steps = [("features", make_word_char_features())]
    elif features == "word_count":
        steps = [("features", FeatureUnion([
            ("tfidf", make_word_tfidf()),
            ("spam_word_count", Pipeline([
                ("count", SpamWordCounter(top_n=15, min_df=2)),
                ("scale", StandardScaler()),
            ])),
        ]))]
    else:
        raise ValueError("features: 'words', 'word_char' или 'word_count'.")
    steps.append(("classifier", LogisticRegression(
        class_weight="balanced" if balanced else None,
        max_iter=1000, random_state=42,
    )))
    return Pipeline(steps)


def make_naive_bayes_model(features="word_char", alpha=0.1):
    """MultinomialNB; настройки по умолчанию - выбранная конфигурация."""
    if features == "words":
        steps = [("tfidf", make_word_tfidf())]
    elif features == "word_char":
        steps = [("features", make_word_char_features())]
    else:
        raise ValueError("features: 'words' или 'word_char'.")
    return Pipeline(steps + [("classifier", MultinomialNB(alpha=alpha))])
