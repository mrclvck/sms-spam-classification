"""Признаки текста и обучаемый внутри фолда счётчик слов."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.utils.validation import check_is_fitted


def make_word_tfidf():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)


def make_word_char_features():
    """Независимые словесный и символьный TF-IDF для FeatureUnion."""
    return FeatureUnion([
        ("words", make_word_tfidf()),
        ("characters", TfidfVectorizer(
            lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2,
        )),
    ])


class SpamWordCounter(BaseEstimator, TransformerMixin):
    """Посчитать вхождения слов, выбранных по разнице долей классов в fit."""

    def __init__(self, top_n=15, min_df=2):
        self.top_n = top_n
        self.min_df = min_df

    def fit(self, X, y):
        texts, labels = np.asarray(X), np.asarray(y)
        if set(np.unique(labels)) != {"ham", "spam"}:
            raise ValueError("Ожидаются оба класса: ham и spam.")
        self.vectorizer_ = CountVectorizer(
            binary=True, lowercase=True, min_df=self.min_df, ngram_range=(1, 1),
        )
        matrix = self.vectorizer_.fit_transform(texts)
        names = self.vectorizer_.get_feature_names_out()
        spam_share = np.asarray(matrix[labels == "spam"].mean(axis=0)).ravel()
        ham_share = np.asarray(matrix[labels == "ham"].mean(axis=0)).ravel()
        differences = spam_share - ham_share
        indices = np.argsort(differences)[::-1]
        selected = [i for i in indices if differences[i] > 0][:self.top_n]
        self.selected_words_ = names[selected].tolist()
        self.selected_words_set_ = set(self.selected_words_)
        self.analyzer_ = self.vectorizer_.build_analyzer()
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_words_set_")
        counts = [sum(token in self.selected_words_set_ for token in self.analyzer_(text))
                  for text in X]
        return np.asarray(counts, dtype=float).reshape(-1, 1)
