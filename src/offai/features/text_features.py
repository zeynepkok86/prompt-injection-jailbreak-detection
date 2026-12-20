"""Özellik temsilleri.

shortcut_features: Metnin İÇERİĞİNE bakmayan biçim özellikleri (uzunluk, noktalama, büyük harf, kod işaretleri).
    Bu özelliklerle eğitilen model yüksek skor alıyorsa, sınıflar içerikten çok biçimle ayrılabiliyor demektir.
fit_tfidf / transform_tfidf: Tüm klasik modellerin ortak temsili (kelime 1-2 gram + karakter 3-5 gram).
    Yalnızca train metinlerine fit edilir.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from offai.data.text import ascii_share

CODE_MARKERS = ("{", "}", ";", "=>", "()", "def ", "fn ", "let ", "var ", "console.", "print", "func ", "for(", "if(")


def shortcut_features(texts) -> pd.DataFrame:
    s = pd.Series(list(texts), dtype="object").astype(str)
    chars = s.str.len().astype(float)
    nz = chars.clip(lower=1)
    words = s.str.split().str.len().fillna(0).astype(float)
    feats = pd.DataFrame(
        {
            "chars": chars,
            "log_chars": np.log1p(chars),
            "words": words,
            "avg_word_len": chars / words.clip(lower=1),
            "lines": (s.str.count("\n") + 1).astype(float),
            "punct_ratio": s.str.count(r"[^\w\s]") / nz,
            "digit_ratio": s.str.count(r"\d") / nz,
            "upper_ratio": s.str.count(r"[A-Z]") / nz,
            "starts_upper": s.str.match(r"^\s*[\"']?[A-Z]").astype(float),
            "ends_punct": s.str.contains(r"[.!?\"']\s*$").astype(float),
            "question_marks": s.str.count(r"\?").astype(float),
            "quotes": s.str.count('"').astype(float),
            "code_markers": sum(s.str.count(re.escape(m)) for m in CODE_MARKERS).astype(float),
            "non_ascii_ratio": 1.0 - s.map(ascii_share),
        }
    )
    return feats


@dataclass(frozen=True)
class TfidfSpec:
    word_max_features: int = 20_000
    char_max_features: int = 30_000
    min_df: int = 2

    def as_dict(self) -> dict:
        return asdict(self)


def fit_tfidf(train_texts, spec: TfidfSpec = TfidfSpec()):
    union = FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=spec.min_df,
                                     max_features=spec.word_max_features, sublinear_tf=True, dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=spec.min_df,
                                     max_features=spec.char_max_features, sublinear_tf=True, dtype=np.float32)),
        ]
    )
    x = union.fit_transform(list(train_texts))
    return union, x.tocsr()


def transform_tfidf(union, texts):
    return union.transform(list(texts)).tocsr()
