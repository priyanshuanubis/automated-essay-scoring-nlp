"""Domain-specific NLP/stylometric features and leak-free OOF TF-IDF meta-features."""

from __future__ import annotations

import re
from collections import Counter
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from src.preprocessing import clean_text_flat, clean_text_preserve_paragraphs

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)
_DIGIT_RE = re.compile(r"\d")


def _approx_syllables(word: str) -> int:
    """Approximate syllable count for an English word using vowel groups."""
    w = word.lower().strip("'")
    if len(w) <= 3:
        return 1
    groups = _VOWEL_GROUP_RE.findall(w)
    count = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ye")) and count > 1:
        count -= 1
    return max(1, count)


def _extract_single_essay_features(raw_text: str) -> dict[str, float]:
    """Compute stylometric, lexical diversity, punctuation, and readability features."""
    text = clean_text_preserve_paragraphs(raw_text)
    flat = clean_text_flat(raw_text)

    char_count = float(len(flat))
    char_count_no_space = float(len(flat.replace(" ", "")))
    alpha_chars = sum(1 for c in flat if c.isalpha())

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    paragraph_count = float(max(1, len(paragraphs)))

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(flat) if s.strip()]
    if not sentences:
        sentences = [flat]
    sentence_count = float(len(sentences))

    words_raw = _WORD_RE.findall(flat)
    words_lower = [w.lower() for w in words_raw]
    word_count = float(len(words_lower))
    safe_wc = max(1.0, word_count)

    word_lengths = np.array([len(w) for w in words_lower], dtype=float)
    if len(word_lengths) == 0:
        word_lengths = np.array([0.0])

    sent_word_counts = np.array(
        [len(_WORD_RE.findall(s)) for s in sentences], dtype=float
    )
    if len(sent_word_counts) == 0:
        sent_word_counts = np.array([0.0])
    sent_char_counts = np.array([len(s) for s in sentences], dtype=float)

    counts = Counter(words_lower)
    unique_word_count = float(len(counts))
    hapax_count = float(sum(1 for c in counts.values() if c == 1))

    long_words = float(sum(1 for w in words_lower if len(w) >= 7))
    short_words = float(sum(1 for w in words_lower if len(w) <= 3))
    titlecase_words = float(sum(1 for w in words_raw if w[0].isupper()))
    uppercase_chars = float(sum(1 for c in flat if c.isupper()))
    digit_count = float(len(_DIGIT_RE.findall(flat)))

    # Punctuation counts
    comma_count = float(flat.count(","))
    period_count = float(flat.count("."))
    question_count = float(flat.count("?"))
    exclamation_count = float(flat.count("!"))
    semicolon_count = float(flat.count(";"))
    colon_count = float(flat.count(":"))
    quote_count = float(flat.count('"') + flat.count("'"))
    total_punct = (
        comma_count
        + period_count
        + question_count
        + exclamation_count
        + semicolon_count
        + colon_count
    )

    # Readability approximations
    total_syllables = float(sum(_approx_syllables(w) for w in words_lower))
    avg_syllables_per_word = total_syllables / safe_wc
    words_per_sentence = word_count / max(1.0, sentence_count)

    flesch_kincaid_grade = (
        0.39 * words_per_sentence + 11.8 * avg_syllables_per_word - 15.59
    )
    flesch_reading_ease = (
        206.835 - 1.015 * words_per_sentence - 84.6 * avg_syllables_per_word
    )
    ari = (
        4.71 * (alpha_chars / safe_wc) + 0.5 * words_per_sentence - 21.43
    )
    l_100 = (alpha_chars / safe_wc) * 100.0
    s_100 = (sentence_count / safe_wc) * 100.0
    coleman_liau = 0.0588 * l_100 - 0.296 * s_100 - 15.8

    return {
        "char_count": char_count,
        "char_count_no_space": char_count_no_space,
        "word_count": word_count,
        "sentence_count": sentence_count,
        "paragraph_count": paragraph_count,
        "avg_word_len": float(word_lengths.mean()),
        "std_word_len": float(word_lengths.std()),
        "max_word_len": float(word_lengths.max()),
        "avg_sentence_len_words": float(sent_word_counts.mean()),
        "std_sentence_len_words": float(sent_word_counts.std()),
        "max_sentence_len_words": float(sent_word_counts.max()),
        "avg_sentence_len_chars": float(sent_char_counts.mean()),
        "avg_paragraph_len_words": word_count / paragraph_count,
        "unique_word_count": unique_word_count,
        "type_token_ratio": unique_word_count / safe_wc,
        "root_ttr": unique_word_count / np.sqrt(safe_wc),
        "hapax_count": hapax_count,
        "hapax_ratio": hapax_count / safe_wc,
        "long_word_count": long_words,
        "long_word_ratio": long_words / safe_wc,
        "short_word_ratio": short_words / safe_wc,
        "titlecase_word_ratio": titlecase_words / safe_wc,
        "uppercase_char_ratio": uppercase_chars / max(1.0, char_count),
        "digit_count": digit_count,
        "comma_count": comma_count,
        "period_count": period_count,
        "question_count": question_count,
        "exclamation_count": exclamation_count,
        "semicolon_count": semicolon_count,
        "colon_count": colon_count,
        "quote_count": quote_count,
        "comma_ratio": comma_count / safe_wc,
        "punct_ratio": total_punct / max(1.0, char_count),
        "avg_syllables_per_word": avg_syllables_per_word,
        "flesch_kincaid_grade": flesch_kincaid_grade,
        "flesch_reading_ease": flesch_reading_ease,
        "automated_readability_index": ari,
        "coleman_liau_index": coleman_liau,
    }


def extract_stylometric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract stylometric and readability features for all essays in `df`."""
    records = [_extract_single_essay_features(t) for t in df["full_text"].tolist()]
    return pd.DataFrame(records, index=df.index)


class TfidfOOFExtractor:
    """Leak-free out-of-fold TF-IDF + Ridge & SVD meta-feature generator."""

    def __init__(
        self,
        word_max_features: int = 25000,
        char_max_features: int = 25000,
        svd_components: int = 32,
        ridge_alpha_word: float = 3.0,
        ridge_alpha_char: float = 3.0,
        random_state: int = 42,
    ) -> None:
        self.word_max_features = word_max_features
        self.char_max_features = char_max_features
        self.svd_components = svd_components
        self.ridge_alpha_word = ridge_alpha_word
        self.ridge_alpha_char = ridge_alpha_char
        self.random_state = random_state

    def fit_transform_oof(
        self,
        train_texts: pd.Series,
        y_train: np.ndarray,
        folds: np.ndarray,
        test_texts: pd.Series,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Compute OOF Ridge & SVD features on train and fold-averaged features on test."""
        clean_train = train_texts.map(clean_text_flat).tolist()
        clean_test = test_texts.map(clean_text_flat).tolist()
        n_train = len(clean_train)
        n_test = len(clean_test)
        unique_folds = np.sort(np.unique(folds))
        n_folds = len(unique_folds)

        oof_word = np.zeros(n_train, dtype=float)
        oof_char = np.zeros(n_train, dtype=float)
        oof_comb = np.zeros(n_train, dtype=float)
        test_word = np.zeros(n_test, dtype=float)
        test_char = np.zeros(n_test, dtype=float)
        test_comb = np.zeros(n_test, dtype=float)

        oof_svd = np.zeros((n_train, self.svd_components), dtype=float)
        test_svd = np.zeros((n_test, self.svd_components), dtype=float)

        for fold in unique_folds:
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]

            tr_list = [clean_train[i] for i in tr_idx]
            va_list = [clean_train[i] for i in va_idx]

            word_vec = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=self.word_max_features,
                min_df=3,
                max_df=0.95,
                sublinear_tf=True,
                strip_accents="unicode",
            )
            char_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=self.char_max_features,
                min_df=5,
                max_df=0.95,
                sublinear_tf=True,
            )

            x_tr_w = word_vec.fit_transform(tr_list)
            x_va_w = word_vec.transform(va_list)
            x_te_w = word_vec.transform(clean_test)

            x_tr_c = char_vec.fit_transform(tr_list)
            x_va_c = char_vec.transform(va_list)
            x_te_c = char_vec.transform(clean_test)

            x_tr_wc = hstack([x_tr_w, x_tr_c]).tocsr()
            x_va_wc = hstack([x_va_w, x_va_c]).tocsr()
            x_te_wc = hstack([x_te_w, x_te_c]).tocsr()

            y_tr = y_train[tr_idx]

            ridge_w = Ridge(alpha=self.ridge_alpha_word, random_state=self.random_state)
            ridge_w.fit(x_tr_w, y_tr)
            oof_word[va_idx] = ridge_w.predict(x_va_w)
            test_word += ridge_w.predict(x_te_w) / n_folds

            ridge_c = Ridge(alpha=self.ridge_alpha_char, random_state=self.random_state)
            ridge_c.fit(x_tr_c, y_tr)
            oof_char[va_idx] = ridge_c.predict(x_va_c)
            test_char += ridge_c.predict(x_te_c) / n_folds

            ridge_wc = Ridge(
                alpha=self.ridge_alpha_word + self.ridge_alpha_char,
                random_state=self.random_state,
            )
            ridge_wc.fit(x_tr_wc, y_tr)
            oof_comb[va_idx] = ridge_wc.predict(x_va_wc)
            test_comb += ridge_wc.predict(x_te_wc) / n_folds

            if self.svd_components > 0:
                svd = TruncatedSVD(
                    n_components=self.svd_components, random_state=self.random_state
                )
                svd.fit(x_tr_w)
                oof_svd[va_idx] = svd.transform(x_va_w)
                test_svd += svd.transform(x_te_w) / n_folds

        svd_cols = [f"tfidf_svd_{i:02d}" for i in range(self.svd_components)]
        oof_df = pd.DataFrame(
            {
                "oof_ridge_word": oof_word,
                "oof_ridge_char": oof_char,
                "oof_ridge_combined": oof_comb,
            },
            index=train_texts.index,
        )
        test_df = pd.DataFrame(
            {
                "oof_ridge_word": test_word,
                "oof_ridge_char": test_char,
                "oof_ridge_combined": test_comb,
            },
            index=test_texts.index,
        )
        if self.svd_components > 0:
            oof_df = pd.concat(
                [oof_df, pd.DataFrame(oof_svd, index=train_texts.index, columns=svd_cols)],
                axis=1,
            )
            test_df = pd.concat(
                [test_df, pd.DataFrame(test_svd, index=test_texts.index, columns=svd_cols)],
                axis=1,
            )

        return oof_df, test_df
