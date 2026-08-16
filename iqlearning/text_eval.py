"""Small deterministic text-evaluation utilities used by G3 and G4.

The evaluator deliberately avoids a learned external encoder.  Character n-gram
multinomial Naive Bayes is cheap, reproducible, and can be trained only on the
frozen expert training split, keeping evaluation lessons disjoint.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Iterable, Sequence


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", "", text)


def state_text(state: object) -> str:
    if not isinstance(state, dict):
        return ""
    utterances = state.get("text", [])
    history = state.get("action_history", [])
    utterance_text = "\n".join(str(x) for x in utterances) if isinstance(utterances, list) else str(utterances)
    action_text = " ".join(": ".join(map(str, x)) if isinstance(x, list) else str(x) for x in history)
    return f"[TEXT]\n{utterance_text}\n[ACTIONS]\n{action_text}"


def char_ngrams(text: object, minimum: int = 1, maximum: int = 3) -> Counter[str]:
    normalized = normalize_text(text)
    return Counter(
        normalized[index : index + n]
        for n in range(minimum, maximum + 1)
        for index in range(max(0, len(normalized) - n + 1))
    )


class FixedLabelNB:
    """Multinomial NB with a fixed output label set and deterministic ties."""

    def __init__(self, label_count: int, alpha: float = 1.0) -> None:
        self.label_count = label_count
        self.alpha = alpha
        self.class_documents = [0] * label_count
        self.feature_counts = [Counter() for _ in range(label_count)]
        self.feature_totals = [0] * label_count
        self.vocabulary: set[str] = set()
        self.document_count = 0
        self.feature_log_lifts: list[dict[str, float]] = [{} for _ in range(label_count)]

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "FixedLabelNB":
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and equally sized")
        for text, label in zip(texts, labels):
            if not 0 <= int(label) < self.label_count:
                raise ValueError(f"label outside fixed range: {label}")
            features = char_ngrams(text)
            self.class_documents[int(label)] += 1
            self.feature_counts[int(label)].update(features)
            self.feature_totals[int(label)] += sum(features.values())
            self.vocabulary.update(features)
            self.document_count += 1
        self.feature_log_lifts = [
            {feature: math.log((count + self.alpha) / self.alpha) for feature, count in counts.items()}
            for counts in self.feature_counts
        ]
        return self

    def scores(self, text: str) -> list[float]:
        if not self.document_count:
            raise RuntimeError("classifier has not been fitted")
        features = char_ngrams(text)
        vocab_size = max(1, len(self.vocabulary))
        scores: list[float] = []
        for label in range(self.label_count):
            prior = (self.class_documents[label] + self.alpha) / (
                self.document_count + self.alpha * self.label_count
            )
            denominator = self.feature_totals[label] + self.alpha * vocab_size
            # Factor the smoothed probability of an unseen feature out of the
            # inner loop.  This is algebraically identical to summing
            # ``count * log((class_count + alpha) / denominator)`` feature by
            # feature, but avoids two logarithms for every character n-gram
            # and label.  G3 evaluates many long-history states repeatedly in
            # its shuffle controls, so the unfactored form is prohibitively
            # slow without changing any metric semantics.
            unseen_log_probability = math.log(self.alpha / denominator)
            value = math.log(prior) + sum(features.values()) * unseen_log_probability
            lifts = self.feature_log_lifts[label]
            for feature, count in features.items():
                lift = lifts.get(feature)
                if lift is not None:
                    value += count * lift
            scores.append(value)
        return scores

    def feature_log_scores(self, features: Counter[str]) -> list[float]:
        """Return per-label log-likelihood contributions without class priors."""
        if not self.document_count:
            raise RuntimeError("classifier has not been fitted")
        vocab_size = max(1, len(self.vocabulary))
        feature_total = sum(features.values())
        scores: list[float] = []
        for label in range(self.label_count):
            denominator = self.feature_totals[label] + self.alpha * vocab_size
            value = feature_total * math.log(self.alpha / denominator)
            lifts = self.feature_log_lifts[label]
            for feature, count in features.items():
                lift = lifts.get(feature)
                if lift is not None:
                    value += count * lift
            scores.append(value)
        return scores

    def prior_log_scores(self) -> list[float]:
        if not self.document_count:
            raise RuntimeError("classifier has not been fitted")
        denominator = self.document_count + self.alpha * self.label_count
        return [math.log((count + self.alpha) / denominator) for count in self.class_documents]

    def predict_one(self, text: str) -> int:
        values = self.scores(text)
        return max(range(self.label_count), key=lambda label: (values[label], -label))

    def probability_one(self, text: str) -> list[float]:
        values = self.scores(text)
        peak = max(values)
        weights = [math.exp(value - peak) for value in values]
        total = sum(weights)
        return [weight / total for weight in weights]

    def predict(self, texts: Iterable[str]) -> list[int]:
        return [self.predict_one(text) for text in texts]


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], label_count: int) -> list[list[int]]:
    matrix = [[0 for _ in range(label_count)] for _ in range(label_count)]
    for truth, prediction in zip(y_true, y_pred):
        matrix[int(truth)][int(prediction)] += 1
    return matrix


def per_class_f1(y_true: Sequence[int], y_pred: Sequence[int], label_count: int) -> list[float]:
    matrix = confusion_matrix(y_true, y_pred, label_count)
    result: list[float] = []
    for label in range(label_count):
        true_positive = matrix[label][label]
        false_positive = sum(matrix[row][label] for row in range(label_count) if row != label)
        false_negative = sum(matrix[label][column] for column in range(label_count) if column != label)
        denominator = 2 * true_positive + false_positive + false_negative
        result.append((2 * true_positive / denominator) if denominator else 0.0)
    return result


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int], label_count: int) -> float:
    values = per_class_f1(y_true, y_pred, label_count)
    return sum(values) / label_count


def supported_macro_f1(y_true: Sequence[int], y_pred: Sequence[int], label_count: int) -> float:
    values = per_class_f1(y_true, y_pred, label_count)
    supported = sorted(set(int(value) for value in y_true))
    return sum(values[label] for label in supported) / len(supported) if supported else 0.0


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)
