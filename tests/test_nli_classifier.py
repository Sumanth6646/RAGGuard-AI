
import numpy as np
import pytest

from src.nli_classifier import NLIClassifier


class FakeNLIModel:
    """
    Simulates NLI predictions without downloading
    the actual DeBERTa model.
    """

    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None

    def predict(self, pairs, apply_softmax=True):
        self.received_pairs = pairs
        return np.array(
            [self.scores],
            dtype=np.float32
        )


def test_entailment_classification():
    model = FakeNLIModel([0.02, 0.94, 0.04])

    classifier = NLIClassifier(model=model)

    result = classifier.classify(
        "Cloud computing provides scalable resources.",
        "Cloud computing allows resources to scale."
    )

    assert result["label"] == "entailment"
    assert result["confidence"] == pytest.approx(0.94)


def test_contradiction_classification():
    model = FakeNLIModel([0.91, 0.03, 0.06])

    classifier = NLIClassifier(model=model)

    result = classifier.classify(
        "The service operates only during business hours.",
        "The service operates 24 hours a day."
    )

    assert result["label"] == "contradiction"


def test_neutral_classification():
    model = FakeNLIModel([0.03, 0.05, 0.92])

    classifier = NLIClassifier(model=model)

    result = classifier.classify(
        "Cloud computing provides scalable resources.",
        "Cloud computing is used by 90% of companies."
    )

    assert result["label"] == "neutral"


def test_probability_values():
    model = FakeNLIModel([0.1, 0.8, 0.1])

    classifier = NLIClassifier(model=model)

    result = classifier.classify(
        "Evidence text",
        "Claim text"
    )

    assert set(result["probabilities"]) == {
        "contradiction",
        "entailment",
        "neutral"
    }

    assert sum(
        result["probabilities"].values()
    ) == pytest.approx(1.0)


def test_empty_premise():
    classifier = NLIClassifier(
        model=FakeNLIModel([0.1, 0.8, 0.1])
    )

    with pytest.raises(ValueError):
        classifier.classify("", "Some claim")


def test_empty_hypothesis():
    classifier = NLIClassifier(
        model=FakeNLIModel([0.1, 0.8, 0.1])
    )

    with pytest.raises(ValueError):
        classifier.classify("Some evidence", "")


def test_invalid_input_type():
    classifier = NLIClassifier(
        model=FakeNLIModel([0.1, 0.8, 0.1])
    )

    with pytest.raises(TypeError):
        classifier.classify(123, "Some claim")


def test_invalid_model_output():
    classifier = NLIClassifier(
        model=FakeNLIModel([0.5, 0.5])
    )

    with pytest.raises(ValueError):
        classifier.classify(
            "Some evidence",
            "Some claim"
        )


def test_invalid_probability_sum():
    classifier = NLIClassifier(
        model=FakeNLIModel([0.2, 0.2, 0.2])
    )

    with pytest.raises(ValueError):
        classifier.classify(
            "Some evidence",
            "Some claim"
        )


def test_premise_and_hypothesis_order():
    model = FakeNLIModel([0.1, 0.8, 0.1])

    classifier = NLIClassifier(model=model)

    classifier.classify(
        "SOURCE EVIDENCE",
        "CHATBOT CLAIM"
    )

    assert model.received_pairs == [
        ("SOURCE EVIDENCE", "CHATBOT CLAIM")
    ]
