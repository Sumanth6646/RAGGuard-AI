
from functools import lru_cache

import numpy as np


DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"

# Exact output order documented by the model.
LABELS = [
    "contradiction",
    "entailment",
    "neutral"
]


@lru_cache(maxsize=1)
def get_nli_model(model_name: str = DEFAULT_NLI_MODEL):
    """
    Load and cache the pretrained DeBERTa NLI model.
    """

    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        model_name,
        max_length=512
    )


class NLIClassifier:
    """
    Classify the relationship between source evidence
    and a chatbot-generated claim.
    """

    def __init__(self, model=None):
        # Inject a model during testing or load the real
        # model lazily during actual inference.
        self.model = model

    def _get_model(self):
        if self.model is None:
            self.model = get_nli_model()

        return self.model

    def classify(
        self,
        premise: str,
        hypothesis: str
    ) -> dict:
        """
        Premise: Retrieved evidence from source documents.
        Hypothesis: Chatbot-generated claim.

        Returns class probabilities and the predicted label.
        """

        if not isinstance(premise, str):
            raise TypeError("Premise must be a string.")

        if not isinstance(hypothesis, str):
            raise TypeError("Hypothesis must be a string.")

        if not premise.strip():
            raise ValueError("Premise cannot be empty.")

        if not hypothesis.strip():
            raise ValueError("Hypothesis cannot be empty.")

        model = self._get_model()

        scores = model.predict(
            [(premise.strip(), hypothesis.strip())],
            apply_softmax=True
        )

        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        if scores.shape[0] != 3:
            raise ValueError(
                "NLI model must return exactly three scores."
            )

        if not np.isfinite(scores).all():
            raise ValueError("NLI scores contain invalid values.")

        if np.any(scores < 0) or np.any(scores > 1):
            raise ValueError("NLI probabilities must be between 0 and 1.")

        if not np.isclose(scores.sum(), 1.0, atol=1e-3):
            raise ValueError(
                "NLI probabilities must sum to approximately 1."
            )

        predicted_index = int(np.argmax(scores))

        probabilities = {
            label: float(scores[index])
            for index, label in enumerate(LABELS)
        }

        return {
            "label": LABELS[predicted_index],
            "confidence": float(scores[predicted_index]),
            "probabilities": probabilities
        }
