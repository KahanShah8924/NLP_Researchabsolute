"""Lightweight Evidence Fusion and Confidence Calibration.

Synthesizes single-transformer model probabilities with persistent memory evidence.
Avoids arbitrary overrides; applies transparent confidence weighting and records disagreements.
Provides Expected Calibration Error (ECE) and Brier Score metrics.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CalibratedDecision:
    """Outcome of calibrated evidence fusion."""

    text: str
    base_model_label: str
    base_model_confidence: float
    base_model_probs: dict[str, float]
    fused_label: str
    fused_confidence: float
    fused_probs: dict[str, float]
    decision_mode: str  # 'model_retained', 'memory_reinforced', 'validated_override', 'disagreement_recorded'
    memory_relevance: float
    top_memory_provenance: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE).

    probs: (N, C) probability distribution
    labels: (N,) ground truth class indices
    """
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(labels)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray, n_classes: int = 3) -> float:
    """Compute multi-class Brier Score (lower is better, 0 is perfect)."""
    one_hot = np.zeros_like(probs)
    for i, l in enumerate(labels):
        one_hot[i, l] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))


class EvidenceFusionEngine:
    """Transparent Evidence Fusion between Single XLM-R and Persistent Memory."""

    # Validation status reliability weights
    STATUS_WEIGHTS = {
        "probe_gold": 0.95,
        "user_corrected": 0.90,
        "expert_validated": 0.85,
        "user_confirmed": 0.70,
        "bootstrap": 0.60,
    }

    OVERRIDE_SIMILARITY_THRESHOLD = 0.80  # Strict similarity needed to override model

    def fuse(
        self,
        text: str,
        model_prediction: dict[str, Any],
        retrieved_memories: list[dict[str, Any]],
        labels: Sequence[str] = ("negative", "neutral", "positive"),
    ) -> CalibratedDecision:
        """Combine model probability distribution with retrieved memory evidence."""
        base_label = model_prediction["label"]
        base_conf = float(model_prediction["confidence"])
        base_probs = dict(model_prediction["probabilities"])

        if not retrieved_memories:
            return CalibratedDecision(
                text=text,
                base_model_label=base_label,
                base_model_confidence=round(base_conf, 4),
                base_model_probs={k: round(v, 4) for k, v in base_probs.items()},
                fused_label=base_label,
                fused_confidence=round(base_conf, 4),
                fused_probs={k: round(v, 4) for k, v in base_probs.items()},
                decision_mode="model_retained",
                memory_relevance=0.0,
                top_memory_provenance="none",
                explanation=f"No matching memory found. Retained base model prediction '{base_label}' ({base_conf:.1%}).",
            )

        top_mem = retrieved_memories[0]
        rec = top_mem["record"]
        sim = float(top_mem["similarity"])
        status = rec.validation_status
        mem_label = rec.label
        status_weight = self.STATUS_WEIGHTS.get(status, 0.50)
        relevance = round(sim * status_weight, 3)

        # 1. Agreement between Model and Memory
        if mem_label == base_label:
            # Memory reinforces model confidence
            boost = 0.25 * relevance
            adjusted_probs = dict(base_probs)
            adjusted_probs[base_label] = min(0.99, adjusted_probs[base_label] + boost)
            # Re-normalize
            total = sum(adjusted_probs.values())
            fused_probs = {k: round(v / total, 4) for k, v in adjusted_probs.items()}
            fused_conf = fused_probs[base_label]

            return CalibratedDecision(
                text=text,
                base_model_label=base_label,
                base_model_confidence=round(base_conf, 4),
                base_model_probs={k: round(v, 4) for k, v in base_probs.items()},
                fused_label=base_label,
                fused_confidence=round(fused_conf, 4),
                fused_probs=fused_probs,
                decision_mode="memory_reinforced",
                memory_relevance=relevance,
                top_memory_provenance=rec.provenance,
                explanation=(
                    f"Model prediction '{base_label}' ({base_conf:.1%}) was reinforced by "
                    f"memory record ({rec.provenance}, status '{status}', sim {sim:.0%}). "
                    f"Confidence calibrated to {fused_conf:.1%}."
                ),
            )

        # 2. Disagreement Case
        # Strict rule: Only override if high similarity AND high status weight
        if sim >= self.OVERRIDE_SIMILARITY_THRESHOLD and status in ("probe_gold", "user_corrected"):
            # Validated override
            adjusted_probs = dict(base_probs)
            transfer_mass = min(0.60, 0.50 * relevance)
            adjusted_probs[base_label] = max(0.01, adjusted_probs[base_label] - transfer_mass)
            adjusted_probs[mem_label] = adjusted_probs.get(mem_label, 0.0) + transfer_mass

            total = sum(adjusted_probs.values())
            fused_probs = {k: round(v / total, 4) for k, v in adjusted_probs.items()}
            fused_label = max(fused_probs, key=fused_probs.get)

            return CalibratedDecision(
                text=text,
                base_model_label=base_label,
                base_model_confidence=round(base_conf, 4),
                base_model_probs={k: round(v, 4) for k, v in base_probs.items()},
                fused_label=fused_label,
                fused_confidence=round(fused_probs[fused_label], 4),
                fused_probs=fused_probs,
                decision_mode="validated_override",
                memory_relevance=relevance,
                top_memory_provenance=rec.provenance,
                explanation=(
                    f"Validated Memory Override: Base model predicted '{base_label}' ({base_conf:.1%}), "
                    f"but exact/high-similarity validated record ({rec.provenance}, status '{status}', "
                    f"sim {sim:.0%}) confirmed '{mem_label}'. Adjusted verdict to '{fused_label}'."
                ),
            )
        else:
            # Conservative: Retain original model prediction, but record disagreement explicitly!
            return CalibratedDecision(
                text=text,
                base_model_label=base_label,
                base_model_confidence=round(base_conf, 4),
                base_model_probs={k: round(v, 4) for k, v in base_probs.items()},
                fused_label=base_label,
                fused_confidence=round(base_conf, 4),
                fused_probs={k: round(v, 4) for k, v in base_probs.items()},
                decision_mode="disagreement_recorded",
                memory_relevance=relevance,
                top_memory_provenance=rec.provenance,
                explanation=(
                    f"Model predicted '{base_label}' ({base_conf:.1%}), while retrieved memory suggested "
                    f"'{mem_label}' (sim {sim:.0%}, status '{status}'). Similarity did not meet validated "
                    f"override threshold ({self.OVERRIDE_SIMILARITY_THRESHOLD:.0%}). Retained model prediction "
                    f"and recorded contextual disagreement."
                ),
            )
