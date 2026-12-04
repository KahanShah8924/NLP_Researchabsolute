"""Single XLM-RoBERTa-base Multitask Architecture for Apple Silicon M2.

CRITICAL REQUIREMENT:
The entire project uses strictly ONE pretrained transformer model: xlm-roberta-base.
No second transformer is ever loaded or run.

Optimized for 8 GB Unified Memory:
- Singleton lazy loader ensures only one transformer instance exists in process RAM.
- PyTorch inference_mode() and eval() for minimal memory footprint.
- Apple Silicon MPS device acceleration with automatic CPU fallback.
- Small batch size (1-4) and max sequence length 128 tokens.
- Shared 768-dim encoder with modular task heads (Sentiment primary; Intent/NER extensible interfaces).
- Temperature scaling support for confidence calibration.
- Option to disable model loading (--no-model) for zero-memory testing.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import psutil
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

LOGGER = logging.getLogger(__name__)

# Canonical Label Order for Sentiment
SENTIMENT_LABELS = ["negative", "neutral", "positive"]
SENTIMENT_LABEL_TO_ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}
SENTIMENT_ID_TO_LABEL = {i: l for i, l in enumerate(SENTIMENT_LABELS)}


def get_optimal_device() -> torch.device:
    """Select Apple Silicon MPS if available and operational; otherwise CPU."""
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        try:
            # Smoke test allocation on MPS
            test_tensor = torch.zeros(1, device="mps")
            del test_tensor
            return torch.device("mps")
        except Exception as e:
            LOGGER.warning("MPS device test failed (%s). Falling back to CPU.", e)
            return torch.device("cpu")
    return torch.device("cpu")


class SentimentClassificationHead(nn.Module):
    """Lightweight classification head on top of shared 768-dim CLS embedding."""

    def __init__(self, hidden_dim: int = 768, num_classes: int = 3, dropout_prob: float = 0.1) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout_prob)
        self.out_proj = nn.Linear(hidden_dim, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))  # For calibration

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x / torch.clamp(self.temperature, min=0.01)


class IntentClassificationHead(nn.Module):
    """Extensible intent classification head sharing the same encoder backbone.

    Note: Active only when an intent dataset is provided.
    """

    def __init__(self, hidden_dim: int = 768, num_intents: int = 5) -> None:
        super().__init__()
        self.classifier = nn.Linear(hidden_dim, num_intents)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class NERClassificationHead(nn.Module):
    """Extensible token-level NER head sharing the same encoder backbone."""

    def __init__(self, hidden_dim: int = 768, num_tags: int = 9) -> None:
        super().__init__()
        self.classifier = nn.Linear(hidden_dim, num_tags)

    def forward(self, sequence_output: torch.Tensor) -> torch.Tensor:
        return self.classifier(sequence_output)


class SingleTransformerMultitask(nn.Module):
    """Unified single-transformer model hosting shared XLM-R backbone and task heads."""

    MODEL_IDENTIFIER = "xlm-roberta-base"

    def __init__(
        self,
        device: torch.device | None = None,
        max_length: int = 128,
        head_weights_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.device = device or get_optimal_device()
        self.max_length = max_length

        LOGGER.info("Loading single transformer backbone '%s' on %s...", self.MODEL_IDENTIFIER, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_IDENTIFIER)
        self.encoder = AutoModel.from_pretrained(self.MODEL_IDENTIFIER)

        # Primary operational task head: Sentiment
        self.sentiment_head = SentimentClassificationHead(hidden_dim=768, num_classes=len(SENTIMENT_LABELS))

        # Extensible task heads (reusing the same encoder backbone, 0 extra transformers)
        self.intent_head = IntentClassificationHead(hidden_dim=768, num_intents=5)
        self.ner_head = NERClassificationHead(hidden_dim=768, num_tags=9)

        # Load trained head weights if available
        if head_weights_path and Path(head_weights_path).exists():
            self.load_head_weights(head_weights_path)

        self.to(self.device)
        self.eval()

    def load_head_weights(self, path: str | Path) -> None:
        """Load trained sentiment head parameters."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if "sentiment_head" in checkpoint:
            self.sentiment_head.load_state_dict(checkpoint["sentiment_head"])
            LOGGER.info("Loaded trained sentiment head from %s", path)
        elif "state_dict" in checkpoint:
            self.sentiment_head.load_state_dict(checkpoint["state_dict"])
            LOGGER.info("Loaded trained head state_dict from %s", path)

    def save_head_weights(self, path: str | Path) -> None:
        """Save sentiment head parameters without re-saving the heavy base transformer."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "sentiment_head": self.sentiment_head.state_dict(),
                "temperature": float(self.sentiment_head.temperature.data.item()),
                "labels": SENTIMENT_LABELS,
                "timestamp": time.time(),
            },
            path,
        )
        LOGGER.info("Saved sentiment head weights to %s", path)

    def extract_cls(self, texts: list[str]) -> torch.Tensor:
        """Extract 768-dim CLS embeddings using the shared encoder."""
        inputs = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.encoder(**inputs)
            cls_repr = outputs.last_hidden_state[:, 0, :]
        return cls_repr

    def predict_sentiment_batch(self, texts: list[str], batch_size: int = 4) -> list[dict[str, Any]]:
        """Run batch inference with memory-safe small chunks."""
        self.eval()
        results: list[dict[str, Any]] = []

        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            inputs = self.tokenizer(
                chunk,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                outputs = self.encoder(**inputs)
                cls_repr = outputs.last_hidden_state[:, 0, :]
                logits = self.sentiment_head(cls_repr)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for text, prob in zip(chunk, probs):
                prob_dict = {SENTIMENT_ID_TO_LABEL[idx]: float(prob[idx]) for idx in range(len(SENTIMENT_LABELS))}
                pred_label = max(prob_dict, key=prob_dict.get)
                results.append({
                    "text": text,
                    "label": pred_label,
                    "confidence": float(prob_dict[pred_label]),
                    "probabilities": prob_dict,
                })

            if self.device.type == "mps":
                torch.mps.empty_cache()

        return results

    def predict_sentiment(self, text: str) -> dict[str, Any]:
        """Single sentence sentiment prediction."""
        res = self.predict_sentiment_batch([text], batch_size=1)
        return res[0]


# Global Process Singleton (Prevents duplicate transformer instances)
_GLOBAL_TRANSFORMER: SingleTransformerMultitask | None = None


def get_shared_transformer(
    head_weights_path: str | Path | None = "models/xlmr_sentiment_head.pt",
    disable_model: bool = False,
) -> SingleTransformerMultitask | None:
    """Return the single shared transformer instance in the process.

    If disable_model is True, returns None without allocating model memory.
    """
    global _GLOBAL_TRANSFORMER
    if disable_model:
        return None

    if _GLOBAL_TRANSFORMER is None:
        default_path = Path(head_weights_path) if head_weights_path else None
        _GLOBAL_TRANSFORMER = SingleTransformerMultitask(head_weights_path=default_path)

    return _GLOBAL_TRANSFORMER


def get_process_memory_mb() -> float:
    """Return current Python process RSS memory in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)
