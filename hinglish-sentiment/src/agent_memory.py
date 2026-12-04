"""Agentic Memory and Knowledge Reasoning Engine for Code-Mixed Sentiment Analysis.

This module provides persistent episodic memory, a semantic slang/lexicon memory bank,
k-NN similarity retrieval, and Bayesian knowledge-fusion reasoning.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.data_loader import load_config
from src.predict import load_predictor, predict_text
from src.preprocessing import clean_text


COMMON_HINDI_STOPWORDS = {
    "hai", "hain", "tha", "the", "thi", "mera", "meri", "mere", "tera", "teri",
    "tere", "kya", "kyu", "kyun", "kaise", "kab", "kaha", "kahan", "nahi", "nahin",
    "aur", "ya", "par", "lekin", "magar", "bhi", "bahut", "bohot", "zyada", "kam",
    "ek", "do", "kuch", "sab", "yeh", "ye", "woh", "wo", "ka", "ki", "ke", "ko",
    "se", "mein", "me", "ne", "tak", "bhai", "yaar", "ab", "jab", "tab", "kar",
    "karna", "karo", "raha", "rahe", "rahi", "hoga", "hogi", "hoge", "apna", "apne",
    "apni", "hoga", "liye", "saath", "baad", "pehle", "gaya", "gaye", "gayi", "toh"
}

COMMON_ENGLISH_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for",
    "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", "by",
    "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", "one", "all",
    "would", "there", "their", "what", "so", "up", "out", "if", "about", "who", "get",
    "which", "go", "me", "when", "make", "can", "like", "time", "no", "just", "him",
    "know", "take", "people", "into", "year", "your", "good", "some", "could", "them",
    "see", "other", "than", "then", "now", "look", "only", "come", "its", "over", "think",
    "also", "back", "after", "use", "two", "how", "our", "work", "first", "well", "way",
    "even", "new", "want", "because", "any", "these", "give", "day", "most", "us",
    "is", "am", "are", "was", "were", "been", "has", "had", "very", "movie", "film",
    "phone", "delivery", "quality", "service", "acting", "story", "song", "food",
    "screen", "camera", "battery", "display", "update", "app", "worst", "best", "bad",
    "great", "amazing", "super", "slow", "fast", "cheap", "expensive", "waste"
}

# Default curated slang lexicon for Hinglish/English code-mixed sentiment
BOOTSTRAP_SLANG: dict[str, dict[str, Any]] = {
    "jhakkas": {"label": "positive", "weight": 0.85, "notes": "Bambaiya slang for fantastic/awesome"},
    "mast": {"label": "positive", "weight": 0.80, "notes": "Colloquial for great, fun, or lovely"},
    "paisa vasool": {"label": "positive", "weight": 0.90, "notes": "Full value for money, highly positive"},
    "faadu": {"label": "positive", "weight": 0.85, "notes": "Slang for mind-blowing or exceptional"},
    "lajawab": {"label": "positive", "weight": 0.80, "notes": "Incomparable / superb"},
    "zabardast": {"label": "positive", "weight": 0.80, "notes": "Tremendous / fantastic"},
    "badiya": {"label": "positive", "weight": 0.80, "notes": "Colloquial for very good / great"},
    "shandar": {"label": "positive", "weight": 0.85, "notes": "Magnificent / splendid"},
    "ekdum first class": {"label": "positive", "weight": 0.85, "notes": "Top-tier quality"},
    "lit": {"label": "positive", "weight": 0.75, "notes": "Gen-Z slang for exciting/excellent"},
    "wah": {"label": "positive", "weight": 0.75, "notes": "Exclamation of praise / appreciation"},
    "wahh": {"label": "positive", "weight": 0.75, "notes": "Exclamation of delight / praise"},
    "blessed": {"label": "positive", "weight": 0.80, "notes": "Gratitude / positive wish"},
    "gud": {"label": "positive", "weight": 0.75, "notes": "Short for good"},
    "awesome": {"label": "positive", "weight": 0.85, "notes": "Highly positive"},
    "congrats": {"label": "positive", "weight": 0.80, "notes": "Congratulatory positive"},
    "mubarak": {"label": "positive", "weight": 0.85, "notes": "Congratulations / auspicious"},
    "bakwas": {"label": "negative", "weight": 0.85, "notes": "Nonsense, rubbish, or trash"},
    "chindi": {"label": "negative", "weight": 0.75, "notes": "Cheap, stingy, or substandard quality"},
    "ghanta": {"label": "negative", "weight": 0.80, "notes": "Sarcastic negation / worthless"},
    "tatti": {"label": "negative", "weight": 0.90, "notes": "Vulgar colloquial for terrible/disgusting"},
    "bekar": {"label": "negative", "weight": 0.75, "notes": "Useless, poor quality, or ruined"},
    "ganda": {"label": "negative", "weight": 0.70, "notes": "Bad, dirty, or unpleasant"},
    "mood kharab": {"label": "negative", "weight": 0.80, "notes": "Ruined mood / frustrating"},
    "paisa barbad": {"label": "negative", "weight": 0.90, "notes": "Complete waste of money"},
    "bogus": {"label": "negative", "weight": 0.75, "notes": "Fake or awful"},
    "kamina": {"label": "negative", "weight": 0.85, "notes": "Derogatory insult / despicable"},
    "kutta": {"label": "negative", "weight": 0.85, "notes": "Derogatory insult"},
    "kutto": {"label": "negative", "weight": 0.85, "notes": "Derogatory plural insult"},
    "sale": {"label": "negative", "weight": 0.75, "notes": "Colloquial aggressive pejorative"},
    "chor": {"label": "negative", "weight": 0.85, "notes": "Thief / corrupt"},
    "fake": {"label": "negative", "weight": 0.80, "notes": "Inauthentic / deceitful"},
    "ghatiya": {"label": "negative", "weight": 0.85, "notes": "Low grade / terrible quality"},
    "hate": {"label": "negative", "weight": 0.85, "notes": "Strong aversion"},
    "chutiya": {"label": "negative", "weight": 0.90, "notes": "Strong vulgar insult"},
    "timepass": {"label": "neutral", "weight": 0.65, "notes": "Average casual entertainment, neither good nor bad"},
    "theek thaak": {"label": "neutral", "weight": 0.75, "notes": "Mediocre / so-so / passable"},
    "kaam chalau": {"label": "neutral", "weight": 0.70, "notes": "Bare minimum functional, mediocre"},
    "average": {"label": "neutral", "weight": 0.60, "notes": "Ordinary / standard"},
    "normal": {"label": "neutral", "weight": 0.50, "notes": "Normal / baseline expectation"},
}


@dataclass
class MemoryEpisode:
    """A remembered interaction episode stored in agent persistent memory."""

    id: str
    raw_text: str
    cleaned_text: str
    label: str
    confidence: float
    source: str  # 'user_confirmed', 'user_corrected', 'active_learning', 'bootstrap'
    notes: str = ""
    timestamp: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    language_breakdown: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEpisode:
        return cls(
            id=data.get("id", uuid.uuid4().hex[:10]),
            raw_text=data.get("raw_text", ""),
            cleaned_text=data.get("cleaned_text", ""),
            label=data.get("label", "neutral"),
            confidence=float(data.get("confidence", 0.5)),
            source=data.get("source", "user_confirmed"),
            notes=data.get("notes", ""),
            timestamp=data.get("timestamp", datetime.datetime.now().isoformat()),
            language_breakdown=data.get("language_breakdown", {}),
        )


@dataclass
class SlangEntry:
    """A semantic lexicon memory entry for domain/slang phrases."""

    phrase: str
    label: str  # 'positive', 'negative', 'neutral'
    weight: float = 0.8  # Influence strength 0.0 - 1.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlangEntry:
        return cls(
            phrase=data["phrase"],
            label=data.get("label", "neutral"),
            weight=float(data.get("weight", 0.8)),
            notes=data.get("notes", ""),
        )


@dataclass
class AgentThoughtTrace:
    """Detailed reasoning trace of the Agentic AI decision process."""

    input_text: str
    cleaned_text: str
    perception: dict[str, Any]
    recalled_episodes: list[dict[str, Any]]
    recalled_slang: list[dict[str, Any]]
    base_model_prediction: dict[str, Any]
    knowledge_adjusted_probabilities: dict[str, float]
    final_label: str
    final_confidence: float
    decision_source: str  # 'model_aligned', 'memory_override', 'memory_reinforced', 'slang_dominant'
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _char_ngram_set(text: str, n: int = 3) -> set[str]:
    """Extract character n-grams for fast fuzzy similarity matching."""
    padded = f"  {text}  "
    return {padded[i : i + n] for i in range(len(padded) - n + 1)}


def compute_text_similarity(s1: str, s2: str) -> float:
    """Compute hybrid Jaccard similarity across token and character 3-grams."""
    if not s1 or not s2:
        return 0.0
    s1_lower = s1.lower().strip()
    s2_lower = s2.lower().strip()
    if s1_lower == s2_lower:
        return 1.0

    # Token overlap (Jaccard)
    t1 = set(re.findall(r"\w+", s1_lower))
    t2 = set(re.findall(r"\w+", s2_lower))
    token_sim = len(t1 & t2) / max(len(t1 | t2), 1)

    # Char 3-gram overlap (robust to spelling variations & code-mixing typos)
    c1 = _char_ngram_set(s1_lower, 3)
    c2 = _char_ngram_set(s2_lower, 3)
    char_sim = len(c1 & c2) / max(len(c1 | c2), 1)

    return 0.4 * token_sim + 0.6 * char_sim


def detect_code_mixing(text: str) -> dict[str, float]:
    """Estimate language breakdown: English vs Romanized Hindi vs Emojis/Symbols."""
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not tokens:
        return {"english_ratio": 0.0, "hindi_ratio": 0.0, "other_ratio": 1.0}

    en_count = sum(1 for t in tokens if t in COMMON_ENGLISH_WORDS)
    hi_count = sum(1 for t in tokens if t in COMMON_HINDI_STOPWORDS)
    other_count = len(tokens) - (en_count + hi_count)

    total = len(tokens)
    return {
        "english_ratio": round(en_count / total, 3),
        "hindi_ratio": round(hi_count / total, 3),
        "mixed_or_slang_ratio": round(max(0, other_count) / total, 3),
        "total_words": total,
    }


class AgentMemoryEngine:
    """Persistent Agentic Memory and Reasoning Engine."""

    DEFAULT_STORE = Path("data/agent_knowledge_base.json")

    def __init__(self, storage_path: str | Path | None = None) -> None:
        self.storage_path = Path(storage_path) if storage_path else self.DEFAULT_STORE
        self.episodes: list[MemoryEpisode] = []
        self.slang_lexicon: dict[str, SlangEntry] = {}
        self.load()

    def bootstrap_default_knowledge(self) -> None:
        """Seed the agent with starter Hinglish slang and foundational episodes."""
        for phrase, info in BOOTSTRAP_SLANG.items():
            if phrase not in self.slang_lexicon:
                self.slang_lexicon[phrase] = SlangEntry(
                    phrase=phrase,
                    label=info["label"],
                    weight=info["weight"],
                    notes=info["notes"],
                )

        # Seed foundational representative cases
        sample_cases = [
            ("movie ekdum mast thi paisa vasool", "positive", 0.95, "bootstrap", "Clear positive with strong Hindi idioms"),
            ("service bahut slow thi mood kharab ho gaya", "negative", 0.95, "bootstrap", "Negative service complaint with Hindi idiom"),
            ("product theek thaak hai kuch khas nahi", "neutral", 0.90, "bootstrap", "Ambivalent so-so neutral review"),
            ("bhai camera zabardast hai but battery bekar hai", "neutral", 0.80, "bootstrap", "Mixed positive camera and negative battery canceling out"),
            ("ye update bilkul bakwas aur chindi nikla", "negative", 0.95, "bootstrap", "Heavy slang negative review"),
            ("superb quality maza aa gaya yaar", "positive", 0.95, "bootstrap", "Positive excitement"),
        ]
        for raw, label, conf, src, note in sample_cases:
            cleaned = clean_text(raw, {"lowercase": True, "normalize_repeated_characters": True})
            if not any(ep.raw_text.strip().lower() == raw.lower() for ep in self.episodes):
                ep = MemoryEpisode(
                    id=uuid.uuid4().hex[:8],
                    raw_text=raw,
                    cleaned_text=cleaned,
                    label=label,
                    confidence=conf,
                    source=src,
                    notes=note,
                    language_breakdown=detect_code_mixing(raw),
                )
                self.episodes.append(ep)

    def load(self) -> None:
        """Load persistent memory from JSON file if available."""
        if not self.storage_path.exists():
            self.bootstrap_default_knowledge()
            self.save()
            return

        try:
            with self.storage_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            self.episodes = [MemoryEpisode.from_dict(item) for item in data.get("episodes", [])]
            self.slang_lexicon = {
                item["phrase"]: SlangEntry.from_dict(item)
                for item in data.get("slang_lexicon", [])
            }
            # If empty, add defaults
            if not self.slang_lexicon:
                self.bootstrap_default_knowledge()
                self.save()
        except Exception:
            # Fallback to defaults on corrupted file
            self.bootstrap_default_knowledge()
            self.save()

    def save(self) -> None:
        """Persist memory state to disk."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "last_updated": datetime.datetime.now().isoformat(),
            "stats": {
                "total_episodes": len(self.episodes),
                "total_slang": len(self.slang_lexicon),
                "user_corrected_count": sum(1 for ep in self.episodes if ep.source == "user_corrected"),
            },
            "episodes": [ep.to_dict() for ep in self.episodes],
            "slang_lexicon": [entry.to_dict() for entry in self.slang_lexicon.values()],
        }
        with self.storage_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def retrieve_similar_episodes(self, query_text: str, top_k: int = 3, threshold: float = 0.35) -> list[dict[str, Any]]:
        """Retrieve top-K most similar historical episodes using hybrid n-gram matching."""
        if not self.episodes or not query_text:
            return []

        scored: list[tuple[float, MemoryEpisode]] = []
        for ep in self.episodes:
            score = max(
                compute_text_similarity(query_text, ep.raw_text),
                compute_text_similarity(query_text, ep.cleaned_text),
            )
            # Give higher priority to human-verified or corrected episodes
            if ep.source == "user_corrected":
                score = min(1.0, score * 1.15)
            if score >= threshold:
                scored.append((score, ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for sim, ep in scored[:top_k]:
            results.append({
                "episode_id": ep.id,
                "similarity": round(sim, 3),
                "raw_text": ep.raw_text,
                "label": ep.label,
                "source": ep.source,
                "notes": ep.notes,
                "timestamp": ep.timestamp,
            })
        return results

    def match_slang(self, text: str) -> list[dict[str, Any]]:
        """Identify any known slang or vernacular phrases from the semantic lexicon."""
        normalized = f" {text.lower()} "
        cleaned_norm = re.sub(r"[^\w\s]", " ", normalized)
        matched = []
        for phrase, entry in self.slang_lexicon.items():
            pattern = rf"(?:\b|\s){re.escape(phrase.lower())}(?:\b|\s)"
            if re.search(pattern, normalized) or re.search(pattern, cleaned_norm):
                matched.append({
                    "phrase": entry.phrase,
                    "label": entry.label,
                    "weight": entry.weight,
                    "notes": entry.notes,
                })
        return matched

    def analyze_and_reason(
        self,
        raw_text: str,
        predictor: dict[str, Any],
        config_path: str | Path = "config.yaml",
    ) -> AgentThoughtTrace:
        """Execute the full agentic perception-retrieval-inference-synthesis loop."""
        config = load_config(config_path)
        labels = list(config["label_order"])  # [negative, neutral, positive]
        cleaned = clean_text(raw_text, config["preprocessing"])

        # 1. Perception
        lang_stats = detect_code_mixing(raw_text)

        # 2. Base Model Prediction
        base_pred = predict_text(raw_text, predictor, config_path)
        base_probs = dict(base_pred.probabilities)

        # 3. Knowledge Retrieval
        recalled_episodes = self.retrieve_similar_episodes(cleaned, top_k=3, threshold=0.28)
        recalled_slang = self.match_slang(raw_text)
        cleaned_slang = self.match_slang(cleaned)
        seen_phrases = {s["phrase"] for s in recalled_slang}
        for s in cleaned_slang:
            if s["phrase"] not in seen_phrases:
                recalled_slang.append(s)
                seen_phrases.add(s["phrase"])

        # 4. Agentic Knowledge Fusion
        # Log-odds Bayesian adjustment based on memory
        log_p = {lbl: math.log(max(base_probs.get(lbl, 1e-4), 1e-4)) for lbl in labels}

        # Influence from similar episodes
        episode_influence = {lbl: 0.0 for lbl in labels}
        for ep_info in recalled_episodes:
            sim = ep_info["similarity"]
            lbl = ep_info["label"]
            # Multiplier for user-corrected cases is significantly higher
            mult = 2.5 if ep_info["source"] == "user_corrected" else 1.5
            episode_influence[lbl] += sim * mult

        # Influence from semantic slang lexicon
        slang_influence = {lbl: 0.0 for lbl in labels}
        for s in recalled_slang:
            lbl = s["label"]
            slang_influence[lbl] += s["weight"] * 1.8

        # Combine signals into final posterior
        for lbl in labels:
            log_p[lbl] += episode_influence[lbl] + slang_influence[lbl]

        # Softmax normalization
        max_log = max(log_p.values())
        exp_vals = {lbl: math.exp(log_p[lbl] - max_log) for lbl in labels}
        denom = sum(exp_vals.values())
        adjusted_probs = {lbl: round(exp_vals[lbl] / denom, 4) for lbl in labels}

        final_label = max(adjusted_probs, key=adjusted_probs.get)
        final_conf = adjusted_probs[final_label]

        # 5. Formulate Agentic Explanation & Decision Logic
        base_label = base_pred.label
        if base_label == final_label and (recalled_episodes or recalled_slang):
            decision_source = "memory_reinforced"
            explanation = (
                f"Base model predicted '{base_label}' ({base_pred.confidence:.1%}). "
                f"Past knowledge reinforced this decision with {len(recalled_episodes)} matching memory case(s) "
                f"and {len(recalled_slang)} recognized slang term(s). Confidence adjusted to {final_conf:.1%}."
            )
        elif base_label != final_label:
            decision_source = "memory_override"
            top_source = "user-corrected episode" if any(e["source"] == "user_corrected" for e in recalled_episodes) else "slang lexicon"
            explanation = (
                f"Agent OVERRODE base model! Base model predicted '{base_label}' ({base_pred.confidence:.1%}), "
                f"but past memory recalled {top_source} pointing to '{final_label}'. "
                f"Updated to '{final_label}' ({final_conf:.1%})."
            )
        elif recalled_slang:
            decision_source = "slang_dominant"
            matched_terms = ", ".join(f"'{s['phrase']}' ({s['label']})" for s in recalled_slang)
            explanation = f"Classified as '{final_label}' guided by recognized slang: {matched_terms}."
        else:
            decision_source = "model_aligned"
            explanation = (
                f"No strongly matching past memory was found for this unknown text. "
                f"Classified purely via base classifier as '{final_label}' with {final_conf:.1%} confidence."
            )

        return AgentThoughtTrace(
            input_text=raw_text,
            cleaned_text=cleaned,
            perception=lang_stats,
            recalled_episodes=recalled_episodes,
            recalled_slang=recalled_slang,
            base_model_prediction={
                "label": base_pred.label,
                "confidence": round(base_pred.confidence, 4),
                "probabilities": {k: round(v, 4) for k, v in base_pred.probabilities.items()},
            },
            knowledge_adjusted_probabilities=adjusted_probs,
            final_label=final_label,
            final_confidence=round(final_conf, 4),
            decision_source=decision_source,
            explanation=explanation,
        )

    def remember_feedback(
        self,
        raw_text: str,
        label: str,
        source: str = "user_confirmed",
        notes: str = "",
        confidence: float = 0.98,
    ) -> MemoryEpisode:
        """Store an interaction or user correction into persistent memory."""
        cleaned = clean_text(raw_text, {"lowercase": True, "normalize_repeated_characters": True})
        # Check if an identical text already exists
        existing = next((ep for ep in self.episodes if ep.raw_text.strip().lower() == raw_text.strip().lower()), None)
        if existing:
            existing.label = label
            existing.source = source
            existing.notes = notes
            existing.confidence = confidence
            existing.timestamp = datetime.datetime.now().isoformat()
            self.save()
            return existing

        episode = MemoryEpisode(
            id=uuid.uuid4().hex[:8],
            raw_text=raw_text,
            cleaned_text=cleaned,
            label=label,
            confidence=confidence,
            source=source,
            notes=notes,
            language_breakdown=detect_code_mixing(raw_text),
        )
        self.episodes.append(episode)
        self.save()
        return episode

    def teach_slang(self, phrase: str, label: str, weight: float = 0.85, notes: str = "") -> SlangEntry:
        """Directly teach the agent a new slang phrase or idiom."""
        phrase_clean = phrase.strip().lower()
        entry = SlangEntry(phrase=phrase_clean, label=label, weight=weight, notes=notes)
        self.slang_lexicon[phrase_clean] = entry
        self.save()
        return entry

    def delete_episode(self, episode_id: str) -> bool:
        """Remove a memory episode by ID."""
        initial_len = len(self.episodes)
        self.episodes = [ep for ep in self.episodes if ep.id != episode_id]
        if len(self.episodes) < initial_len:
            self.save()
            return True
        return False

    def delete_slang(self, phrase: str) -> bool:
        """Remove a slang entry."""
        phrase_clean = phrase.strip().lower()
        if phrase_clean in self.slang_lexicon:
            del self.slang_lexicon[phrase_clean]
            self.save()
            return True
        return False

    def get_stats(self) -> dict[str, Any]:
        """Return memory engine health and capacity metrics."""
        return {
            "total_episodes": len(self.episodes),
            "user_corrected": sum(1 for ep in self.episodes if ep.source == "user_corrected"),
            "user_confirmed": sum(1 for ep in self.episodes if ep.source == "user_confirmed"),
            "bootstrap_cases": sum(1 for ep in self.episodes if ep.source == "bootstrap"),
            "total_slang_entries": len(self.slang_lexicon),
            "storage_file": str(self.storage_path),
        }
