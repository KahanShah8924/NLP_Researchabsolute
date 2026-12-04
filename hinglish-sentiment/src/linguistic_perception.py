"""Lightweight Linguistic Perception for Gujarati-English & Hindi-English Code-Mixed Text.

Provides zero-overhead lexical analysis, approximate Code-Mixing Index (CMI) estimation,
and Romanized spelling variation extraction without loading a second neural model.

LIMITATIONS:
These estimates rely on curated vocabulary heuristics and regex character patterns.
They do not provide gold-standard token-level Language Identification (LID) or syntactic
dependency parsing. They are intended solely as low-overhead feature extractors for
downstream model context and evidence fusion on memory-constrained systems (e.g., Apple M2).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any


# Core Gujarati Romanized markers and frequent functional/sentiment words
GUJARATI_LEXICAL_MARKERS = {
    # Verb copulas & auxiliary markers
    "chhe", "chho", "chhu", "chhi", "che", "cho", "nathi", "nthi", "hati", "hatu", "hata",
    "thay", "thase", "thayu", "karyu", "karish", "kari", "didhi", "didho", "jaish",
    "aavi", "aavyo", "aavse", "jamva", "joie", "joyu",
    # Pronouns & demonstratives
    "kem", "tame", "tamaru", "tamari", "mane", "maru", "mari", "maro", "aa", "te", "pelu",
    "pela", "ene", "hu", "ame", "aapne", "su", "shu", "kai", "kain",
    # Conjunctions & prepositions
    "ane", "pan", "ne", "ke", "pachi", "mate", "sathe", "par", "thi", "ma", "nu", "ni", "no", "na",
    # Adverbs & qualifiers
    "aaje", "kaale", "haji", "tyare", "jyare", "kemne", "bau", "bahu", "thodu", "saru", "sara",
    "maja", "manas", "vat", "vaat", "sanjo", "sanje", "ghare", "baporet", "dost",
    # Idiomatic sentiment tokens
    "saras", "mast", "badhu", "khas", "khot", "bhul", "fari", "barabar"
}

# Core Hindi Romanized functional/sentiment markers
HINDI_LEXICAL_MARKERS = {
    "hai", "hain", "tha", "the", "thi", "mera", "meri", "mere", "tera", "teri", "tere",
    "kya", "kyu", "kyun", "kaise", "kab", "kaha", "kahan", "nahi", "nahin", "nhi",
    "aur", "ya", "par", "lekin", "magar", "bhi", "bahut", "bohot", "zyada", "kam",
    "ek", "do", "kuch", "sab", "yeh", "ye", "woh", "wo", "ka", "ki", "ke", "ko",
    "se", "mein", "me", "ne", "tak", "bhai", "yaar", "ab", "jab", "tab", "kar",
    "karna", "karo", "raha", "rahe", "rahi", "hoga", "hogi", "hoge", "apna", "apne",
    "liye", "saath", "baad", "pehle", "gaya", "gaye", "gayi", "toh"
}

# Common English vocabulary baseline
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
    "great", "amazing", "super", "slow", "fast", "cheap", "expensive", "waste", "report",
    "office", "meeting", "attend", "weather", "train", "late", "submit", "today", "today's"
}

# Typical Romanized Indic Consonant Digraphs & Alternations
ROMANIZED_DIGRAPHS = ("kh", "gh", "ch", "chh", "jh", "th", "dh", "bh", "sh", "ph", "zh")


@dataclass(frozen=True)
class SpellingFeatures:
    """Detected informal Romanized spelling patterns and variants."""

    has_elongated_vowels: bool
    elongated_tokens: list[str]
    has_digraphs: bool
    digraph_counts: dict[str, int]
    has_v_w_alternation: bool
    has_ph_f_alternation: bool
    has_contracted_negation: bool  # e.g., 'nthi' or 'nhi' instead of 'nathi' / 'nahi'
    has_che_chhe_alternation: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LinguisticProfile:
    """Estimated linguistic properties of input text."""

    raw_text: str
    token_count: int
    char_count: int
    gujarati_ratio: float
    hindi_ratio: float
    english_ratio: float
    other_ratio: float
    approx_cmi: float  # Estimated Code-Mixing Index [0.0 - 1.0]
    dominant_language: str
    spelling: SpellingFeatures

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


def extract_spelling_features(text: str) -> SpellingFeatures:
    """Detect informal Romanized orthographic variations in text."""
    lower = text.lower()
    tokens = re.findall(r"[a-z]+", lower)

    # 1. Elongated vowels (e.g. 'sooo', 'mastttt', 'haaaan', 'bauuu')
    elongated = [t for t in tokens if re.search(r"(.)\1{2,}", t)]

    # 2. Indic Digraph distribution
    digraph_counts: dict[str, int] = {}
    for d in ROMANIZED_DIGRAPHS:
        c = lower.count(d)
        if c > 0:
            digraph_counts[d] = c

    # 3. v/w and ph/f alternations
    has_vw = bool(re.search(r"\b(?:viswas|vishwas|wishwas|video|wideo|vibe|wibe|wapas|vapas)\b", lower))
    has_phf = bool(re.search(r"\b(?:phir|fir|phone|fone|faadu|phaadu|film|philm)\b", lower))

    # 4. Negation contractions (nthi, nhi)
    has_contracted_negation = bool(re.search(r"\b(?:nthi|nhi|nhn|mtt)\b", lower))

    # 5. Gujarati chhe vs che alternation
    has_che_chhe = bool(re.search(r"\b(?:chhe|che|chho|cho)\b", lower))

    return SpellingFeatures(
        has_elongated_vowels=len(elongated) > 0,
        elongated_tokens=elongated[:5],
        has_digraphs=len(digraph_counts) > 0,
        digraph_counts=digraph_counts,
        has_v_w_alternation=has_vw,
        has_ph_f_alternation=has_phf,
        has_contracted_negation=has_contracted_negation,
        has_che_chhe_alternation=has_che_chhe,
    )


def analyze_linguistic_profile(text: str) -> LinguisticProfile:
    """Perform lightweight lexical language estimation and code-mixing analysis.

    Notice: This is a fast heuristic estimator (0 parameters, <0.2ms latency).
    It is not a neural language identifier.
    """
    if not text or not text.strip():
        return LinguisticProfile(
            raw_text="",
            token_count=0,
            char_count=0,
            gujarati_ratio=0.0,
            hindi_ratio=0.0,
            english_ratio=0.0,
            other_ratio=0.0,
            approx_cmi=0.0,
            dominant_language="unknown",
            spelling=extract_spelling_features(""),
        )

    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    total_tokens = len(tokens)
    if total_tokens == 0:
        return LinguisticProfile(
            raw_text=text,
            token_count=0,
            char_count=len(text),
            gujarati_ratio=0.0,
            hindi_ratio=0.0,
            english_ratio=0.0,
            other_ratio=1.0,
            approx_cmi=0.0,
            dominant_language="other",
            spelling=extract_spelling_features(text),
        )

    guj_count = sum(1 for t in tokens if t in GUJARATI_LEXICAL_MARKERS)
    hin_count = sum(1 for t in tokens if t in HINDI_LEXICAL_MARKERS and t not in GUJARATI_LEXICAL_MARKERS)
    eng_count = sum(1 for t in tokens if t in COMMON_ENGLISH_WORDS and t not in GUJARATI_LEXICAL_MARKERS)
    other_count = max(0, total_tokens - (guj_count + hin_count + eng_count))

    guj_ratio = round(guj_count / total_tokens, 3)
    hin_ratio = round(hin_count / total_tokens, 3)
    eng_ratio = round(eng_count / total_tokens, 3)
    other_ratio = round(other_count / total_tokens, 3)

    # Approximate Code-Mixing Index (CMI)
    # CMI = 100 * (1 - max(lang_counts) / total_tokens) normalized to [0, 1]
    max_count = max(guj_count + hin_count, eng_count, other_count)
    approx_cmi = round((1.0 - (max_count / total_tokens)), 3) if total_tokens > 1 else 0.0

    # Determine dominant language signal
    if guj_ratio > 0.15 or (guj_count > 0 and guj_count >= hin_count):
        dominant = "gujlish"
    elif hin_ratio > 0.25:
        dominant = "hinglish"
    elif eng_ratio >= 0.50:
        dominant = "english"
    else:
        dominant = "code-mixed"

    spelling = extract_spelling_features(text)

    return LinguisticProfile(
        raw_text=text,
        token_count=total_tokens,
        char_count=len(text),
        gujarati_ratio=guj_ratio,
        hindi_ratio=hin_ratio,
        english_ratio=eng_ratio,
        other_ratio=other_ratio,
        approx_cmi=approx_cmi,
        dominant_language=dominant,
        spelling=spelling,
    )
