"""Lightweight SQLite-backed Persistent Memory for Code-Mixed NLP.

Stores context-aware interactions, user corrections, validated spelling variants,
and probe examples with full provenance.

Zero Neural Dependencies:
Uses fast SQLite FTS / exact / token-overlap indexing without loading heavy vector DBs.
Supplements model prediction via calibrated evidence fusion rather than blind string replacement.
"""

from __future__ import annotations

import datetime
import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from robust_kit.textvar import normalize_light


@dataclass
class MemoryRecord:
    """A persistent memory entry stored with full provenance."""

    id: int | None
    original_text: str
    normalized_text: str
    language: str  # 'gujlish', 'hinglish', 'english', 'mixed'
    task: str  # 'sentiment', 'intent', 'ner'
    label: str  # e.g., 'positive', 'neutral', 'negative'
    confidence: float
    validation_status: str  # 'expert_validated', 'user_corrected', 'user_confirmed', 'probe_gold'
    provenance: str  # e.g., 'annotator_consensus', 'user_feedback', 'probe_csv'
    spelling_variants: list[str] = field(default_factory=list)
    context_notes: str = ""
    timestamp: str = field(default_factory=lambda: datetime.datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PersistentMemoryDB:
    """Thread-safe, lightweight SQLite memory store for code-mixed NLP."""

    DEFAULT_DB_PATH = Path("data/persistent_memory.db")

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else self.DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create relational table schema and indexes if they do not exist."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    language TEXT NOT NULL,
                    task TEXT NOT NULL DEFAULT 'sentiment',
                    label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    validation_status TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    spelling_variants TEXT NOT NULL DEFAULT '[]',
                    context_notes TEXT DEFAULT '',
                    timestamp TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_norm_text ON memory_records(normalized_text);
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_task_label ON memory_records(task, label);
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_status ON memory_records(validation_status);
            """)

    def bootstrap_from_gujlish_probe(self, probe_path: Path = Path("results/gujlish_probe_template.csv")) -> int:
        """Seed persistent memory with agreed Gujlish probe annotations."""
        if not probe_path.exists():
            return 0

        import pandas as pd
        df = pd.read_csv(probe_path)
        valid = df[df["label_annotator1"].notna() & (df["label_annotator1"] == df["label_annotator2"])].copy()

        added = 0
        for _, row in valid.iterrows():
            text = str(row["text"]).strip()
            label = str(row["label_annotator1"]).strip().lower()
            norm = normalize_light(text)

            # Check if already present
            existing = self.retrieve_exact(text)
            if not existing:
                self.insert_record(MemoryRecord(
                    id=None,
                    original_text=text,
                    normalized_text=norm,
                    language="gujlish",
                    task="sentiment",
                    label=label,
                    confidence=1.0,
                    validation_status="probe_gold",
                    provenance=f"gujlish_probe_id_{row.get('id', 'unknown')}",
                    spelling_variants=[],
                    context_notes="Consensus annotation on Gujarati-English probe set",
                ))
                added += 1
        return added

    def insert_record(self, record: MemoryRecord) -> int:
        """Insert or update a validated memory record."""
        norm = normalize_light(record.original_text) if not record.normalized_text else record.normalized_text
        variants_json = json.dumps(record.spelling_variants, ensure_ascii=False)

        with self._get_connection() as conn:
            cursor = conn.execute("""
                INSERT INTO memory_records (
                    original_text, normalized_text, language, task, label,
                    confidence, validation_status, provenance, spelling_variants,
                    context_notes, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.original_text.strip(),
                norm.strip(),
                record.language,
                record.task,
                record.label,
                float(record.confidence),
                record.validation_status,
                record.provenance,
                variants_json,
                record.context_notes,
                record.timestamp,
            ))
            conn.commit()
            return cursor.lastrowid

    def retrieve_exact(self, text: str, task: str = "sentiment") -> MemoryRecord | None:
        """Retrieve exact or normalized-match record."""
        raw_clean = text.strip().lower()
        norm_clean = normalize_light(text).strip()

        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM memory_records
                WHERE task = ? AND (LOWER(original_text) = ? OR normalized_text = ?)
                ORDER BY CASE validation_status
                    WHEN 'user_corrected' THEN 1
                    WHEN 'probe_gold' THEN 2
                    WHEN 'expert_validated' THEN 3
                    WHEN 'user_confirmed' THEN 4
                    ELSE 5
                END ASC, confidence DESC
                LIMIT 1
            """, (task, raw_clean, norm_clean))
            row = cursor.fetchone()
            if row:
                return MemoryRecord(
                    id=row["id"],
                    original_text=row["original_text"],
                    normalized_text=row["normalized_text"],
                    language=row["language"],
                    task=row["task"],
                    label=row["label"],
                    confidence=float(row["confidence"]),
                    validation_status=row["validation_status"],
                    provenance=row["provenance"],
                    spelling_variants=json.loads(row["spelling_variants"]),
                    context_notes=row["context_notes"] or "",
                    timestamp=row["timestamp"],
                )
        return None

    def retrieve_contextual(
        self,
        text: str,
        task: str = "sentiment",
        top_k: int = 3,
        min_similarity: float = 0.35,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant memory records using lightweight lexical Jaccard & char-ngram overlap.

        Zero neural embeddings: computes string and token set similarity against memory entries.
        """
        exact = self.retrieve_exact(text, task)
        results: list[dict[str, Any]] = []
        if exact:
            results.append({
                "record": exact,
                "similarity": 1.0,
                "match_type": "exact",
                "relevance": 1.0,
            })
            if top_k == 1:
                return results

        # Fetch recent records from memory to compute candidate similarity
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM memory_records WHERE task = ? ORDER BY id DESC LIMIT 500
            """, (task,))
            rows = cursor.fetchall()

        q_norm = normalize_light(text).strip().lower()
        q_tokens = set(re.findall(r"\w+", q_norm))
        if not q_tokens:
            return results

        q_ngrams = {q_norm[i : i + 3] for i in range(len(q_norm) - 2)} if len(q_norm) >= 3 else set()

        candidates: list[tuple[float, MemoryRecord]] = []
        for r in rows:
            if exact and r["id"] == exact.id:
                continue
            cand_norm = r["normalized_text"].strip().lower()
            cand_tokens = set(re.findall(r"\w+", cand_norm))
            if not cand_tokens:
                continue

            # Token overlap (Jaccard)
            tok_sim = len(q_tokens & cand_tokens) / max(len(q_tokens | cand_tokens), 1)

            # Char 3-gram overlap (captures informal Romanized spelling mutations)
            if q_ngrams and len(cand_norm) >= 3:
                c_ngrams = {cand_norm[i : i + 3] for i in range(len(cand_norm) - 2)}
                char_sim = len(q_ngrams & c_ngrams) / max(len(q_ngrams | c_ngrams), 1)
            else:
                char_sim = 0.0

            sim = 0.45 * tok_sim + 0.55 * char_sim

            # Higher weight for human corrected & probe gold records
            multiplier = 1.15 if r["validation_status"] in ("user_corrected", "probe_gold") else 1.0
            weighted_sim = min(1.0, sim * multiplier)

            if weighted_sim >= min_similarity:
                rec = MemoryRecord(
                    id=r["id"],
                    original_text=r["original_text"],
                    normalized_text=r["normalized_text"],
                    language=r["language"],
                    task=r["task"],
                    label=r["label"],
                    confidence=float(r["confidence"]),
                    validation_status=r["validation_status"],
                    provenance=r["provenance"],
                    spelling_variants=json.loads(r["spelling_variants"]),
                    context_notes=r["context_notes"] or "",
                    timestamp=r["timestamp"],
                )
                candidates.append((weighted_sim, rec))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for score, rec in candidates[: (top_k - len(results))]:
            results.append({
                "record": rec,
                "similarity": round(score, 3),
                "match_type": "lexical_similarity",
                "relevance": round(score, 3),
            })

        return results

    def get_stats(self) -> dict[str, Any]:
        """Return persistent memory table metrics."""
        with self._get_connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM memory_records").fetchone()[0]
            by_status = dict(conn.execute("SELECT validation_status, COUNT(*) FROM memory_records GROUP BY validation_status").fetchall())
            by_lang = dict(conn.execute("SELECT language, COUNT(*) FROM memory_records GROUP BY language").fetchall())
        return {
            "total_records": total,
            "by_status": by_status,
            "by_language": by_lang,
            "db_path": str(self.db_path),
        }
