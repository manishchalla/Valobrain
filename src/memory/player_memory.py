"""
Player Memory — persistent cross-session coaching memory.

Uses sentence-transformers (free, local, no API key) for embeddings
and JSON files for storage. No OpenAI dependency whatsoever.

mem0 is intentionally NOT used here because its default config
requires an OpenAI key. Instead we implement the same interface
(add / search / get_all) ourselves with cosine similarity.
"""

import os
import json
import math
from typing import Optional
from pathlib import Path
from src.utils.logger import logger

# sentence-transformers — free, runs fully locally
try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False
    logger.warning("sentence-transformers not installed — using keyword search fallback")


class PlayerMemory:
    """
    Persistent player memory backed by JSON files + local embeddings.

    No API key required. Works fully offline.

    Stores:
    - Known weaknesses and their progress
    - Coaching tips already given (avoids repetition)
    - Session summaries
    - Improvement milestones

    Usage:
        mem = PlayerMemory()
        mem.add("PlayerName#NA1", "Player struggles with crosshair placement on Ascent")
        history = mem.get_all("PlayerName#NA1")
        relevant = mem.search("PlayerName#NA1", query="headshot rate")
    """

    EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 80 MB, runs on CPU

    def __init__(self, storage_path: Optional[str] = None):
        self.storage_path = Path(storage_path or os.getenv("MEM0_STORAGE_PATH", "./data/memory"))
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self._store: dict[str, list[dict]] = {}   # player_id → list of {content, embedding}
        self._encoder: Optional[SentenceTransformer] = None

        # Load existing memories from disk
        self._load_all()

        # Load embedding model (lazy — only when first needed)
        if ST_AVAILABLE:
            try:
                self._encoder = SentenceTransformer(self.EMBED_MODEL)
                logger.info(f"Memory embedder loaded: {self.EMBED_MODEL}")
            except Exception as e:
                logger.warning(f"Could not load sentence-transformers model: {e}. Using keyword search.")
        else:
            logger.info("Using keyword-based memory search (install sentence-transformers for semantic search)")

    # ── Private helpers ──────────────────────────────────────────────────────

    def _player_file(self, player_id: str) -> Path:
        safe = player_id.replace("#", "_").replace(" ", "_").replace("/", "_")
        return self.storage_path / f"{safe}.json"

    def _load_all(self):
        """Load all player memory files from disk into self._store."""
        for f in self.storage_path.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                # Derive player_id from filename (replace first _ back to #)
                player_id = f.stem.replace("_", "#", 1)
                self._store[player_id] = data if isinstance(data, list) else []
            except Exception:
                pass

    def _save(self, player_id: str):
        """Persist a player's memory list to disk."""
        entries = self._store.get(player_id, [])
        # Strip embeddings before saving (re-compute on load to save space)
        saveable = [{"content": e["content"], "metadata": e.get("metadata", {})} for e in entries]
        self._player_file(player_id).write_text(
            json.dumps(saveable, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _embed(self, text: str) -> list[float]:
        """Return embedding vector for text, or empty list if unavailable."""
        if self._encoder:
            try:
                return self._encoder.encode(text, normalize_embeddings=True).tolist()
            except Exception:
                pass
        return []

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na  = math.sqrt(sum(x * x for x in a))
        nb  = math.sqrt(sum(x * x for x in b))
        return dot / (na * nb + 1e-9)

    # ── Public API ────────────────────────────────────────────────────────────

    def add(self, player_id: str, content: str, metadata: dict = None) -> str:
        """Add a memory for a player. Persists to disk immediately."""
        if player_id not in self._store:
            self._store[player_id] = []

        entry = {
            "content": content,
            "metadata": {"player_id": player_id, **(metadata or {})},
            "embedding": self._embed(content),
        }
        self._store[player_id].append(entry)
        self._save(player_id)
        logger.debug(f"Memory saved for {player_id}: {content[:60]}...")
        return "ok"

    def search(self, player_id: str, query: str, top_k: int = 5) -> list[str]:
        """
        Retrieve most relevant memories for a query.
        Uses cosine similarity when embeddings are available,
        falls back to keyword overlap otherwise.
        """
        entries = self._store.get(player_id, [])
        if not entries:
            return []

        query_vec = self._embed(query)

        if query_vec:
            # Semantic search — re-embed entries that were loaded without vectors
            scored = []
            for e in entries:
                vec = e.get("embedding") or self._embed(e["content"])
                scored.append((self._cosine(query_vec, vec), e["content"]))
        else:
            # Keyword fallback
            query_words = set(query.lower().split())
            scored = []
            for e in entries:
                text = e["content"].lower()
                score = sum(1 for w in query_words if w in text)
                scored.append((float(score), e["content"]))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [content for _, content in scored[:top_k] if _ > 0]

    def get_all(self, player_id: str) -> list[str]:
        """Get all memories for a player (newest first)."""
        entries = self._store.get(player_id, [])
        return [e["content"] for e in reversed(entries)]

    def add_session_summary(self, player_id: str, summary: str):
        """Add an end-of-session coaching summary."""
        self.add(player_id, f"Session coaching summary: {summary}", {"type": "session_summary"})
        logger.info(f"Saved session summary for {player_id}")

    def add_weakness(self, player_id: str, weakness: str):
        """Track a specific identified weakness."""
        self.add(player_id, f"Identified weakness: {weakness}", {"type": "weakness"})

    def format_for_prompt(self, player_id: str, query: str = "recent performance") -> str:
        """
        Formats relevant memories as a string block for the LLM prompt.
        Called by the coaching agent before generating advice.
        """
        memories = self.search(player_id, query, top_k=5)
        if not memories:
            return "No prior coaching history for this player."
        lines = "\n".join(f"• {m}" for m in memories)
        return f"What I remember about {player_id}:\n{lines}"
