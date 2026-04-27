"""
Embedder — converts match performance text into vectors for Qdrant storage.
Used to find similar past matches and retrieve coaching context.
"""

import os
import hashlib
from typing import Optional
from src.utils.logger import logger

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, VectorParams, PointStruct, Filter,
        FieldCondition, MatchValue
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False


COLLECTION = "valobrain_matches"
EMBED_DIM  = 384   # all-MiniLM-L6-v2 dimension


class MatchEmbedder:
    """
    Embeds match performance summaries and stores them in Qdrant.
    Enables semantic retrieval: "find matches where I had poor aim performance"
    """

    def __init__(self):
        self._encoder: Optional[SentenceTransformer] = None
        self._qdrant: Optional[QdrantClient] = None
        self._in_memory_store: list = []     # fallback if Qdrant not available

        if ST_AVAILABLE:
            model_name = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            self._encoder = SentenceTransformer(model_name)
            logger.info(f"Embedder loaded: {model_name}")
        else:
            logger.warning("sentence-transformers not installed. Embedder disabled.")

        if QDRANT_AVAILABLE:
            self._init_qdrant()

    def _init_qdrant(self):
        try:
            in_memory = os.getenv("QDRANT_IN_MEMORY", "true").lower() == "true"
            if in_memory:
                self._qdrant = QdrantClient(":memory:")
                logger.info("Qdrant: in-memory mode")
            else:
                url = os.getenv("QDRANT_URL", "http://localhost:6333")
                self._qdrant = QdrantClient(url=url)
                logger.info(f"Qdrant: connected to {url}")

            # Create collection if needed
            existing = [c.name for c in self._qdrant.get_collections().collections]
            if COLLECTION not in existing:
                self._qdrant.create_collection(
                    collection_name=COLLECTION,
                    vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
                )
                logger.info(f"Created Qdrant collection: {COLLECTION}")
        except Exception as e:
            logger.warning(f"Qdrant init failed: {e}. Using in-memory list fallback.")
            self._qdrant = None

    def embed(self, text: str) -> list[float]:
        """Convert text to embedding vector."""
        if self._encoder:
            return self._encoder.encode(text, normalize_embeddings=True).tolist()
        # Fallback: zero vector
        return [0.0] * EMBED_DIM

    def store_match(self, player_id: str, match_id: str, match_text: str, metadata: dict = None):
        """Store a match performance embedding in Qdrant."""
        vec = self.embed(match_text)
        doc_id = int(hashlib.md5(f"{player_id}:{match_id}".encode()).hexdigest()[:8], 16)
        payload = {
            "player_id": player_id,
            "match_id": match_id,
            "text": match_text,
            **(metadata or {}),
        }

        if self._qdrant:
            try:
                self._qdrant.upsert(
                    collection_name=COLLECTION,
                    points=[PointStruct(id=doc_id, vector=vec, payload=payload)],
                )
                return
            except Exception as e:
                logger.warning(f"Qdrant upsert failed: {e}")

        # Fallback
        self._in_memory_store.append({"id": doc_id, "vector": vec, "payload": payload})

    def search_similar_matches(self, player_id: str, query: str, top_k: int = 5) -> list[dict]:
        """
        Semantic search: find past matches most relevant to a query.
        E.g. query="bad aim game" returns matches with low HS% and poor KDA.
        """
        vec = self.embed(query)

        if self._qdrant:
            try:
                results = self._qdrant.search(
                    collection_name=COLLECTION,
                    query_vector=vec,
                    query_filter=Filter(
                        must=[FieldCondition(key="player_id", match=MatchValue(value=player_id))]
                    ),
                    limit=top_k,
                )
                return [{"text": r.payload["text"], "score": r.score} for r in results]
            except Exception as e:
                logger.warning(f"Qdrant search failed: {e}")

        # Fallback: cosine similarity in Python
        import math
        def cosine(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na  = math.sqrt(sum(x**2 for x in a))
            nb  = math.sqrt(sum(x**2 for x in b))
            return dot / (na * nb + 1e-9)

        player_docs = [
            d for d in self._in_memory_store
            if d["payload"].get("player_id") == player_id
        ]
        scored = sorted(player_docs, key=lambda d: cosine(vec, d["vector"]), reverse=True)
        return [{"text": d["payload"]["text"], "score": 0.0} for d in scored[:top_k]]
