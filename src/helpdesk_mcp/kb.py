"""Local Markdown policy retrieval with deterministic BM25-style scoring.

An in-memory Chroma collection is used as the primary index when available. Its
hashed embeddings are fully deterministic, and a pure-Python keyword scorer
provides both the stable relevance scores and a fallback when Chroma cannot be
imported or queried (for example in offline test runs).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from helpdesk_mcp.models import SearchKbInput, SearchResult

logger = logging.getLogger(__name__)

DEFAULT_DOCS_DIR = "data/policy_docs"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "may",
        "of",
        "on",
        "or",
        "our",
        "should",
        "that",
        "the",
        "this",
        "to",
        "we",
        "with",
        "you",
        "your",
    }
)
_K1 = 1.5
_B = 0.75
_EMBEDDING_DIMS = 256
_SNIPPET_LIMIT = 240
_CHROMA_WEIGHT = 0.01


@dataclass(frozen=True)
class PolicyDocument:
    """One Markdown policy file loaded from the local docs directory."""

    doc_id: str
    topic: str
    content: str
    path: Path


@dataclass(frozen=True)
class _DocumentStats:
    """Precomputed term frequencies for one document."""

    document: PolicyDocument
    tf: Counter[str]
    length: int


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, and drop uninformative stopwords."""
    return [token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS]


def _hashed_embedding(text: str) -> list[float]:
    """Build a stable bag-of-words embedding without downloading any model."""
    vector = [0.0] * _EMBEDDING_DIMS
    for token in _tokenize(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        vector[int.from_bytes(digest, "big") % _EMBEDDING_DIMS] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


class PolicyKB:
    """Rank local policy documents for a query with stable, offline scores."""

    def __init__(
        self, docs_dir: str | Path = DEFAULT_DOCS_DIR, *, use_chroma: bool = True
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.documents: tuple[PolicyDocument, ...] = tuple(self._load_documents())
        self._stats = tuple(
            _DocumentStats(
                document=doc,
                tf=Counter(_tokenize(doc.content)),
                length=len(_tokenize(doc.content)),
            )
            for doc in self.documents
        )
        total_length = sum(stat.length for stat in self._stats)
        self._avgdl = total_length / len(self._stats) if self._stats else 1.0
        document_frequency: Counter[str] = Counter()
        for stat in self._stats:
            document_frequency.update(stat.tf.keys())
        total_docs = len(self._stats)
        self._idf = {
            term: math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

        self._chroma: Any | None = None
        self.retrieval_mode = "keyword"
        if use_chroma and self.documents:
            self._chroma = self._build_chroma_index()
            if self._chroma is not None:
                self.retrieval_mode = "chroma"

    def _load_documents(self) -> list[PolicyDocument]:
        if not self.docs_dir.is_dir():
            return []
        documents: list[PolicyDocument] = []
        for path in sorted(self.docs_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            heading = next(
                (line[2:].strip() for line in content.splitlines() if line.startswith("# ")),
                None,
            )
            documents.append(
                PolicyDocument(
                    doc_id=path.stem,
                    topic=heading or path.stem,
                    content=content,
                    path=path,
                )
            )
        return documents

    def _build_chroma_index(self) -> Any | None:
        try:
            import chromadb

            client = chromadb.EphemeralClient()
            collection = client.create_collection(
                name="helpdesk_policy_kb",
                metadata={"hnsw:space": "cosine"},
            )
            collection.add(
                ids=[doc.doc_id for doc in self.documents],
                embeddings=[_hashed_embedding(doc.content) for doc in self.documents],
                documents=[doc.content for doc in self.documents],
                metadatas=[{"topic": doc.topic} for doc in self.documents],
            )
            return collection
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            logger.warning("Chroma index unavailable; using keyword fallback: %s", exc)
            return None

    def _chroma_similarities(self, query_tokens: list[str]) -> dict[str, float]:
        if self._chroma is None:
            return {}
        try:
            result = self._chroma.query(
                query_embeddings=[_hashed_embedding(" ".join(query_tokens))],
                n_results=len(self.documents),
                include=["distances"],
            )
            ids = (result.get("ids") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            return {
                str(doc_id): max(0.0, 1.0 - float(distance))
                for doc_id, distance in zip(ids, distances)
            }
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            logger.warning("Chroma query failed; using keyword fallback: %s", exc)
            self._chroma = None
            self.retrieval_mode = "keyword"
            return {}

    def _score(self, stat: _DocumentStats, query_terms: set[str]) -> float:
        score = 0.0
        for term in query_terms:
            tf = stat.tf.get(term, 0)
            if not tf:
                continue
            denominator = tf + _K1 * (1.0 - _B + _B * stat.length / self._avgdl)
            score += self._idf.get(term, 0.0) * tf * (_K1 + 1.0) / denominator
        return score

    @staticmethod
    def _snippet(document: PolicyDocument, query_terms: set[str]) -> str:
        lines = [
            line.strip()
            for line in document.content.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ] or [document.content.strip() or document.topic]

        def relevance(line: str) -> int:
            tokens = _tokenize(line)
            return sum(tokens.count(term) for term in query_terms)

        best = max(lines, key=relevance)
        snippet = " ".join(best.split())
        if len(snippet) > _SNIPPET_LIMIT:
            snippet = snippet[:_SNIPPET_LIMIT].rsplit(" ", 1)[0] + "..."
        return snippet

    def search(self, query: str, top_k: int = 3) -> list[dict[str, str | float]]:
        """Return up to ``top_k`` hits ordered by descending relevance score."""
        validated = SearchKbInput(query=query, top_k=top_k)
        query_tokens = _tokenize(validated.query)
        if not query_tokens or not self.documents:
            return []

        query_terms = set(query_tokens)
        chroma_scores = self._chroma_similarities(query_tokens)
        ranked = []
        for stat in self._stats:
            bonus = _CHROMA_WEIGHT * chroma_scores.get(stat.document.doc_id, 0.0)
            ranked.append((self._score(stat, query_terms) + bonus, stat.document))
        ranked = [(score, document) for score, document in ranked if score > 0.0]
        ranked.sort(key=lambda item: (-item[0], item[1].doc_id))

        return [
            SearchResult(
                doc_id=document.doc_id,
                topic=document.topic,
                snippet=self._snippet(document, query_terms),
                score=round(score, 6),
            ).model_dump()
            for score, document in ranked[: validated.top_k]
        ]

    def list_topics(self) -> list[str]:
        """Return sorted policy topics for the read-only MCP resource."""
        return sorted({document.topic for document in self.documents})


__all__ = ["DEFAULT_DOCS_DIR", "PolicyDocument", "PolicyKB"]
