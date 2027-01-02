"""Deterministic hybrid retriever: markdown chunker + Okapi BM25 + TF-IDF cosine + RRF."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alm.config import KB_DIR

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
ASOP_DOCS = {
    "23": "asop_23_data_quality",
    "41": "asop_41_actuarial_communications",
    "56": "asop_56_modeling",
}


def named_references(query: str) -> list[str]:
    """Document IDs the query names outright (e.g. "ASOP 56", "Redington", "AI Primer")."""
    lowered = query.lower()
    named: list[str] = []
    if "asop" in lowered:
        named += [
            doc_id
            for number, doc_id in ASOP_DOCS.items()
            if re.search(rf"(?<!\d)(?<!\d\.){number}(?!\.?\d)", lowered)
        ]
    if "primer" in lowered:
        named.append("cas_ai_primer_2026")
    if "redington" in lowered:
        named.append("redington_immunization")
    return named


@dataclass(frozen=True)
class Chunk:
    """Single knowledge-base section with stable ID and source metadata."""

    chunk_id: str
    doc_id: str
    doc_title: str
    official_url: str
    version_date: str
    heading: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Search hit with individual BM25, TF-IDF cosine, and RRF scores."""

    chunk: Chunk
    bm25_score: float
    tfidf_score: float
    rrf_score: float


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving dotted section references (e.g., 3.6)."""
    return TOKEN_RE.findall(text.lower())


def _parse_markdown_document(path: Path) -> tuple[dict[str, str], str]:
    """Parse simple YAML-style front matter and return (metadata, body)."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    meta: dict[str, str] = {}
    body_start = 0

    if lines and lines[0].strip() == "---":
        end_idx = None
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                end_idx = i
                break
        if end_idx is not None:
            for line in lines[1:end_idx]:
                if ":" in line:
                    key, val = line.split(":", 1)
                    meta[key.strip()] = val.strip()
            body_start = end_idx + 1

    body = "\n".join(lines[body_start:]).strip()
    return meta, body


def chunk_markdown_file(path: Path) -> list[Chunk]:
    """Split a knowledge-base markdown file on '## ' headings with stable IDs."""
    meta, body = _parse_markdown_document(path)
    doc_id = path.stem
    doc_title = meta.get("title", doc_id)
    official_url = meta.get("official_url", "")
    version_date = meta.get("version_date", "")

    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = stripped[3:].strip()
            current_lines = []
        elif stripped == "Summary written for this project - read the original":
            continue
        elif stripped:
            current_lines.append(stripped)

    if current_lines:
        sections.append((current_heading, current_lines))

    chunks: list[Chunk] = []
    for idx, (heading, para_lines) in enumerate(sections, start=1):
        text = " ".join(para_lines).strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::s{idx:02d}",
                doc_id=doc_id,
                doc_title=doc_title,
                official_url=official_url,
                version_date=version_date,
                heading=heading,
                text=text,
            )
        )
    return chunks


def load_knowledge_base(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """Load and deterministically chunk every markdown summary in kb_dir."""
    paths = sorted(kb_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No markdown documents found in {kb_dir}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks.extend(chunk_markdown_file(path))
    return chunks


class HybridRetriever:
    """Deterministic hybrid retriever combining Okapi BM25 and TF-IDF cosine via RRF."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
    ) -> None:
        if not chunks:
            raise ValueError("HybridRetriever requires at least one chunk")
        self.chunks: tuple[Chunk, ...] = tuple(chunks)
        self.k1 = float(k1)
        self.b = float(b)
        self.rrf_k = int(rrf_k)
        self._by_id: dict[str, Chunk] = {c.chunk_id: c for c in self.chunks}

        corpus_texts = [f"{c.doc_title} {c.heading} {c.text}" for c in self.chunks]
        tokenized = [tokenize(text) for text in corpus_texts]
        self._doc_tf: list[Counter[str]] = [Counter(tokens) for tokens in tokenized]
        self._doc_lens = np.array([len(tokens) for tokens in tokenized], dtype=float)
        self._avgdl = float(np.mean(self._doc_lens)) if len(self._doc_lens) else 1.0

        n_docs = len(self.chunks)
        df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for term in tf:
                df[term] += 1
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        # Imported here: only a copilot question needs it, and it is slow to load.
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus_texts)

    @property
    def chunk_ids(self) -> set[str]:
        """Set of all valid chunk IDs in the index."""
        return set(self._by_id.keys())

    def get_chunk(self, chunk_id: str) -> Chunk:
        """Look up a chunk by its stable ID."""
        return self._by_id[chunk_id]

    def _bm25_scores(self, query: str) -> np.ndarray:
        """Okapi BM25 scores for all indexed chunks."""
        q_tokens = tokenize(query)
        scores = np.zeros(len(self.chunks), dtype=float)
        if not q_tokens:
            return scores
        for idx, tf in enumerate(self._doc_tf):
            dl = self._doc_lens[idx]
            norm = 1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9))
            total = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * (freq * (self.k1 + 1.0)) / (freq + self.k1 * norm)
            scores[idx] = total
        return scores

    def _tfidf_scores(self, query: str) -> np.ndarray:
        """TF-IDF cosine similarities for all indexed chunks."""
        if not query.strip():
            return np.zeros(len(self.chunks), dtype=float)
        q_vec = self._vectorizer.transform([query])
        sims = (self._tfidf_matrix @ q_vec.T).toarray().ravel()
        return np.asarray(sims, dtype=float)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Retrieve top_k chunks via deterministic Reciprocal Rank Fusion."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        bm25 = self._bm25_scores(query)
        tfidf = self._tfidf_scores(query)

        bm25_order = sorted(
            (i for i in range(len(self.chunks)) if bm25[i] > 0.0),
            key=lambda i: (-bm25[i], self.chunks[i].chunk_id),
        )
        tfidf_order = sorted(
            (i for i in range(len(self.chunks)) if tfidf[i] > 0.0),
            key=lambda i: (-tfidf[i], self.chunks[i].chunk_id),
        )

        rrf = np.zeros(len(self.chunks), dtype=float)
        for rank, idx in enumerate(bm25_order, start=1):
            rrf[idx] += 1.0 / (self.rrf_k + rank)
        for rank, idx in enumerate(tfidf_order, start=1):
            rrf[idx] += 1.0 / (self.rrf_k + rank)

        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: (-rrf[i], -bm25[i], -tfidf[i], self.chunks[i].chunk_id),
        )

        k = min(top_k, len(self.chunks))
        return [
            RetrievedChunk(
                chunk=self.chunks[i],
                bm25_score=float(bm25[i]),
                tfidf_score=float(tfidf[i]),
                rrf_score=float(rrf[i]),
            )
            for i in self._include_named(ranked_indices, k, named_references(query))
        ]

    def _include_named(self, ranked: list[int], k: int, named: list[str]) -> list[int]:
        """Give every document the query names at least one slot in the top k."""
        top = ranked[:k]
        kept: set[int] = set()
        for doc_id in named:
            best = next((i for i in ranked if self.chunks[i].doc_id == doc_id), None)
            if best is None:
                continue
            present = next((i for i in top if self.chunks[i].doc_id == doc_id), None)
            if present is not None:
                kept.add(present)
                continue
            for position in range(len(top) - 1, -1, -1):
                if top[position] not in kept:
                    top[position] = best
                    kept.add(best)
                    break
        return sorted(top, key=ranked.index)

    @classmethod
    def from_directory(cls, kb_dir: Path = KB_DIR) -> "HybridRetriever":
        """Build a HybridRetriever directly from a directory of markdown summaries."""
        return cls(load_knowledge_base(kb_dir))
