"""ChromaDB + SentenceTransformers retrieval service."""

from __future__ import annotations

import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from backend.app.schemas.advisory import CitationItem


class RAGService:
    """Retrieves relevant agricultural PDF chunks from restored ChromaDB."""

    def __init__(
        self,
        chroma_db_path: Path,
        collection_name: str,
        embedding_model_name: str,
    ) -> None:
        self._chroma_db_path = Path(chroma_db_path)
        self._collection_name = collection_name
        self._embedding_model_name = embedding_model_name
        self._embedding_model: SentenceTransformer | None = None
        self._client: chromadb.ClientAPI | None = None
        self._collection: chromadb.Collection | None = None

    def load(self) -> None:
        """Load embedding model and connect to restored persistent ChromaDB."""
        if not self._chroma_db_path.exists():
            raise FileNotFoundError(
                f"Restored ChromaDB directory not found: {self._chroma_db_path}"
            )
        self._client = chromadb.PersistentClient(path=str(self._chroma_db_path))
        collection = self._client.get_collection(name=self._collection_name)
        count = int(collection.count())
        if count <= 0:
            raise RuntimeError(
                f"ChromaDB collection '{self._collection_name}' is empty (0 records)."
            )
        self._embedding_model = SentenceTransformer(self._embedding_model_name)
        self._collection = collection

    @property
    def embedding_ready(self) -> bool:
        return self._embedding_model is not None

    @property
    def chromadb_ready(self) -> bool:
        if self._collection is None:
            return False
        try:
            return int(self._collection.count()) > 0
        except Exception:
            return False

    @property
    def document_count(self) -> int:
        if self._collection is None:
            return 0
        return int(self._collection.count())

    def retrieve(self, question: str, top_k: int = 5) -> tuple[list[dict], float]:
        """Encode query and retrieve top-k chunks sorted by cosine distance."""
        if self._embedding_model is None or self._collection is None:
            raise RuntimeError("RAG service is not loaded.")

        t0 = time.perf_counter()
        query_embedding = self._embedding_model.encode(
            [question],
            normalize_embeddings=True,
        ).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        chunks: list[dict] = []
        for idx, (doc_text, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
            dist_val = float(dist)
            chunks.append(
                {
                    "source_index": idx,
                    "text": str(doc_text),
                    "filename": str((meta or {}).get("filename", "Unknown")),
                    "page": int((meta or {}).get("page", -1)),
                    "distance": round(dist_val, 4),
                    "similarity": round(max(0.0, 1.0 - dist_val), 4),
                }
            )
        return chunks, elapsed_ms

    @staticmethod
    def to_citations(chunks: list[dict], excerpt_chars: int = 260) -> list[CitationItem]:
        """Convert retrieved chunk dicts into API CitationItem schemas."""
        citations: list[CitationItem] = []
        for chunk in chunks:
            raw_text = chunk["text"].strip()
            excerpt = raw_text[:excerpt_chars] + ("..." if len(raw_text) > excerpt_chars else "")
            citations.append(
                CitationItem(
                    source_index=chunk["source_index"],
                    filename=chunk["filename"],
                    page=chunk["page"],
                    distance=chunk["distance"],
                    similarity=chunk["similarity"],
                    excerpt=excerpt,
                )
            )
        return citations
