"""Restore YOLO weights, RAG export artifacts, and ChromaDB collection from backups.

This script reads the original ZIP backups in read-only mode, copies runtime
artifacts into ``models/`` and ``rag/``, restores the ``cotton_knowledge``
ChromaDB collection from precomputed embeddings into ``rag/vector_db_restored/``,
and runs integrity + retrieval validation checks.

Original backups and exported files are never modified or overwritten, and an
existing ChromaDB collection is never deleted or recreated automatically.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

YOLO_ZIP = PROJECT_ROOT / "existing_work" / "YOLO" / "zip_backup" / "project_backup(YOLOv8n).zip"
RAG_ZIP = PROJECT_ROOT / "existing_work" / "RAG" / "zip_backup" / "Cotton_Whitefly_RAG_Backup.zip"

MODEL_DEST = PROJECT_ROOT / "models" / "best.pt"
RAG_DOCS_DIR = PROJECT_ROOT / "rag" / "documents"
RAG_EMB_DIR = PROJECT_ROOT / "rag" / "embeddings"
RAG_META_DIR = PROJECT_ROOT / "rag" / "metadata"
CHROMA_RESTORE_DIR = PROJECT_ROOT / "rag" / "vector_db_restored"

COLLECTION_NAME = "cotton_knowledge"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DIM = 384
BATCH_SIZE = 500


def copy_from_zip_if_missing(zf: zipfile.ZipFile, member: str, dest: Path) -> None:
    """Extract a single member from an open ZipFile to ``dest`` if not already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  [skip] Already exists: {dest}")
        return
    with zf.open(member) as src, dest.open("wb") as dst:
        dst.write(src.read())
    print(f"  [copied] {member} -> {dest} ({dest.stat().st_size:,} bytes)")


def extract_artifacts() -> None:
    """Extract runtime model weights and exported RAG artifacts safely."""
    if not YOLO_ZIP.exists():
        raise FileNotFoundError(f"YOLO backup ZIP not found: {YOLO_ZIP}")
    if not RAG_ZIP.exists():
        raise FileNotFoundError(f"RAG backup ZIP not found: {RAG_ZIP}")

    print("1. Extracting YOLO checkpoint...")
    with zipfile.ZipFile(YOLO_ZIP, "r") as zf:
        copy_from_zip_if_missing(zf, "runs/whitefly/yolov8n-2/weights/best.pt", MODEL_DEST)

    print("2. Extracting RAG export artifacts...")
    with zipfile.ZipFile(RAG_ZIP, "r") as zf:
        copy_from_zip_if_missing(zf, "chroma_export/ids.json", RAG_META_DIR / "ids.json")
        copy_from_zip_if_missing(zf, "chroma_export/documents.json", RAG_META_DIR / "documents.json")
        copy_from_zip_if_missing(zf, "chroma_export/metadatas.json", RAG_META_DIR / "metadatas.json")
        copy_from_zip_if_missing(zf, "project_info.json", RAG_META_DIR / "project_info.json")
        copy_from_zip_if_missing(zf, "chroma_export/embeddings.npy", RAG_EMB_DIR / "embeddings.npy")
        copy_from_zip_if_missing(
            zf, "rag_work/cotton_whitefly_chunks.jsonl", RAG_DOCS_DIR / "cotton_whitefly_chunks.jsonl"
        )
        copy_from_zip_if_missing(
            zf,
            "rag_work/document_extraction_report.csv",
            RAG_DOCS_DIR / "document_extraction_report.csv",
        )
        copy_from_zip_if_missing(
            zf,
            "cotton_rag_evaluation_results.csv",
            RAG_DOCS_DIR / "cotton_rag_evaluation_results.csv",
        )


def validate_exported_data() -> tuple[list[str], list[str], list[dict], np.ndarray]:
    """Load and validate exported IDs, documents, metadata, and embeddings."""
    print("3. Validating exported RAG vectors and metadata...")
    ids = json.loads((RAG_META_DIR / "ids.json").read_text(encoding="utf-8"))
    documents = json.loads((RAG_META_DIR / "documents.json").read_text(encoding="utf-8"))
    metadatas = json.loads((RAG_META_DIR / "metadatas.json").read_text(encoding="utf-8"))
    embeddings = np.load(RAG_EMB_DIR / "embeddings.npy")

    n_ids = len(ids)
    n_docs = len(documents)
    n_metas = len(metadatas)
    n_emb = embeddings.shape[0]

    assert n_ids == n_docs == n_metas == n_emb, (
        f"Count mismatch: ids={n_ids}, docs={n_docs}, metas={n_metas}, emb={n_emb}"
    )
    assert embeddings.ndim == 2 and embeddings.shape[1] == EXPECTED_DIM, (
        f"Unexpected embedding shape: {embeddings.shape}"
    )
    assert len(set(ids)) == n_ids, f"Duplicate IDs found: {n_ids - len(set(ids))}"

    missing_docs = sum(1 for d in documents if d is None or not str(d).strip())
    missing_metas = sum(
        1 for m in metadatas if not isinstance(m, dict) or "filename" not in m or "page" not in m
    )
    nan_count = int(np.isnan(embeddings).sum())
    inf_count = int(np.isinf(embeddings).sum())

    assert missing_docs == 0, f"Found {missing_docs} empty/missing documents"
    assert missing_metas == 0, f"Found {missing_metas} invalid/missing metadata records"
    assert nan_count == 0 and inf_count == 0, f"Found NaNs={nan_count}, Infs={inf_count}"

    norms = np.linalg.norm(embeddings, axis=1)
    print(f"  - IDs: {n_ids} (unique: {len(set(ids))}, duplicates: 0)")
    print(f"  - Documents: {n_docs} (missing/empty: {missing_docs})")
    print(f"  - Metadata records: {n_metas} (invalid/missing: {missing_metas})")
    print(f"  - Embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")
    print(f"  - NaNs: {nan_count}, Infs: {inf_count}, L2 norm range=[{norms.min():.6f}, {norms.max():.6f}]")

    return ids, documents, metadatas, embeddings.astype(np.float32)


def restore_chromadb(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict],
    embeddings: np.ndarray,
) -> chromadb.Collection:
    """Restore ChromaDB collection into ``CHROMA_RESTORE_DIR`` without deleting existing collections."""
    print(f"4. Restoring ChromaDB into {CHROMA_RESTORE_DIR}...")
    CHROMA_RESTORE_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_RESTORE_DIR))

    existing_names = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing_names:
        collection = client.get_collection(name=COLLECTION_NAME)
        count = collection.count()
        print(f"  [existing] Collection '{COLLECTION_NAME}' already exists with {count} records.")
        if count != len(ids):
            raise RuntimeError(
                f"Existing collection '{COLLECTION_NAME}' has {count} records (expected {len(ids)}). "
                "Refusing to delete or overwrite automatically."
            )
        return collection

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    total = len(ids)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"  - Added {end}/{total} records")

    return collection


def validate_retrieval(collection: chromadb.Collection, expected_count: int) -> None:
    """Verify ChromaDB collection count and semantic retrieval accuracy."""
    print("5. Validating ChromaDB count and retrieval...")
    actual_count = collection.count()
    assert actual_count == expected_count, (
        f"Collection count mismatch: got {actual_count}, expected {expected_count}"
    )
    print(f"  - Collection '{collection.name}' count verified: {actual_count}")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    test_queries = [
        "What are the symptoms of cotton whitefly infestation?",
        "How can farmers manage silverleaf whitefly in cotton?",
    ]
    for query in test_queries:
        q_emb = model.encode([query], normalize_embeddings=True).tolist()
        res = collection.query(
            query_embeddings=q_emb,
            n_results=3,
            include=["documents", "metadatas", "distances"],
        )
        print(f"  - Query: {query!r}")
        for idx in range(len(res["documents"][0])):
            meta = res["metadatas"][0][idx]
            dist = res["distances"][0][idx]
            snippet = res["documents"][0][idx][:120].replace("\n", " ")
            print(
                f"      [{idx + 1}] {meta['filename']} (p.{meta['page']}) "
                f"cos_dist={dist:.4f} | {snippet}..."
            )


def main() -> int:
    extract_artifacts()
    ids, documents, metadatas, embeddings = validate_exported_data()
    collection = restore_chromadb(ids, documents, metadatas, embeddings)
    validate_retrieval(collection, expected_count=len(ids))
    print("\nRestoration and validation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
