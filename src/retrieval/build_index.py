from __future__ import annotations
 
import json
from datetime import datetime, timezone
from pathlib import Path
 
import faiss
import numpy as np
 
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INDEX_DIR = PROJECT_ROOT / "data" / "index"
 
EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.npy"
METADATA_PATH = PROCESSED_DIR / "embedding_metadata.jsonl"
RUN_INFO_PATH = PROCESSED_DIR / "embedding_run.json"
INDEX_PATH = INDEX_DIR / "medical_research.faiss"
INDEX_INFO_PATH = INDEX_DIR / "index_info.json"
 
 
def load_metadata(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid metadata JSON on line {line_number}: {exc}"
                ) from exc
            records.append(record)
    return records
 
 
def validate_inputs(
    embeddings: np.ndarray,
    metadata: list[dict],
    run_info: dict,
) -> tuple[int, int]:
    if embeddings.ndim != 2:
        raise ValueError("Embedding matrix must be two-dimensional.")
 
    if embeddings.dtype != np.float32:
        raise ValueError(
            f"Expected float32 embeddings, got {embeddings.dtype}."
        )
 
    if embeddings.shape[0] == 0:
        raise ValueError("Embedding matrix is empty.")
 
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains NaN or infinite values.")
 
    row_count, dimension = embeddings.shape
 
    if len(metadata) != row_count:
        raise ValueError(
            f"Metadata count ({len(metadata)}) does not match vector rows ({row_count})."
        )
 
    for expected_index, record in enumerate(metadata):
        if record.get("vector_index") != expected_index:
            raise ValueError(
                "Metadata vector_index values must be continuous and match line order. "
                f"Expected {expected_index}, got {record.get('vector_index')}"
            )
        for field in ("chunk_id", "document_id", "source_file", "page_number", "text"):
            if field not in record:
                raise ValueError(
                    f"Metadata record {expected_index} is missing '{field}'."
                )
 
    recorded_dimension = run_info.get("embedding_dimension")
    if recorded_dimension is not None and int(recorded_dimension) != dimension:
        raise ValueError(
            f"Run summary dimension ({recorded_dimension}) does not match matrix ({dimension})."
        )
 
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(
            "Vectors are not L2-normalized. Re-run embedding generation with "
            "normalize_embeddings=True before using IndexFlatIP for cosine similarity."
        )
 
    return row_count, dimension

def main() -> None:
    for required_path in (EMBEDDINGS_PATH, METADATA_PATH, RUN_INFO_PATH):
        if not required_path.exists():
            raise FileNotFoundError(f"Required Step 3 output not found: {required_path}")
 
    print("Medical Research Assistant - Step 4: Build FAISS index")
    print(f"Loading vectors: {EMBEDDINGS_PATH}")
    embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    if embeddings.dtype != np.float32:
        raise ValueError(f"Expected float32 embeddings, got {embeddings.dtype}.")
    embeddings = np.ascontiguousarray(embeddings)
 
    print(f"Loading metadata: {METADATA_PATH}")
    metadata = load_metadata(METADATA_PATH)
 
    with RUN_INFO_PATH.open("r", encoding="utf-8") as file:
        run_info = json.load(file)
 
    row_count, dimension = validate_inputs(embeddings, metadata, run_info)
    print(f"Validated vectors: {row_count}")
    print(f"Vector dimension: {dimension}")
 
    # Embeddings are already unit-normalized; inner product equals cosine similarity.
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
 
    if index.ntotal != row_count:
        raise RuntimeError(
            f"FAISS stored {index.ntotal} vectors; expected {row_count}."
        )
 
    # Self-search sanity check: the first stored vector should retrieve itself.
    test_scores, test_ids = index.search(embeddings[0:1], 1)
    if int(test_ids[0][0]) != 0 or float(test_scores[0][0]) < 0.999:
        raise RuntimeError("FAISS self-search verification failed.")
 
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
 
    index_info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "index_file": str(INDEX_PATH.relative_to(PROJECT_ROOT)),
        "index_type": "IndexFlatIP",
        "metric": "inner_product_on_l2_normalized_vectors",
        "model_name": run_info.get("model_name", ""),
        "vector_count": row_count,
        "embedding_dimension": dimension,
        "dtype": str(embeddings.dtype),
        "normalized_embeddings": True,
        "metadata_file": str(METADATA_PATH.relative_to(PROJECT_ROOT)),
        "source_embeddings_file": str(EMBEDDINGS_PATH.relative_to(PROJECT_ROOT)),
    }
 
    with INDEX_INFO_PATH.open("w", encoding="utf-8") as file:
        json.dump(index_info, file, indent=4)
 
    # Re-open the saved index to verify that the file can be loaded.
    saved_index = faiss.read_index(str(INDEX_PATH))
    if saved_index.ntotal != row_count or saved_index.d != dimension:
        raise RuntimeError("Saved FAISS index failed its reload validation.")
 
    print("\nFAISS index built successfully.")
    print(f"Index type: IndexFlatIP")
    print(f"Vectors stored: {saved_index.ntotal}")
    print(f"Dimension: {saved_index.d}")
    print(f"Self-search top score: {float(test_scores[0][0]):.6f}")
    print(f"Index saved to: {INDEX_PATH}")
    print(f"Index summary saved to: {INDEX_INFO_PATH}")
 
 
if __name__ == "__main__":
    main()
