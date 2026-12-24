from __future__ import annotations
 
import json
from pathlib import Path
 
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
 
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = PROJECT_ROOT / "data" / "index" / "medical_research.faiss"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "embedding_metadata.jsonl"
RUN_SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "embedding_run.json"


#Load and validate metadata
def load_metadata(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")
 
    records = []
    required = {"vector_index", "chunk_id", "document_id",
                "source_file", "page_number", "text"}
 
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid metadata JSON on line {line_number}"
                ) from exc
 
            missing = required - record.keys()
            if missing:
                raise ValueError(
                    f"Metadata line {line_number} is missing: {sorted(missing)}"
                )
 
            expected_index = len(records)
            if record["vector_index"] != expected_index:
                raise ValueError(
                    f"Expected vector_index {expected_index} on line {line_number}, "
                    f"got {record['vector_index']}"
                )
            if not str(record["text"]).strip():
                raise ValueError(f"Empty chunk text on metadata line {line_number}")
 
            records.append(record)
 
    if not records:
        raise ValueError("No metadata records were loaded")
    return records

#Load FAISS index and run summary

def load_search_assets():
    for path in (INDEX_PATH, METADATA_PATH, RUN_SUMMARY_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")
 
    with RUN_SUMMARY_PATH.open("r", encoding="utf-8") as file:
        run_summary = json.load(file)
 
    model_name = run_summary.get("model_name")
    dimension = int(run_summary.get("embedding_dimension", 0))
    expected_count = int(run_summary.get("embedding_count", 0))
 
    if not model_name or dimension <= 0 or expected_count <= 0:
        raise ValueError("Embedding run summary is missing required settings")
    if run_summary.get("normalized_embeddings") is not True:
        raise ValueError("Expected normalized document embeddings")
 
    metadata = load_metadata(METADATA_PATH)
    index = faiss.read_index(str(INDEX_PATH))
 
    if index.d != dimension:
        raise ValueError(f"Index dimension {index.d} != expected {dimension}")
    if index.ntotal != expected_count:
        raise ValueError(
            f"Index contains {index.ntotal} vectors; run summary says {expected_count}"
        )
    if len(metadata) != index.ntotal:
        raise ValueError(
            f"Metadata has {len(metadata)} records; index has {index.ntotal} vectors"
        )
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Expected an IndexFlatIP inner-product index")
 
    return index, metadata, run_summary


#encode user question
def embed_query(query: str, model: SentenceTransformer,
                expected_dimension: int) -> np.ndarray:
    if not query or not query.strip():
        raise ValueError("Please enter a non-empty question")
 
    vector = model.encode_query(
        query.strip(),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
 
    if vector.shape != (1, expected_dimension):
        raise ValueError(
            f"Query vector shape {vector.shape}; expected (1, {expected_dimension})"
        )
    if not np.isfinite(vector).all():
        raise ValueError("Query embedding contains NaN or infinite values")
 
    norm = float(np.linalg.norm(vector))
    if not np.isclose(norm, 1.0, atol=1e-3):
        raise ValueError(f"Query embedding is not normalized; norm={norm:.6f}")
 
    return vector

#Search FAISS and map ID back to chunks
def search_index(index, metadata: list[dict], query_vector: np.ndarray,
                top_k: int = 5) -> list[dict]:
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if index.ntotal != len(metadata):
        raise ValueError("FAISS index and metadata counts do not match")
 
    query_vector = np.asarray(query_vector, dtype=np.float32)
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)
    if query_vector.shape != (1, index.d):
        raise ValueError(f"Expected query shape (1, {index.d})")
    if not np.isfinite(query_vector).all():
        raise ValueError("Query vector contains NaN or infinite values")
 
    actual_k = min(top_k, index.ntotal)
    scores, vector_ids = index.search(query_vector, actual_k)
 
    results = []
    for rank, (score, vector_id) in enumerate(
        zip(scores[0], vector_ids[0]), start=1
    ):
        if vector_id < 0:
            continue
        record = metadata[int(vector_id)]
        if record["vector_index"] != int(vector_id):
            raise ValueError("FAISS result ID does not match metadata vector_index")
 
        results.append({
            "rank": rank,
            "vector_index": int(vector_id),
            "cosine_similarity": float(score),
            "chunk_id": record["chunk_id"],
            "document_id": record["document_id"],
            "source_file": record["source_file"],
            "paper_title": record.get("paper_title", ""),
            "paper_author": record.get("paper_author", ""),
            "page_number": record["page_number"],
            "text": record["text"],
        })
 
    return results

def main() -> None:
    index, metadata, run_summary = load_search_assets()
    dimension = int(run_summary["embedding_dimension"])
    model_name = run_summary["model_name"]
 
    print("Medical Research Assistant - Semantic Retrieval")
    print(f"Loaded {index.ntotal} vectors ({index.d} dimensions)")
    print(f"Embedding model: {model_name}")
    print("Enter 'q' to quit.\n")
 
    model = SentenceTransformer(model_name, device="cpu")
 
    while True:
        query = input("Ask a research question: ").strip()
        if query.lower() in {"q", "quit", "exit"}:
            print("Exiting retrieval.")
            break
        if not query:
            print("Please enter a question.\n")
            continue
 
        try:
            query_vector = embed_query(query, model, dimension)
            results = search_index(index, metadata, query_vector, top_k=5)
        except (ValueError, RuntimeError) as exc:
            print(f"Search error: {exc}\n")
            continue
 
        if not results:
            print("No results returned.\n")
            continue
 
        for result in results:
            title = result["paper_title"] or result["source_file"]
            print("\n" + "-" * 72)
            print(f"Rank: {result['rank']} | Similarity: "
                  f"{result['cosine_similarity']:.4f}")
            print(f"Source: {title}")
            print(f"File: {result['source_file']} | Page: {result['page_number']}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(result["text"])
        print("\n")
 
 
if __name__ == "__main__":
    main()

