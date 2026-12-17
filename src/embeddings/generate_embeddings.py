from __future__ import annotations
 
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
 
import numpy as np
import sentence_transformers
import torch
from sentence_transformers import SentenceTransformer
 
 
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
METADATA_FILE = PROCESSED_DIR / "embedding_metadata.jsonl"
RUN_INFO_FILE = PROCESSED_DIR / "embedding_run.json"
 
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = "cpu"
BATCH_SIZE = 8
 
REQUIRED_FIELDS = (
    "document_id",
    "source_file",
    "page_number",
    "chunk_id",
    "text",
)

def load_chunk_records(path: Path) -> tuple[list[dict], int]:
    """Read JSONL chunks, validate source fields, and skip blank text."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run Step 2 to create chunks.jsonl first."
        )
 
    records = []
    skipped_empty = 0
 
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
 
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error
 
            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} must contain a JSON object."
                )
 
            missing = [
                field for field in REQUIRED_FIELDS if field not in record
            ]
            if missing:
                raise ValueError(
                    f"Line {line_number} is missing fields: {missing}"
                )
 
            text = record["text"]
            if not isinstance(text, str):
                raise ValueError(
                    f"Line {line_number}: 'text' must be a string."
                )
 
            if not text.strip():
                skipped_empty += 1
                continue
 
            # Keep the paper title field even if it is blank in the source.
            # Do not invent a title when PDF metadata is missing.
            record.setdefault("paper_title", record.get("pdf_title", ""))
            records.append(record)
 
    if not records:
        raise ValueError("No non-empty chunks were found in chunks.jsonl.")
 
    return records, skipped_empty
 
 
def add_token_counts_and_check_limit(
    model: SentenceTransformer,
    records: list[dict],
) -> list[int]:
    """Measure token lengths and stop before silent model truncation."""
    token_counts = []
    max_length = model.max_seq_length
 
    for record in records:
        token_ids = model.tokenizer.encode(
            record["text"],
            add_special_tokens=True,
            truncation=False,
        )
        token_count = len(token_ids)
        record["embedding_token_count"] = token_count
        token_counts.append(token_count)
 
    oversized = [
        record for record in records
        if record["embedding_token_count"] > max_length
    ]
 
    if oversized:
        examples = "\n".join(
            f"- {item['source_file']} | page {item['page_number']} | "
            f"chunk {item['chunk_id']} | "
            f"{item['embedding_token_count']} tokens"
            for item in oversized[:10]
        )
        raise ValueError(
            f"{len(oversized)} chunk(s) exceed the model limit of "
            f"{max_length} word pieces. No embeddings were generated.\n"
            f"Examples:\n{examples}\n"
            "Return to Step 2 and reduce the chunk character limit, "
            "then regenerate chunks.jsonl and rerun this step."
        )
 
    return token_counts
def validate_embedding_matrix(
    embeddings: np.ndarray,
    expected_rows: int,
    expected_dimension: int,
) -> None:
    """Check the matrix before writing it to disk."""
    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2D matrix; got shape {embeddings.shape}.")
 
    if embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} vectors; got {embeddings.shape[0]}."
        )
 
    if embeddings.shape[1] != expected_dimension:
        raise ValueError(
            f"Expected dimension {expected_dimension}; got {embeddings.shape[1]}."
        )
 
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains NaN or infinite values.")
 
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Some embeddings are not unit-normalized.")
 
 
def save_outputs(
    embeddings: np.ndarray,
    records: list[dict],
    model: SentenceTransformer,
    skipped_empty: int,
    token_counts: list[int],
) -> None:
    """Save vectors and metadata in matching row order."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
 
    # Save the vector matrix as float32. Use temporary files to reduce
    # the chance of leaving a half-written output if the script is stopped.
    temp_embeddings = PROCESSED_DIR / "embeddings.tmp.npy"
    with temp_embeddings.open("wb") as output_file:
        np.save(output_file, embeddings.astype(np.float32, copy=False))
    temp_embeddings.replace(EMBEDDINGS_FILE)
 
    temp_metadata = PROCESSED_DIR / "embedding_metadata.tmp.jsonl"
    with temp_metadata.open("w", encoding="utf-8") as output_file:
        for vector_index, record in enumerate(records):
            metadata_record = dict(record)
            metadata_record["vector_index"] = vector_index
            output_file.write(
                json.dumps(metadata_record, ensure_ascii=False) + "\n"
            )
    temp_metadata.replace(METADATA_FILE)
 
    run_info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_chunks_file": "data/processed/chunks.jsonl",
        "embeddings_file": "data/processed/embeddings.npy",
        "metadata_file": "data/processed/embedding_metadata.jsonl",
        "model_name": MODEL_NAME,
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_count": int(embeddings.shape[0]),
        "dtype": str(embeddings.dtype),
        "normalized_embeddings": True,
        "model_max_seq_length": int(model.max_seq_length),
        "min_input_tokens": int(min(token_counts)),
        "max_input_tokens": int(max(token_counts)),
        "average_input_tokens": round(float(np.mean(token_counts)), 2),
        "skipped_empty_chunks": skipped_empty,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "sentence_transformers_version": sentence_transformers.__version__,
    }
 
    temp_run_info = PROCESSED_DIR / "embedding_run.tmp.json"
    with temp_run_info.open("w", encoding="utf-8") as output_file:
        json.dump(run_info, output_file, indent=2, ensure_ascii=False)
        output_file.write("\n")
    temp_run_info.replace(RUN_INFO_FILE)

def main() -> None:
    print("Medical Research Assistant - Step 3: Generate Embeddings")
    print(f"Reading chunks from: {CHUNKS_FILE}")
 
    records, skipped_empty = load_chunk_records(CHUNKS_FILE)
    print(f"Non-empty chunks: {len(records)}")
    print(f"Empty chunks skipped: {skipped_empty}")
 
    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    print(f"Selected device: {model.device}")
    print(f"Model maximum sequence length: {model.max_seq_length}")
    print(
        "Embedding dimension: "
        f"{model.get_sentence_embedding_dimension()}"
    )
 
    token_counts = add_token_counts_and_check_limit(model, records)
    print(
        "Input token range: "
        f"{min(token_counts)} to {max(token_counts)}"
    )
 
    texts = [record["text"] for record in records]
    print("Generating embeddings. This runs locally on the CPU...")
 
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device=DEVICE,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
 
    dimension = int(model.get_sentence_embedding_dimension())
    validate_embedding_matrix(
        embeddings,
        expected_rows=len(records),
        expected_dimension=dimension,
    )
 
    save_outputs(
        embeddings,
        records,
        model,
        skipped_empty,
        token_counts,
    )
 
    print("\nEmbedding generation completed successfully.")
    print(f"Matrix shape: {embeddings.shape}")
    print(f"Matrix data type: {embeddings.dtype}")
    print(f"Saved vectors: {EMBEDDINGS_FILE}")
    print(f"Saved metadata: {METADATA_FILE}")
    print(f"Saved run summary: {RUN_INFO_FILE}")
 
 
if __name__ == "__main__":
    main()

