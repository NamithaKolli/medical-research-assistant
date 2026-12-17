import json
from pathlib import Path
 
import numpy as np
 
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
 
embeddings = np.load(PROCESSED_DIR / "embeddings.npy")
metadata_path = PROCESSED_DIR / "embedding_metadata.jsonl"
 
with metadata_path.open("r", encoding="utf-8") as file:
    metadata = [json.loads(line) for line in file if line.strip()]
 
print("Embedding shape:", embeddings.shape)
print("Metadata records:", len(metadata))
print("First metadata record:")
print(json.dumps(metadata[0], indent=2, ensure_ascii=False))
 
assert embeddings.ndim == 2
assert embeddings.shape[0] == len(metadata)
assert embeddings.shape[1] == 384
assert all(item["vector_index"] == i for i, item in enumerate(metadata))
 
print("All alignment checks passed.")
