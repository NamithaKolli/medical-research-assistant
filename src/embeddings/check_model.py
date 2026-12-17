from sentence_transformers import SentenceTransformer
import numpy as np
 
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
 
model = SentenceTransformer(MODEL_NAME, device="cpu")
sentences = [
    "Random Forest was used to predict Type 2 diabetes.",
    "A decision-tree ensemble was evaluated for diabetes risk prediction.",
]
 
vectors = model.encode(
    sentences,
    convert_to_numpy=True,
    normalize_embeddings=True,
    device="cpu",
)
 
print("Model:", MODEL_NAME)
print("Device:", model.device)
print("Max sequence length:", model.max_seq_length)
print("Embedding shape:", vectors.shape)
print("Data type:", vectors.dtype)
print("Vector norms:", np.linalg.norm(vectors, axis=1))
print("Similarity:", float(np.dot(vectors[0], vectors[1])))
