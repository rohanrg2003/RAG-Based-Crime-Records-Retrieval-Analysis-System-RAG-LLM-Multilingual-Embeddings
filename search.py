import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

# -----------------------------
# Load embedding model
# -----------------------------
model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")

# -----------------------------
# Load FAISS index
# -----------------------------
index = faiss.read_index("vector_store/faiss_index.bin")

# -----------------------------
# Load metadata (original chunks)
# -----------------------------
with open("vector_store/metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

# -----------------------------
# Ask user for query
# -----------------------------
query = input("👮 Enter crime-related question (Kannada): ")

# -----------------------------
# Convert query to embedding
# -----------------------------
query_embedding = model.encode([query])
query_embedding = np.array(query_embedding).astype("float32")

# -----------------------------
# Search FAISS
# -----------------------------
TOP_K = 5  # number of relevant results
distances, indices = index.search(query_embedding, TOP_K)

# -----------------------------
# Display results
# -----------------------------
print("\n🔍 Relevant Past Crime Records:\n")

for rank, idx in enumerate(indices[0]):
    print(f"--- Result {rank + 1} ---")
    print(metadata[idx]["content"])
    print("\n")
