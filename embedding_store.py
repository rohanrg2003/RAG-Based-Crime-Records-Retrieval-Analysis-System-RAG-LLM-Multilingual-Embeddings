import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

# -----------------------------
# Load embedding model
# -----------------------------
model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")

# -----------------------------
# Load Kannada crime chunks
# -----------------------------
chunks_path = Path("chunks/kannada_crime_chunks.json")

with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [chunk["content"] for chunk in chunks]

print(f"📄 Total chunks loaded: {len(texts)}")

# -----------------------------
# Create embeddings
# -----------------------------
print("🔄 Creating embeddings...")
embeddings = model.encode(texts, show_progress_bar=True)

embeddings = np.array(embeddings).astype("float32")

# -----------------------------
# Create FAISS index
# -----------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("✅ Embeddings stored in FAISS index")

# -----------------------------
# Save index and metadata
# -----------------------------
output_dir = Path("vector_store")
output_dir.mkdir(exist_ok=True)

faiss.write_index(index, str(output_dir / "faiss_index.bin"))

with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print("📦 Vector store saved successfully")
