import json
import pickle

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CATALOG_PATH = "app/data/catalog.json"

FAISS_INDEX_PATH = "app/data/faiss.index"

EMBEDDINGS_PATH = "app/data/embeddings.pkl"


print("Loading embedding model...")

model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Loading catalog...")

with open(
    CATALOG_PATH,
    "r",
    encoding="utf-8"
) as f:

    catalog = json.load(f)

texts = []

for item in catalog:

    searchable_text = " ".join([
        item.get("name", ""),
        item.get("description", ""),
        " ".join(item.get("job_levels", [])),
        " ".join(item.get("languages", [])),
        " ".join(item.get("keys", [])),
        item.get("duration", ""),
        item.get("test_type", "")
    ])

    texts.append(searchable_text)

print("Generating embeddings...")

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    show_progress_bar=True
)

embeddings = np.array(
    embeddings,
    dtype=np.float32
)

dimension = embeddings.shape[1]

print(f"Embedding dimension: {dimension}")

print("Creating FAISS index...")

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print("Saving FAISS index...")

faiss.write_index(
    index,
    FAISS_INDEX_PATH
)

print("Saving embeddings...")

with open(
    EMBEDDINGS_PATH,
    "wb"
) as f:

    pickle.dump(embeddings, f)

print("Done.")