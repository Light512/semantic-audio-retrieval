import os
import faiss
import numpy as np
from audio_embedding import extract_audio_embedding

DATA_DIR = "data"
DATA_OUT="Vector_index"
embeddings = []
labels = []
paths = []

os.makedirs(DATA_OUT, exist_ok=True)

for cls in ["drums", "keys"]:
    cls_dir = os.path.join(DATA_DIR, cls)
    for f in os.listdir(cls_dir):
        if f.endswith(".wav"):
            p = os.path.join(cls_dir, f)
            emb = extract_audio_embedding(p)

            embeddings.append(emb)
            labels.append(cls)
            paths.append(p)

embeddings = np.vstack(embeddings)

# FAISS index (cosine similarity via inner product)
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

faiss.write_index(index, f"{DATA_OUT}/audio.index")
np.save(f"{DATA_OUT}/labels.npy", np.array(labels))
np.save(f"{DATA_OUT}/paths.npy", np.array(paths))

print(f"FAISS index built with {index.ntotal} vectors")
