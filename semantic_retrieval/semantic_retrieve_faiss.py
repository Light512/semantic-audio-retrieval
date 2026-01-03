import faiss
import numpy as np
from semantic_retrieval.semantic_text_mapper import SemanticTextMapper

text_mapper = SemanticTextMapper()

index = faiss.read_index("Vector_index/audio.index")
labels = np.load("Vector_index/labels.npy")
paths = np.load("Vector_index/paths.npy")

def retrieve_audio(text_query, top_k=3):
    target_class , target_score = text_mapper.map_text_to_class(text_query)
    if target_class is None:
        return []


    # Get indices of that class
    class_idx = np.where(labels == target_class)[0]

    # Build class centroid
    vectors = np.array([index.reconstruct(int(i)) for i in class_idx])
    centroid = vectors.mean(axis=0, keepdims=True)
    centroid /= np.linalg.norm(centroid)

    scores, indices = index.search(centroid, top_k * 2)

    results = []
    for i in indices[0]:
        if labels[i] == target_class:
            results.append(paths[i])
        if len(results) == top_k:
            break

    return results
