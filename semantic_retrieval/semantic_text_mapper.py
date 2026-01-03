from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SemanticTextMapper:
    def __init__(self, threshold=0.35):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.threshold = threshold

        # Class descriptions (VERY IMPORTANT)
        self.class_descriptions = {
            "drums": [
                "drum sounds",
                "percussion instruments",
                "kick snare hi-hat",
                "rhythmic beats",
                "drum loops"
            ],
            "keys": [
                "piano sounds",
                "keyboard instruments",
                "synth melodies",
                "chord progressions",
                "keys and pads"
            ]
        }

        # Precompute class embeddings
        self.class_embeddings = {
            cls: self.model.encode(descs, normalize_embeddings=True)
            for cls, descs in self.class_descriptions.items()
        }

    def map_text_to_class(self, text):
        query_emb = self.model.encode([text], normalize_embeddings=True)

        best_class = None
        best_score = -1

        for cls, emb_matrix in self.class_embeddings.items():
            sims = cosine_similarity(query_emb, emb_matrix)
            score = sims.max()  # best matching description

            if score > best_score:
                best_score = score
                best_class = cls

        if best_score < self.threshold:
            return None

        return best_class, best_score
