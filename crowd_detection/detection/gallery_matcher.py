"""
gallery_matcher.py
Stores embeddings in the database so all camera processes share the same gallery.
No more in-memory dict that resets between runs.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def _get_model():
    from detection.models import PersonEmbedding
    return PersonEmbedding


def match_or_register(embedding: np.ndarray, threshold: float = 0.75) -> int:
    if embedding is None:
        return -1

    PersonEmbedding = _get_model()
    embedding = embedding.flatten().astype(np.float32)

    all_records = list(PersonEmbedding.objects.all())

    if not all_records:
        record = PersonEmbedding.objects.create(
            global_id=0,
            embedding=embedding.tobytes()
        )
        return 0

    ids    = [r.global_id for r in all_records]
    stored = np.array([np.frombuffer(r.embedding, dtype=np.float32) for r in all_records])

    sims       = cosine_similarity([embedding], stored)[0]
    best_idx   = int(np.argmax(sims))
    best_score = float(sims[best_idx])

    if best_score >= threshold:
        matched_id  = ids[best_idx]
        matched_rec = all_records[best_idx]
        old_emb     = np.frombuffer(matched_rec.embedding, dtype=np.float32)
        new_emb     = (0.95 * old_emb + 0.05 * embedding).astype(np.float32)
        matched_rec.embedding = new_emb.tobytes()
        matched_rec.save()
        return matched_id
    else:
        next_id = max(ids) + 1
        PersonEmbedding.objects.create(
            global_id=next_id,
            embedding=embedding.tobytes()
        )
        return next_id


def reset_gallery():
    from detection.models import PersonEmbedding
    PersonEmbedding.objects.all().delete()
    print("[INFO] Gallery cleared.")


def get_gallery_size() -> int:
    from detection.models import PersonEmbedding
    return PersonEmbedding.objects.count()