"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy, images.json, image_vectors.npy}"""

import json, os, numpy as np
from . import config as C


def tdir(topic_id: str) -> str:
    if not topic_id.isalnum():  # blocks path traversal like ../../etc
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id, chunks, vectors):
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w") as f:
        json.dump(chunks, f)
    np.save(os.path.join(d, "vectors.npy"), vectors)


_cache = {}


def load(topic_id):
    if topic_id in _cache:
        return _cache[topic_id]
    d = tdir(topic_id)
    if not os.path.exists(os.path.join(d, "chunks.json")):
        return None
    with open(os.path.join(d, "chunks.json")) as f:
        chunks = json.load(f)
    obj = (chunks, np.load(os.path.join(d, "vectors.npy")))
    _cache[topic_id] = obj
    return obj