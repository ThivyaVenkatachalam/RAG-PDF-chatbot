import re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from src.config import DB_DIR, EMBED_MODEL, COLLECTION_NAME, TOP_K, RERANK_MODEL

_embedder = SentenceTransformer(EMBED_MODEL)
_collection = chromadb.PersistentClient(path=DB_DIR).get_or_create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
)
_reranker = None
_state = {}


def _tok(text):
    return re.findall(r"\w+", text.lower())


def refresh_index():
    """Reload all chunks into memory for BM25. Call after indexing a new PDF."""
    a = _collection.get(include=["documents", "metadatas"])
    _state["ids"], _state["docs"], _state["metas"] = a["ids"], a["documents"], a["metadatas"]
    _state["pos"] = {c: i for i, c in enumerate(a["ids"])}
    _state["bm25"] = BM25Okapi([_tok(d) for d in a["documents"]]) if a["documents"] else None


refresh_index()


def get_collection():
    return _collection


def get_embedder():
    return _embedder


def list_sources():
    return sorted({m["source"] for m in _state["metas"]})


def _item(cid, distance):
    i = _state["pos"][cid]
    m = _state["metas"][i]
    return {"text": _state["docs"][i], "source": m["source"],
            "page": m["page"], "distance": distance}


def retrieve(question, k=TOP_K, source=None):
    q = _embedder.encode([question]).tolist()
    where = {"source": source} if source else None
    r = _collection.query(query_embeddings=q, n_results=k, where=where)
    return [{"text": d, "source": m["source"], "page": m["page"], "distance": x}
            for d, m, x in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def hybrid_retrieve(question, k=TOP_K, source=None, pool=20, rrf_k=60):
    if _state["bm25"] is None:
        return []
    q = _embedder.encode([question]).tolist()
    where = {"source": source} if source else None
    v = _collection.query(query_embeddings=q, n_results=pool, where=where)
    v_ids = v["ids"][0]
    v_dist = dict(zip(v_ids, v["distances"][0]))

    scores = _state["bm25"].get_scores(_tok(question))
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    if source:
        order = [i for i in order if _state["metas"][i]["source"] == source]
    b_ids = [_state["ids"][i] for i in order[:pool]]

    fused = {}
    for ranking in (v_ids, b_ids):
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
    top = sorted(fused, key=fused.get, reverse=True)[:k]

    best = min(v_dist.values()) if v_dist else 1.0
    out = [_item(c, v_dist.get(c, 1.0)) for c in top]
    for r in out:
        r["best_vector_distance"] = best
    return out


def rerank(question, hits, k=TOP_K):
    """Cross-encoder rescoring of (question, chunk) pairs."""
    global _reranker
    if not hits:
        return hits
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    scores = _reranker.predict([(question, h["text"]) for h in hits])
    for h, s in zip(hits, scores):
        h["rerank_score"] = float(s)
    return sorted(hits, key=lambda h: -h["rerank_score"])[:k]