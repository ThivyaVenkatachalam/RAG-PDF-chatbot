import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import DB_DIR, EMBED_MODEL, COLLECTION_NAME, TOP_K

_embedder = SentenceTransformer(EMBED_MODEL)
_collection = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION_NAME)

# Load all chunks once for BM25 (keyword search)
_all = _collection.get(include=["documents", "metadatas"])
_ids = _all["ids"]
_docs = _all["documents"]
_metas = _all["metadatas"]
_pos = {cid: i for i, cid in enumerate(_ids)}
_bm25 = BM25Okapi([d.lower().split() for d in _docs])


def _format(cid, distance):
    i = _pos[cid]
    return {
        "text": _docs[i],
        "source": _metas[i]["source"],
        "page": _metas[i]["page"],
        "distance": distance,
    }


def retrieve(question, k=TOP_K, source=None):
    """Vector-only search. Optional source filters by PDF filename."""
    q_emb = _embedder.encode([question]).tolist()
    where = {"source": source} if source else None
    res = _collection.query(
        query_embeddings=q_emb, n_results=k, where=where
    )
    return [
        {"text": d, "source": m["source"], "page": m["page"], "distance": dist}
        for d, m, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def hybrid_retrieve(question, k=TOP_K, source=None, pool=20, rrf_k=60):
    """BM25 + vector search merged with Reciprocal Rank Fusion."""
    # 1. Vector ranking
    q_emb = _embedder.encode([question]).tolist()
    where = {"source": source} if source else None
    v = _collection.query(query_embeddings=q_emb, n_results=pool, where=where)
    v_ids = v["ids"][0]
    v_dist = dict(zip(v_ids, v["distances"][0]))

    # 2. BM25 ranking (filtered by source if given)
    scores = _bm25.get_scores(question.lower().split())
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    if source:
        order = [i for i in order if _metas[i]["source"] == source]
    b_ids = [_ids[i] for i in order[:pool]]

    # 3. Reciprocal Rank Fusion
    fused = {}
    for ranking in (v_ids, b_ids):
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)

    top = sorted(fused, key=fused.get, reverse=True)[:k]

    # Chunks found only by BM25 have no vector distance: mark with 1.0
    results = [_format(cid, v_dist.get(cid, 1.0)) for cid in top]
    best_vec = min(v_dist.values()) if v_dist else 1.0
    for r in results:
        r["best_vector_distance"] = best_vec
    return results


if __name__ == "__main__":
    q = "What was TCS's revenue growth?"
    print("--- VECTOR ---")
    for r in retrieve(q):
        print(r["source"], "p.", r["page"], "|", r["text"][:100].replace("\n", " "))
    print("\n--- HYBRID ---")
    for r in hybrid_retrieve(q):
        print(r["source"], "p.", r["page"], "|", r["text"][:100].replace("\n", " "))