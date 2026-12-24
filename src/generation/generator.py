import re
import time
from groq import Groq
from src.config import GROQ_API_KEY, LLM_MODEL, MAX_DISTANCE
from src.retrieval.retriever import retrieve, hybrid_retrieve, rerank

client = Groq(api_key=GROQ_API_KEY, timeout=30, max_retries=2)

SYSTEM = (
    "You answer questions using ONLY the provided context. "
    "If the context does not contain the answer, say you don't know. "
    "Cite every claim in plain text as [file, p. N] using the exact file name and page "
    "from the context headers. If the context covers more than one document, say which "
    "one each fact comes from."
)
CITE = re.compile(r"\[([^\[\]]+?),\s*p\.?\s*(\d+)\]")


def validate_citations(text, hits):
    valid = {(h["source"], h["page"]) for h in hits}
    cited = [(f.strip(), int(p)) for f, p in CITE.findall(text)]
    invalid = [c for c in cited if c not in valid]
    return cited, invalid


def answer(question, k=4, mode="hybrid", source=None, history=None):
    t = {}
    t0 = time.perf_counter()
    if mode == "vector":
        hits = retrieve(question, k, source)
        best = min((h["distance"] for h in hits), default=1.0)
    else:
        hits = hybrid_retrieve(question, k if mode == "hybrid" else 12, source)
        best = hits[0]["best_vector_distance"] if hits else 1.0
    t["retrieve"] = time.perf_counter() - t0

    if mode == "hybrid+rerank":
        t0 = time.perf_counter()
        hits = rerank(question, hits, k)
        t["rerank"] = time.perf_counter() - t0

    if not hits or best > MAX_DISTANCE:
        return {"answer": "I don't know based on the provided documents.",
                "sources": [], "timings": t, "invalid_citations": []}

    context = "\n\n".join(f"[{h['source']}, p. {h['page']}]\n{h['text']}" for h in hits)
    messages = [{"role": "system", "content": SYSTEM}]
    for m in (history or [])[-4:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user",
                     "content": f"Context:\n{context}\n\nQuestion: {question}"})

    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(model=LLM_MODEL, temperature=0, messages=messages)
        text = resp.choices[0].message.content
    except Exception as e:
        text = f"The language model call failed ({type(e).__name__}). Try again."
    t["generate"] = time.perf_counter() - t0

    _, invalid = validate_citations(text, hits)
    if invalid:
        text += "\n\n⚠️ Some citations could not be verified against the retrieved pages."
    return {"answer": text, "sources": hits, "timings": t, "invalid_citations": invalid}


if __name__ == "__main__":
    r = answer("What was TCS's revenue growth?", mode="hybrid+rerank")
    print(r["answer"], r["timings"], r["invalid_citations"])