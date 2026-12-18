from groq import Groq
from src.config import GROQ_API_KEY, LLM_MODEL, MAX_DISTANCE
from src.retrieval.retriever import retrieve, hybrid_retrieve

client = Groq(api_key=GROQ_API_KEY)

SYSTEM = (
    "You answer questions using ONLY the provided context. "
    "If the context does not contain the answer, say you don't know. "
    "Cite sources in plain text as [file, p. N]. "
    "If the context covers more than one company or document, say which one each fact comes from."
)


def answer(question, k=4, mode="hybrid", source=None):
    if mode == "hybrid":
        hits = hybrid_retrieve(question, k, source=source)
        best = hits[0]["best_vector_distance"] if hits else 1.0
    else:
        hits = retrieve(question, k, source=source)
        best = min((h["distance"] for h in hits), default=1.0)

    if not hits or best > MAX_DISTANCE:
        return "I don't know based on the provided documents.", []

    context = "\n\n".join(
        f"[{h['source']}, p. {h['page']}]\n{h['text']}" for h in hits
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content, hits


if __name__ == "__main__":
    text, sources = answer("What was TCS's revenue growth?")
    print(text)
    print([(s["source"], s["page"]) for s in sources])