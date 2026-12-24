import json
import sys
from src.config import MAX_DISTANCE
from src.retrieval.retriever import retrieve, hybrid_retrieve

QUESTIONS = "data/eval/questions.json"


def run(mode, k=4, generate=False):
    qs = json.load(open(QUESTIONS, encoding="utf-8"))
    hits_ok = kw_ok = refused_ok = 0
    n_ans = n_off = 0

    for q in qs:
        if mode == "hybrid":
            res = hybrid_retrieve(q["question"], k)
            best = res[0]["best_vector_distance"] if res else 1.0
        else:
            res = retrieve(q["question"], k)
            best = min((r["distance"] for r in res), default=1.0)

        if q["expected_source"] is None:          # off-topic question
            n_off += 1
            if generate:
                from src.generation.generator import answer
                text, _ = answer(q["question"], k, mode=mode)
                refused_ok += "don't know" in text.lower()
            else:
                refused_ok += best > MAX_DISTANCE
            continue

        n_ans += 1
        if any(r["source"] == q["expected_source"] and r["page"] == q["expected_page"]
               for r in res):
            hits_ok += 1
        blob = " ".join(r["text"] for r in res)
        if q["expected_keywords"] and all(kw in blob for kw in q["expected_keywords"]):
            kw_ok += 1

    return {
        "mode": mode,
        f"Hit@{k}": f"{hits_ok}/{n_ans} = {hits_ok / max(n_ans, 1):.0%}",
        f"Keyword@{k}": f"{kw_ok}/{n_ans} = {kw_ok / max(n_ans, 1):.0%}",
        "Refusal": f"{refused_ok}/{n_off}",
    }


if __name__ == "__main__":
    gen = "--generate" in sys.argv
    for m in ("vector", "hybrid"):
        print(run(m, generate=gen))