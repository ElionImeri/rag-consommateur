import json
import re
import time
from pathlib import Path

from rag import DISCLAIMER, answer, detect_lang
from stats_corpus import load_articles

QUESTION_PATH = Path("data/eval/questions.jsonl")
RESULT_PATH = Path("data/eval/generation_results.jsonl")
CITATION = re.compile(r"\[Article\s+(\d+(?:\.\d+)*)\]")


def check(question, reply, chunks):
    """Run the automatic checks on the generated answer."""
    lang = question["lang"]
    body = reply.removesuffix(DISCLAIMER[lang]).strip()

    cited = set(CITATION.findall(body))
    sources = {c["article"] for c in chunks}
    invented = cited - sources

    return {
        "lang_ok": detect_lang(body) == lang,
        "has_citation": len(cited) > 0,
        "citations_ok": len(invented) == 0,
        "disclaimer_ok": reply.endswith(DISCLAIMER[lang]),
        "cited": sorted(cited),
        "invented": sorted(invented),
    }


if __name__ == "__main__":
    questions = load_articles(QUESTION_PATH)
    results = []
    start = time.perf_counter()
    for i, q in enumerate(questions, start=1):
        reply, chunks = answer(q["question"])
        results.append({**q, "reply": reply, **check(q, reply, chunks)})
        print(f"{i}/{len(questions)} done")
    elapsed = time.perf_counter() - start

    for key in ["lang_ok", "has_citation", "citations_ok", "disclaimer_ok"]:
        rate = sum(r[key] for r in results) / len(results)
        print(f"{key}: {rate:.1%}")
    print(f"Average time: {elapsed / len(results):.1f} s per question")

    with open(RESULT_PATH, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\nInvented citations:")
    for r in results:
        if r["invented"]:
            print(f"{r['id']}: cited {r['invented']}, not in sources.")
