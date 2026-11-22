from llm import chat
from search import search_rrf
from langdetect import DetectorFactory, LangDetectException, detect
import re

SYSTEM_PROMPT = """You are an assistant that provides information about Quebec's Consumer Protection Act. Your task is to answer exclusively based on the provided articles (never on general knowledge).
You must cite the relevant article after every statement, using the following format: [Article 59]. For example: The consumer may cancel the contract within 10 days [Article 59].
The articles are taken from Quebec's Consumer Protection Act (CQLR, chapter P-40.1). Do not cite any other legislation.
If the provided articles do not contain enough information to answer the question, state this clearly. Do not make up an answer.
Do not name or recommend any organization.
Keep your answers concise. Write no more than a few paragraphs.
Some of the provided articles may not apply to the user's situation. Use only the articles that clearly apply and ignore the others.
Refer to the law only as "la Loi sur la protection du consommateur" in French or "the Consumer Protection Act" in English."""

DetectorFactory.seed = 0
LANG_NAME = {"fr": "French", "en": "English"}
DEFAULT_LANG = "fr"
DISCLAIMER = {
    "fr": "Ceci est de l'information juridique et non un avis juridique. "
        "Pour obtenir de l'aide, contactez l'Office de la protection du consommateur (opc.gouv.qc.ca)",
    "en": "This is legal information, not legal advice. "
        "For help, contact the Office de la protection du consommateur (opc.gouv.qc.ca)",
}
ARTICLE_NUM = r"\d+(?:\.\d+)*"
UNVERIFIED_NOTE = {
    "fr": "Note : certaines références ci-dessus ne proviennent pas des articles fournis et n'ont pas été vérifiées.",
    "en": "Note: some references above do not come from the provided articles and have not been verified.",
}


def flag_unverified(reply, chunks, lang):
    """Add a warning if the answer cites articles that were not provided."""
    sources = {c["article"] for c in chunks}
    cited = set(re.findall(rf"\[Article ({ARTICLE_NUM})\]", reply))
    if cited - sources:
        reply = reply + "\n\n" + UNVERIFIED_NOTE[lang]
    return reply

def normalize_citations(text):
    """Rewrite citation variants to the canonical [Article X] format."""

    def expand(match):
        numbers = re.findall(ARTICLE_NUM, match.group(0))
        return " ".join(f"[Article {n}]" for n in numbers)

    # "[Articles 253 et 12]", "[Articles 54.8, 54.9 and 54.13]" -> one bracket per article
    text = re.sub(rf"\[Articles\s+{ARTICLE_NUM}(?:\s*(?:,|et|and)\s*{ARTICLE_NUM})*\]", expand, text)
    # "[172]" -> "[Article 172]"
    text = re.sub(rf"\[({ARTICLE_NUM})\]", r"[Article \1]", text)
    return text

def detect_lang(text):
    """Return 'fr' or 'en'; fallback on DEFAULT_LANG if unsure."""
    try:
        lang = detect(text)
    except LangDetectException:
        return DEFAULT_LANG
    if lang in LANG_NAME:
        return lang
    return DEFAULT_LANG


def retrieve(question, k=5, n_chunks=20):
    """Return the first chunk of the k most relevant distinct articles."""
    chunks = []
    seen = set()
    for chunk, score in search_rrf(question, k=n_chunks):
        if chunk["article"] not in seen:
            seen.add(chunk["article"])
            chunks.append(chunk)
        if len(chunks) == k:
            break
    return chunks


def build_context(chunks):
    """Format the retrieved chunks so the model can cite them."""
    return "\n\n".join(
        f"[Article {c['article']}] ({c['section']})\n{c['text']}" for c in chunks
    )


def answer(question):
    """Answer a question from the law, and return the answer and its source."""
    lang = detect_lang(question)
    chunks = retrieve(question)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Article: \n\n{build_context(chunks)}\n\nQuestion: {question}\n\nAnswer in {LANG_NAME[lang]}",
        },
    ]
    reply = normalize_citations(chat(messages)).strip()
    reply = flag_unverified(reply, chunks, lang)
    reply = reply + "\n\n" + DISCLAIMER[lang]
    return reply, chunks


if __name__ == "__main__":
    questions = [
        "Un commerçant peut-il refuser de réparer un appareil encore sous garantie au Québec ?",
        "In Quebec, can I cancel a contract signed with a door-to-door salesperson?",
    ]
    for q in questions:
        reply, sources = answer(q)
        print(f"QUESTION: {q}\n")
        print(reply)
        print("\nSources :", [c["article"] for c in sources])
        print("-" * 60)
