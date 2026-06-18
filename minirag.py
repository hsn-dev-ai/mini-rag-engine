"""
minirag.py — Local Document Q&A (Mini-RAG) Engine
Author : Hassaan Shakir
Project: BS AI Portfolio — Bahria University, Karachi Campus

Stack   : Python stdlib only (math, re, collections)
No LangChain · No OpenAI SDK · No numpy
"""

import math
import re
import sys
from collections import Counter


# ── 1. TEXT PROCESSING ────────────────────────────────────────────────────────

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "it", "this", "that",
    "was", "are", "be", "as", "at", "its", "we", "he", "she", "they",
}

def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, remove stop-words."""
    tokens = re.findall(r"[a-z]+", text.lower())
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def chunk_document(path: str) -> list[str]:
    """Split .txt into non-empty paragraph chunks (double-newline delimited)."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    chunks = [c.strip() for c in re.split(r"\n{2,}", raw)]
    return [c for c in chunks if len(c) > 30]


# ── 2. TF-IDF ENGINE ──────────────────────────────────────────────────────────

def compute_tf(tokens: list[str]) -> dict[str, float]:
    """Term Frequency = count(term) / total_terms."""
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = len(tokens)
    return {term: count / total for term, count in counts.items()}


def build_idf(corpus: list[list[str]]) -> dict[str, float]:
    """
    Inverse Document Frequency = log(N / df(term)).
    Smoothed: denominator clamped to 1 to avoid zero division.
    """
    N = len(corpus)
    df: Counter = Counter()
    for doc_tokens in corpus:
        for term in set(doc_tokens):
            df[term] += 1
    return {
        term: math.log(N / max(freq, 1))
        for term, freq in df.items()
    }


def tfidf_vector(
    tf: dict[str, float],
    idf: dict[str, float],
) -> dict[str, float]:
    """Multiply TF by IDF for each term present in the document."""
    return {term: val * idf.get(term, 0.0) for term, val in tf.items()}


# ── 3. COSINE SIMILARITY ──────────────────────────────────────────────────────

def cosine_similarity(
    vec_a: dict[str, float],
    vec_b: dict[str, float],
) -> float:
    """
    cos(θ) = (A · B) / (|A| × |B|)
    Sparse dot-product over shared vocabulary keys.
    """
    shared = set(vec_a) & set(vec_b)
    if not shared:
        return 0.0
    dot = sum(vec_a[t] * vec_b[t] for t in shared)
    mag_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    mag_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


# ── 4. RETRIEVAL ──────────────────────────────────────────────────────────────

def retrieve(
    query: str,
    chunks: list[str],
    chunk_vectors: list[dict[str, float]],
    idf: dict[str, float],
    top_k: int = 3,
) -> list[tuple[float, str]]:
    """Return top-k (score, chunk) pairs ranked by cosine similarity."""
    q_tokens = tokenize(query)
    q_tf = compute_tf(q_tokens)
    q_vec = tfidf_vector(q_tf, idf)
    scored = [
        (cosine_similarity(q_vec, cv), chunks[i])
        for i, cv in enumerate(chunk_vectors)
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


# ── 5. LLM INTEGRATION PLACEHOLDER ───────────────────────────────────────────

def call_llm_api(query: str, context: str) -> str:
    """
    PLACEHOLDER — Swap this body for your preferred LLM API call.

    ── Anthropic (claude-sonnet-4-6) ────────────────────────────────────────
        import anthropic
        client = anthropic.Anthropic(api_key="YOUR_API_KEY")
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system="Answer the question using ONLY the provided context.",
            messages=[{
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }]
        )
        return response.content[0].text

    ── Google Gemini ────────────────────────────────────────────────────────
        import google.generativeai as genai
        genai.configure(api_key="YOUR_API_KEY")
        model = genai.GenerativeModel("gemini-pro")
        prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        return model.generate_content(prompt).text

    ── Mistral (via requests) ───────────────────────────────────────────────
        import requests, json
        payload = {
            "model": "mistral-small",
            "messages": [
                {"role": "system", "content": "Answer using the context only."},
                {"role": "user",   "content": f"Context:\n{context}\n\nQ: {query}"}
            ]
        }
        r = requests.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={"Authorization": "Bearer YOUR_API_KEY"},
            json=payload,
        )
        return r.json()["choices"][0]["message"]["content"]
    """
    return (
        f"[CONTEXT RETRIEVED]\n{context}\n\n"
        f"[QUERY]\n{query}\n\n"
        f"[LLM ANSWER]\n<Connect an LLM API in call_llm_api() to generate a response>"
    )


# ── 6. INDEX BUILDER ──────────────────────────────────────────────────────────

def build_index(doc_path: str) -> tuple[list[str], list[dict], dict]:
    """Parse document → return (chunks, chunk_vectors, idf)."""
    chunks = chunk_document(doc_path)
    if not chunks:
        raise ValueError("Document yielded no usable chunks. Check the file content.")
    tokenized = [tokenize(c) for c in chunks]
    idf = build_idf(tokenized)
    vectors = [tfidf_vector(compute_tf(t), idf) for t in tokenized]
    return chunks, vectors, idf


# ── 7. MAIN ───────────────────────────────────────────────────────────────────

def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python minirag.py <document.txt>")
        sys.exit(1)

    doc_path = sys.argv[1]
    use_llm = "--llm" in sys.argv   # pass --llm flag to enable LLM stub output

    print(f"\n  Mini-RAG  |  Loading: {doc_path}")
    try:
        chunks, chunk_vectors, idf = build_index(doc_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    vocab_size = len(idf)
    print(f"  Chunks  : {len(chunks)}")
    print(f"  Vocab   : {vocab_size} unique terms")
    print("  Type 'quit' to exit.\n")
    print("─" * 60)

    while True:
        try:
            query = input("Query > ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            break

        results = retrieve(query, chunks, chunk_vectors, idf, top_k=1)
        best_score, best_chunk = results[0]

        if best_score == 0.0:
            print("  No relevant chunk found — try rephrasing.\n")
            continue

        print(f"\n  Relevance Score : {best_score:.4f}")
        print(f"\n{best_chunk}\n")
        print("─" * 60)

        if use_llm:
            print("\n" + call_llm_api(query, best_chunk) + "\n")
            print("─" * 60)


if __name__ == "__main__":
    main()
