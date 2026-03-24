#!/usr/bin/env python3
"""
RAG Pipeline — Input-based Retrieval-Augmented Generation using FAISS + Ollama.
Usage: python rag_pipeline.py
"""

import sys
import json
import uuid
import urllib.request
from dataclasses import dataclass

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 4
TOP_K = 3
FALLBACK = "I could not find this in the provided document."


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    uid: str  # globally unique ID (UUID4)
    index: int  # positional index — used for FAISS mapping
    text: str
    line_start: int
    line_end: int


# ---------------------------------------------------------------------------
# Stage 1: Ingestion & Chunking
# ---------------------------------------------------------------------------


def load_and_chunk(filepath: str, chunk_size: int = CHUNK_SIZE) -> list[Chunk]:
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [l.rstrip() for l in f if l.strip()]

    chunks = []
    for i, start in enumerate(range(0, len(lines), chunk_size)):
        end = min(start + chunk_size, len(lines))
        text = " ".join(lines[start:end])
        chunks.append(
            Chunk(
                uid=str(uuid.uuid4()),
                index=i,
                text=text,
                line_start=start + 1,
                line_end=end,
            )
        )

    return chunks


# ---------------------------------------------------------------------------
# Stage 2: Embedding
# ---------------------------------------------------------------------------


def embed_chunks(chunks: list[Chunk], model_name: str = EMBED_MODEL):
    model = SentenceTransformer(model_name)
    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return model, embeddings


# ---------------------------------------------------------------------------
# Stage 3: FAISS Vector Store
# ---------------------------------------------------------------------------


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(
        dim
    )  # inner product == cosine sim (L2-normalised vectors)
    index.add(embeddings)
    return index


# ---------------------------------------------------------------------------
# Stage 4: Retrieval
# ---------------------------------------------------------------------------


def retrieve(
    query: str, model, index: faiss.IndexFlatIP, chunks: list[Chunk], top_k: int = TOP_K
) -> list[Chunk]:
    q_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = index.search(q_vec, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]


# ---------------------------------------------------------------------------
# Stage 5: Answer Generation via Ollama
# ---------------------------------------------------------------------------


def build_prompt(question: str, retrieved: list[Chunk]) -> str:
    context_blocks = "\n\n".join(
        f"[UID: {c.uid} | Chunk {c.index} | lines {c.line_start}-{c.line_end}]\n{c.text}"
        for c in retrieved
    )
    return (
        f"You are a precise Q&A assistant. Answer the question using ONLY the context below.\n"
        f'If the answer is not present, reply exactly: "{FALLBACK}"\n\n'
        f"CONTEXT:\n{context_blocks}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER:"
    )


def generate_answer(prompt: str, model_name: str) -> str:
    payload = json.dumps(
        {"model": model_name, "prompt": prompt, "stream": False}
    ).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result.get("response", "").strip()
    except Exception as e:
        return f"[Ollama error] {e}\nMake sure Ollama is running: `ollama serve`"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    print("\n=== RAG Q&A Pipeline ===\n")

    filepath = input("Enter path to document (.txt): ").strip()
    model_name = (
        input("Enter Ollama model name (press Enter for llama3.2): ").strip()
        or "llama3.2"
    )

    print(f"\n[1/3] Loading & chunking '{filepath}'...")
    try:
        chunks = load_and_chunk(filepath)
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)
    print(f"      -> {len(chunks)} chunks created.")

    print(f"\n[2/3] Embedding with '{EMBED_MODEL}'...")
    embed_model, embeddings = embed_chunks(chunks)
    print(f"      -> Embedding shape: {embeddings.shape}")

    print(f"\n[3/3] Building FAISS index...")
    index = build_index(embeddings)
    print(f"      -> Index ready. {index.ntotal} vectors stored.\n")

    print("=" * 60)
    print("  RAG Q&A ready. Type your question or 'quit' to exit.")
    print("=" * 60)

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            sys.exit(0)

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        retrieved = retrieve(query, embed_model, index, chunks, TOP_K)

        print(f"\n[Retrieved {len(retrieved)} chunk(s)]")
        for c in retrieved:
            print(
                f"  * UID={c.uid} | Chunk {c.index} (lines {c.line_start}-{c.line_end}): {c.text[:80]}..."
            )

        prompt = build_prompt(query, retrieved)
        print("\n[Generating answer via Ollama...]\n")
        answer = generate_answer(prompt, model_name)

        print(f"Assistant: {answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
