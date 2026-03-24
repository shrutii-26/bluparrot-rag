# RAG Q&A Pipeline

An interactive Retrieval-Augmented Generation (RAG) system using FAISS for vector search and Ollama for fully local LLM inference. No API keys required.

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally

---

## Setup

```bash
cd rag_project
pip install -r requirements.txt

# Ollama is likely already running. If not:
ollama serve

# Pull a model if needed:
ollama pull llama3.2
```

---

## Usage

```bash
python rag_pipeline.py
```

You will be prompted to enter inputs:

```
=== RAG Q&A Pipeline ===

Enter path to document (.txt): data/document.txt
Enter Ollama model name (press Enter for llama3.2):
```

- For the document path, always include the folder: `data/document.txt`
- For the model, press Enter to use the default (`llama3.2`) or type any pulled Ollama model name.

---

## Folder Structure

```
rag_project/
├── rag_pipeline.py
├── requirements.txt
├── README.md
└── data/
    └── document.txt
```

---

## Architecture & Data Flow

```
.txt file
    |
    v
[1] CHUNKING
    Non-overlapping groups of 3-5 lines.
    Each chunk is assigned:
      - uid        : UUID4 unique identifier
      - index      : positional index for FAISS mapping
      - text       : joined line content
      - line_start : original starting line number
      - line_end   : original ending line number
    |
    v
[2] EMBEDDING  (sentence-transformers / all-MiniLM-L6-v2)
    Each chunk text -> 384-dim L2-normalised float32 vector.
    |
    v
[3] FAISS INDEX  (IndexFlatIP)
    Inner product over L2-normalised vectors == cosine similarity.
    Index position i maps directly to chunks[i].
    |
    v
[4] RETRIEVAL
    User query embedded with the same model.
    Similarity search returns top-k most relevant chunks.
    Each result is traceable via its unique UID.
    |
    v
[5] GENERATION  (Ollama - local LLM)
    Prompt = system instruction + retrieved chunks (with UIDs) + question.
    LLM answers strictly from context.
    Falls back to hardcoded message if answer is not present.
    |
    v
  Answer printed to terminal
```

---

## Sample Outputs

**Q1: What is Retrieval-Augmented Generation?**

```
=== RAG Q&A Pipeline ===

Enter path to document (.txt): data/document.txt
Enter Ollama model name (press Enter for llama3.2):

[1/3] Loading & chunking 'data/document.txt'...
      -> 10 chunks created.

[2/3] Embedding with 'all-MiniLM-L6-v2'...
      -> Embedding shape: (10, 384)

[3/3] Building FAISS index...
      -> Index ready. 10 vectors stored.

============================================================
  RAG Q&A ready. Type your question or 'quit' to exit.
============================================================

You: What is Retrieval-Augmented Generation?

[Retrieved 3 chunk(s)]
  * UID=e3a1c847-9f2d-4b12-8c1e-3f90da72b401 | Chunk 10 (lines 41-44): Retrieval-Augmented Generation (RAG) is a technique...
  * UID=9f2d3b12-1c8e-4f90-a3d7-b204e56c1f38 | Chunk 11 (lines 45-48): Vector databases store high-dimensional numerical...
  * UID=1c8e4f90-3a72-4d01-b9f2-e845c63d2a17 | Chunk 9  (lines 37-40): NLP is the branch of AI focused on enabling machines...

[Generating answer via Ollama...]

Assistant: RAG is a technique that combines information retrieval with text generation.
It retrieves relevant documents from a knowledge base, then uses an LLM to generate
a response grounded in those documents, reducing hallucination.
```

**Q2: How does AI help in healthcare?**

```
You: How does AI help in healthcare?

[Retrieved 3 chunk(s)]
  * UID=7b3d9e12-... | Chunk 14 (lines 53-56): AI is transforming industries including healthcare...
  * UID=2a4f8c01-... | Chunk 13 (lines 49-52): Ethical considerations in AI include bias, fairness...
  * UID=5e7c2b34-... | Chunk 10 (lines 41-44): Retrieval-Augmented Generation (RAG) is a technique...

[Generating answer via Ollama...]

Assistant: In healthcare, AI assists in diagnosing diseases, drug discovery, and personalized treatment plans.
```

**Q3: What is the capital of France? (fallback test)**

```
You: What is the capital of France?

[Generating answer via Ollama...]

Assistant: I could not find this in the provided document.
```

---

## Discussion Questions

**1. Why are text embeddings necessary for an effective retrieval system?**

Keyword search matches exact tokens, which fails when the user phrases a question differently from how the document words the answer. Embeddings convert text into dense vectors where proximity reflects semantic similarity, so conceptually related queries find the right chunks even with zero shared keywords.

**2. Why use RAG instead of pasting the entire document into the LLM prompt?**

Three reasons: LLMs have context window limits so large documents simply do not fit; stuffing irrelevant text into the prompt degrades answer quality; and RAG is significantly cheaper computationally. By retrieving only the top 2-3 relevant chunks, the prompt stays small and focused, producing higher-quality grounded answers.

**3. How does chunk size impact retrieval quality?**

Small chunks (1-2 lines) produce precise embeddings but may omit necessary surrounding context. Large chunks (10+ lines) carry more context but dilute the embedding signal, making it harder to distinguish topically different sections. The 3-5 line sweet spot balances embedding specificity with enough context for coherent answer generation.

**4. What are the inherent limitations of this foundational RAG setup?**

- No chunk overlap: key sentences at boundaries may be split across chunks.
- Single-stage retrieval with no re-ranking pass.
- No persistent index: embeddings are recomputed on every run.
- Flat exhaustive search (IndexFlatIP) does not scale beyond tens of thousands of vectors.
- No conversation memory: each query is fully independent.
- Output quality is directly tied to the quality and structure of the source document.
