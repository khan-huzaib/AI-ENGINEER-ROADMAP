# AI Engineer Roadmap

My hands-on path to becoming an AI Engineer: LLM basics, structured outputs, hybrid-search RAG and retrieval evaluation, built step by step.

## What is built so far

| Topic | Code |
|---|---|
| Command-line AI tutor with streaming replies and conversation history | `app/llm.py` |
| Structured LLM output, validated with Pydantic | `app/structured_llm.py`, `app/schemas.py` |
| Text chunking | `app/rag/chunking.py` |
| Hybrid search: BM25 + dense embeddings (FAISS), combined with Reciprocal Rank Fusion | `app/rag/dense_retrieval.py` |
| RAG pipeline that answers only from the retrieved context | `app/rag/rag_pipeline.py` |
| Retrieval evaluation: Recall@k, Precision@k, MRR and NDCG | `app/evaluation/` |

The RAG examples use a small set of five sample documents, for learning.

## Setup

```bash
pip install -r requirements.txt
copy .env.example .env    # Mac/Linux: cp .env.example .env
```

Add your Groq API key to `.env`.

## Run

Run these from the project root:

```bash
python app/llm.py                          # AI tutor
python app/structured_llm.py               # structured output
python -m app.rag.rag_pipeline             # ask the RAG pipeline
python -m app.evaluation.rag_evalution     # compare BM25, dense and hybrid search
```

## Progress

- [x] Day 1: Project structure, environments and Git
- [x] Day 2: LLM fundamentals, tokens, temperature and a simple chatbot
- [x] Day 3: Pydantic, JSON output and prompt engineering
- [x] Day 4: Building a RAG system
- [x] Day 5: RAG evaluation
- [x] Days 6 and 7: Complete RAG pipeline
- [x] Day 8: Structured outputs and validation

## Next

AI agents, FastAPI, PostgreSQL and pgvector, Docker, AWS, CI/CD, monitoring
