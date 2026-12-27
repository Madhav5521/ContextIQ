# ContextIQ

ContextIQ is a hybrid Retrieval-Augmented Generation (RAG)
application that enables users to interact with PDF documents
through natural language questions and source-grounded answers.

## Features

- PDF document upload and processing
- Semantic search using sentence-transformer embeddings
- Keyword-based retrieval using BM25
- Hybrid retrieval combining semantic and keyword search
- ChromaDB vector storage
- Source citations with page references
- Conversational interface with chat history
- Groq cloud LLM and local Ollama integration
- Retrieval and answer evaluation framework

## Technology Stack

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- BM25
- PyMuPDF
- Groq API
- Ollama

## System Architecture

1. PDF document upload
2. Text extraction and chunking
3. Embedding generation and vector storage
4. Semantic and keyword retrieval
5. Hybrid ranking
6. LLM-based answer generation
7. Answer display with source citations

## Installation

Clone the repository:

```bash
git clone https://github.com/Madhav5521/ContextIQ.git
cd ContextIQ
```

Create a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Evaluation

The project includes a benchmark-based evaluation framework
for measuring retrieval quality, answer quality and citations.

Metrics include:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- Answer Token F1
- Citation Match Rate
- Citation Coverage
- Retrieval and Generation Latency

## Project Status

Core development, hybrid retrieval, benchmark evaluation
and cloud LLM integration are complete.

## Author

Madhav M Binu