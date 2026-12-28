# ContextIQ – RAG Document Intelligence

**Live Demo:** https://contextiq-g3ns7fmyjdgxumsor4aku4.streamlit.app/

**GitHub Repository:** https://github.com/Madhav5521/ContextIQ

ContextIQ is a Retrieval-Augmented Generation (RAG) application that enables users to interact with PDF documents through natural language. It combines semantic search and BM25 keyword retrieval to identify relevant information and generate context-aware answers with source citations.

## Key Features

- PDF upload and text extraction.
- Document chunking and embedding generation.
- Semantic search using Sentence Transformers.
- Keyword-based retrieval using BM25.
- Combined retrieval for improved information discovery.
- Vector storage using ChromaDB.
- AI-generated answers with source and page citations.
- Conversational interface with chat history.
- Cloud-based generation using Groq API.
- Local LLM support using Ollama.
- Benchmark-based performance evaluation.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers |
| Retrieval | Semantic Search, BM25 |
| PDF Processing | PyMuPDF |
| Cloud LLM | Groq API |
| Local LLM | Ollama |

## System Architecture

1. **Document Upload:** Users upload PDF documents.
2. **Text Extraction:** Extracts text from uploaded PDFs.
3. **Chunking:** Divides extracted text into smaller chunks.
4. **Embedding Generation:** Converts text chunks into vector representations.
5. **Indexing:** Stores document embeddings in ChromaDB.
6. **Information Retrieval:** Combines semantic search and BM25 keyword retrieval.
7. **Answer Generation:** Uses an LLM to generate answers from retrieved context.
8. **Source Attribution:** Displays relevant document sources and page references.

## Application Screenshots

### Homepage

![ContextIQ Homepage](screenshots/Homepage.png)

### AI-Generated Response

![ContextIQ AI Response](screenshots/AI%20Response.png)

### PDF Processing

![ContextIQ PDF Processing](screenshots/Processing.png)

## Evaluation Results

ContextIQ includes a benchmark-based evaluation framework to assess retrieval performance, answer quality and citation accuracy.

Latest benchmark results:

| Evaluation Metric | Result |
|---|---:|
| Precision@K | 0.25 |
| Recall@K | 1.00 |
| Mean Reciprocal Rank | 0.875 |
| Answer Token F1 | 0.305 |
| Citation Match Rate | 1.00 |
| Citation Coverage | 1.00 |
| Unsupported Citations | 0 |
| Average Retrieval Time | 0.019 seconds |
| Average Generation Time | 6.774 seconds |

*Results from the latest 12-question benchmark run. Generation latency depends on model and network conditions.*

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/Madhav5521/ContextIQ.git
cd ContextIQ
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the required environment settings and LLM credentials.

Run the application:

```bash
streamlit run app.py
```

## Deployment

ContextIQ is deployed using Streamlit Community Cloud with Groq cloud-based LLM integration.

**Live Application:** https://contextiq-g3ns7fmyjdgxumsor4aku4.streamlit.app/

## Future Improvements

- Reranking for improved retrieval relevance.
- Retrieval optimization.
- Expanded benchmark datasets.
- Improved document management and filtering.
- Further optimization of response latency.

## Author

**Madhav M Binu**

B.Tech – Computer Science and Engineering (AI & ML)
