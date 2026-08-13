# LLM-Efficiency RAG Agent (Local Ollama Engine)

A privacy-focused, 100% local Retrieval-Augmented Generation (RAG) service built with **FastAPI**, **LangChain (LCEL)**, **HuggingFace Embeddings**, **ChromaDB**, and **Ollama**.

The service exposes a `/ask` REST endpoint and an interactive web dashboard that answers domain-specific questions grounded in a local knowledge base (covering LLM efficiency, INT8/FP4 quantization, structural pruning, and tensor-network compression).

---

## Table of Contents
- [LLM-Efficiency RAG Agent (Local Ollama Engine)](#llm-efficiency-rag-agent-local-ollama-engine)
  - [Table of Contents](#table-of-contents)
  - [Why This Exists](#why-this-exists)
  - [System Architecture](#system-architecture)
  - [Tech Stack \& Dependencies](#tech-stack--dependencies)
  - [Prerequisites](#prerequisites)
  - [Step-by-Step Installation](#step-by-step-installation)
    - [1. Download \& Pull the Local Model](#1-download--pull-the-local-model)
    - [2. Set Up Virtual Environment (Python 3.12)](#2-set-up-virtual-environment-python-312)
    - [3. Install Dependencies](#3-install-dependencies)
  - [How to Run \& Use](#how-to-run--use)
    - [Launching the Application Server](#launching-the-application-server)
    - [1. Web Interface](#1-web-interface)
    - [2. REST API (`/ask`)](#2-rest-api-ask)
    - [3. Interactive OpenAPI Docs](#3-interactive-openapi-docs)

---

## Why This Exists

Commercial RAG implementations often rely on cloud API providers for embeddings and text generation, introducing recurring token costs, potential data privacy concerns, and strict API rate limits.

This project serves as a production-grade blueprint for an **autonomous, self-contained local AI pipeline**:
1. **Raw Ingestion**: Loads unstructured Markdown documentation from local storage.
2. **Local Vector Encoding**: Generates semantic embeddings locally using a lightweight HuggingFace transformer model.
3. **Local Vector Search**: Stores and retrieves semantic chunks via persistent ChromaDB.
4. **Grounded Generation**: Answers user queries strictly based on retrieved context using a local Ollama model (`llama3.2:1b`), eliminating hallucination risks and cloud subscription costs.

---

## System Architecture

```text
               +-----------------------+
               |   docs/*.md files     |
               +-----------+-----------+
                           |
                           v  (app/ingest.py)
               +-----------------------+
               | Text Splitting & BGE  |
               | Embeddings (Local)    |
               +-----------+-----------+
                           |
                           v
               +-----------------------+
               |  ChromaDB Vector Store|
               |     (chroma_db/)      |
               +-----------+-----------+
                           |
                           v  (Retriever)
+------------+   POST  +---+-------------------+   LCEL Chain   +-------------------+
| Web UI /   | ------> |   FastAPI Engine      | -------------> | Ollama Llama 3.2  |
| cURL Client| <------ |   (app/main.py)       | <------------- | Local LLM Engine  |
+------------+  JSON   +-----------------------+   Context Output+-------------------+
```

## Tech Stack & Dependencies

- **Runtime**: Python 3.12 (64-bit)
- **API Framework**: FastAPI 0.115.0 & Uvicorn 0.30.6
- **Orchestration**: LangChain 0.3.x, LangChain Core, LangChain Community
- **Local LLM Runner**: Ollama (langchain-ollama) with llama3.2:1b
- **Embedding Transformer**: BAAI/bge-small-en-v1.5 (langchain-huggingface)
- **Vector Storage**: ChromaDB (langchain-chroma)
- **Validation & Tooling**: Pydantic v2, Python-Dotenv, Ruff, Pytest, HTTPX

## Prerequisites

- Python 3.12 (64-bit).
- Ollama: Installed locally from [ollama.com](https://ollama.com).

## Step-by-Step Installation

### 1. Download & Pull the Local Model

Open your terminal (CMD, PowerShell, or Bash) and run:

```bash
ollama pull llama3.2:1b
```

### 2. Set Up Virtual Environment (Python 3.12)

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/rag-agent-demo.git
cd rag-agent-demo

# Create virtual environment with Python 3.12
py -3.12 -m venv venv

# Activate virtual environment
# Windows (CMD):
venv\Scripts\activate.bat
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## How to Run & Use

### Launching the Application Server

Start the Uvicorn ASGI server with hot-reload enabled:

```bash
uvicorn app.main:app --reload
```

Upon startup, the application checks `chroma_db/`. If empty or missing, it automatically parses documents in `docs/`, calculates embeddings via HuggingFace, and initializes the local index.

### 1. Web Interface

Open your browser and navigate to `http://127.0.0.1:8000`.

Type a question in the input area (e.g., "How does INT8 quantization lower memory footprint?").

Click **Ask Assistant**. The app will render the LLM response alongside the exact context chunks retrieved from ChromaDB.

### 2. REST API (`/ask`)

**Request Syntax:**

Endpoint: `POST /ask`

Headers: `Content-Type: application/json`

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between quantization and pruning?"}'
```

**Response Format:**

```json
{
  "answer": "Quantization reduces the precision of model weights (e.g., FP32 to INT8), whereas pruning removes unnecessary parameters or attention heads entirely.",
  "sources": [
    "Quantization converts floating-point weights (FP32) into lower-bit formats like INT8...",
    "Pruning sets non-essential weights or structural layers to zero to decrease parameter count..."
  ]
}
```

### 3. Interactive OpenAPI Docs

Navigate to `http://127.0.0.1:8000/docs` to test all endpoints using FastAPI's built-in Swagger UI.# rag-demo
