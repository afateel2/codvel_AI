# Codvel AI Core

**Codvel AI Core** is the backend engine for the Codvel application.  
It uses a **Retrieval-Augmented Generation (RAG)** pipeline to generate high-quality, code-aware technical questions based on **real-world open-source projects**, not just documentation.

The system is designed to be:

- Modular
- Extensible across languages and libraries
- Deterministic and production-oriented

---

## Key Features

- Knowledge sourced from real GitHub repositories
- Semantic retrieval using vector embeddings
- LLM-powered question generation
- Topic- and difficulty-aware prompts
- Duplicate prevention (batch-level, user-level ready)
- Designed for future orchestration (hinting, discussion, tutoring)

## Tools & Tech

- **LLM Engine:** [Ollama](https://ollama.com) (Llama 3.x)
- **Vector Store:** ChromaDB (persistent local storage)
- **Backend Framework:** FastAPI
- **RAG Framework:** LangChain
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2`

## Repo Structure
```
Codvel-AI-Core/
│
├── datasets/ # Scraped and organized codebase
│ ├── Python/
│ │ ├── Error and Exception Handling/
│ │ └── List Comprehensions/
│ ├── NumPy/
│ └── Broadcasting/
│
├── GitScraper.ipynb # GitHub code collection notebook
├── ChromaIngestion.py # Code chunking & vector DB ingestion
├── LLM.py # FastAPI inference server
├── chroma_db/ # Persisted vector database
└── README.md
```
---

## Contents Overview

### 1. GitScraper.ipynb

A Jupyter notebook responsible for collecting **real-world source code** from GitHub repositories.

- Organizes code by **Library → Topic**
- Outputs a structured dataset under:

  datasets/{Library}/{Topic}/code_file.py

- Designed to be extendable to multiple languages and frameworks

---

### 2. ChromaIngestion.py

Processes the `datasets/` directory and builds the vector knowledge base.

- Chunks code intelligently
- Generates embeddings
- Stores everything in a **persistent ChromaDB instance**

### 3. LLM.py

A FastAPI server that exposes a `/generate` endpoint on port `8000`.

- Retrieves relevant code snippets from ChromaDB
- Constructs structured prompts
- Uses Ollama for controlled JSON generation
- Returns validated, deduplicated questions

## Instructions and Notes:

1. **Install Dependencies:**
   pip install fastapi uvicorn langchain_chroma langchain_huggingface langchain_text_splitters langchain_community ollama
2. **Prepare Skillsets Folder:**
   Create a folder called `datasets` filled with the Skillset folders containing the desired topics (also as folders) inside.
3. **Retreive Code Files:**
   Run the cells in GitScraper.ipynb to populate `datasets`
4. **Start Ollama:**
   - Ensure Ollama is running and you have the llama3.1:8b model, Command to do so: `ollama pull llama3.1:8b`
   - You may use a smaller model (e.g. llama3.2:3b) or other models depending on your device specifications.
5. **Ingest Data:**
   `python ChromaIngestion.py` to ingest ChromaDB
6. **Launch API:**
   python LLM.py and the API will be available at: http://localhost:8000
