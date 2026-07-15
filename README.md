# AI Document Q&A Assistant (RAG Pipeline)

## Overview
This project is an AI-powered Document Question & Answer Assistant built using the Retrieval-Augmented Generation (RAG) architecture. It enables users to upload documents, retrieve relevant information through semantic search, and generate accurate, context-aware answers using a Large Language Model (LLM).

## Features
- Upload PDF documents
- Extract text from documents
- Split text into chunks
- Generate vector embeddings
- Store embeddings in a vector database
- Semantic similarity search
- Context-aware question answering
- User-friendly interface

## Tech Stack
- Python
- LangChain
- OpenAI / Hugging Face
- FAISS / ChromaDB
- Streamlit
- PyPDF2
- Sentence Transformers

## Project Structure
```

AI-Document-QA-Assistant/
│── app.py
│── requirements.txt
│── README.md
│── data/
│── vector_store/
│── utils/
│── models/

```

## Installation

```bash
git clone https://github.com/yourusername/AI-Document-QA-Assistant.git

cd AI-Document-QA-Assistant

pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Workflow

1. Upload PDF document
2. Extract document text
3. Split text into chunks
4. Generate embeddings
5. Store embeddings in FAISS/ChromaDB
6. Retrieve relevant chunks
7. Generate answers using an LLM

## Future Enhancements

- Multi-document support
- Chat history
- Citation support
- OCR for scanned PDFs
- Voice-based queries

## Author

Baireddy
