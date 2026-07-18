# AI Document Q&A Assistant (RAG Pipeline)

<<<<<<< HEAD
A beginner-level **Retrieval-Augmented Generation (RAG)** pipeline built in Python
with **LangChain**. It answers natural-language questions using your own set of
`.txt` / `.pdf` documents by combining **semantic search (FAISS)** with an
**LLM API** for context-grounded answers. It also includes a small demo of
**basic tool-calling / function-calling** concepts.

## How it works

```
 data/*.txt, *.pdf
        │
        ▼
 ingest.py  ── load docs → split into chunks → embed → save FAISS index
        │
        ▼
 vectorstore/faiss_index/
        │
        ▼
 qa_chain.py ── question → retrieve top-k similar chunks → build grounded
                prompt → call LLM → answer + cited sources
        │
        ▼
 main.py  ── simple CLI loop tying it all together
```

**Key ideas demonstrated:**
- **Document ingestion & chunking** with `RecursiveCharacterTextSplitter`
- **Semantic search** over chunks using **FAISS** + Sentence-Transformer embeddings
- **Context-grounded generation**: the LLM is instructed (via prompt design) to
  answer only from retrieved context, and to say when it doesn't know
- **Basic tool calling**: the LLM can decide to call a small Python function
  (e.g. get the current date, count words) instead of just generating text

## Project structure

```
ai-document-qa-rag/
├── data/                    # put your .txt / .pdf files here
│   └── sample_document.txt  # example document to try things out
├── src/
│   ├── config.py            # paths, chunk size, model names
│   ├── ingest.py             # builds the FAISS index
│   ├── qa_chain.py           # retrieval + grounded answer generation
│   ├── tools.py               # tool-calling demo
│   └── main.py                 # CLI entry point
├── vectorstore/               # FAISS index gets saved here (git-ignored)
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

1. Clone the repo and create a virtual environment:
   ```bash
   git clone https://github.com/<your-username>/ai-document-qa-rag.git
   cd ai-document-qa-rag
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure your LLM API key:
   ```bash
   cp .env.example .env
   # then edit .env and add your OPENAI_API_KEY
   ```

4. Add documents to `data/` (a sample document is already included).

## Usage

Build the FAISS index and start asking questions:

```bash
python src/main.py
```

The first run will automatically ingest documents from `data/` if no index
exists yet. To rebuild the index manually after adding new documents:

```bash
python src/ingest.py
```

Example session:
```
Your question: What is the budget for Project Nova?

Answer: The approved budget for Project Nova is $1.2 million for fiscal
year 2024. [Source 1]

Retrieved from:
  [Source 1] data/sample_document.txt -> "The approved budget for Project Nova is $1.2 million..."
```

## Notes on the LLM API

This project uses `langchain-openai`'s `ChatOpenAI` by default, but the
`src/qa_chain.py` and `src/tools.py` LLM setup can be swapped for any other
LangChain-supported chat model (e.g. `langchain-anthropic`'s `ChatAnthropic`)
with minimal changes — only the import and the model init line need to change.

## Possible next steps

- Add a Streamlit or Gradio UI on top of `qa_chain.py`
- Support more file types (`.docx`, `.md`, `.csv`)
- Add conversation memory for follow-up questions
- Evaluate retrieval quality with a small test set of Q&A pairs

## License

MIT
=======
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
>>>>>>> 6649595a0e59a671f02bfff50b42878a39457262
