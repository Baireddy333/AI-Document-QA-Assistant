"""
Central configuration for the RAG pipeline.
Keeping all tunables in one place makes the project easy to experiment with.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # reads variables from a local .env file, if present

# --- Paths ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore" / "faiss_index"

# --- Chunking --------------------------------------------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# --- Embeddings ------------------------------------------------------------
# Free, local, no API key required -> good for a beginner project.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# --- Retrieval -------------------------------------------------------------
TOP_K = 4  # number of chunks to retrieve per question

# --- LLM ---------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = 0.2
