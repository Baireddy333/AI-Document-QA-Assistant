"""
ingest.py
---------
Step 1 of the RAG pipeline: load raw documents (.txt / .pdf), split them into
overlapping chunks, embed the chunks, and store the embeddings in a local
FAISS vector index so they can be searched semantically later.

Run directly to (re)build the index:
    python src/ingest.py
"""

from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src import config


def load_documents(data_dir: Path):
    """Load every .txt and .pdf file found in data_dir."""
    documents = []

    txt_loader = DirectoryLoader(
        str(data_dir), glob="**/*.txt", loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents.extend(txt_loader.load())

    pdf_loader = DirectoryLoader(
        str(data_dir), glob="**/*.pdf", loader_cls=PyPDFLoader,
    )
    documents.extend(pdf_loader.load())

    if not documents:
        raise FileNotFoundError(
            f"No .txt or .pdf files found in {data_dir}. Add some documents first."
        )

    return documents


def split_documents(documents):
    """Break documents into overlapping chunks so retrieval is more precise."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_vectorstore(chunks):
    """Embed chunks and persist them as a local FAISS index."""
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    config.VECTORSTORE_DIR.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(config.VECTORSTORE_DIR))
    return vectorstore


def main():
    print(f"Loading documents from {config.DATA_DIR} ...")
    documents = load_documents(config.DATA_DIR)
    print(f"Loaded {len(documents)} document(s).")

    print("Splitting into chunks ...")
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunk(s).")

    print("Embedding chunks and building FAISS index (first run downloads the "
          "embedding model, this can take a minute) ...")
    build_vectorstore(chunks)
    print(f"Done. Index saved to {config.VECTORSTORE_DIR}")


if __name__ == "__main__":
    main()
