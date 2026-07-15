"""
main.py
-------
Command-line entry point for the AI Document Q&A Assistant.

Usage:
    python src/main.py
"""

from src import config
from src.qa_chain import RAGPipeline
from src.tools import run_tool_calling_demo

TOOL_TRIGGERS = ("today", "current date", "word count", "count the words")


def print_sources(source_docs):
    for i, doc in enumerate(source_docs, start=1):
        source_name = doc.metadata.get("source", "unknown")
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"  [Source {i}] {source_name} -> \"{preview}...\"")


def main():
    if not config.VECTORSTORE_DIR.exists():
        print("No index found yet. Building it now from documents in data/ ...")
        from src import ingest
        ingest.main()

    print("\nLoading RAG pipeline (embeddings + FAISS index + LLM) ...")
    pipeline = RAGPipeline()
    print("Ready! Ask questions about your documents. Type 'exit' to quit.\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not question:
            continue

        # basic routing: if the question looks like a "tool" question
        # (not something answerable from documents), demo tool calling instead
        if any(trigger in question.lower() for trigger in TOOL_TRIGGERS):
            print("\n[Using tool-calling demo instead of document retrieval]")
            print(run_tool_calling_demo(question))
            print()
            continue

        answer, sources = pipeline.ask(question)
        print(f"\nAnswer: {answer}\n")
        print("Retrieved from:")
        print_sources(sources)
        print()


if __name__ == "__main__":
    main()
