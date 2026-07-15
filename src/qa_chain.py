"""
qa_chain.py
-----------
Step 2 of the RAG pipeline: given a natural-language question, retrieve the
most relevant chunks from the FAISS index and pass them to an LLM along with
a prompt that instructs it to answer ONLY using that retrieved context
(context-grounded generation), reducing hallucination.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src import config

# The prompt is the key piece of "prompt design" for grounded RAG answers:
# - it tells the model to rely on the provided context
# - it tells the model what to say when the answer isn't in the context
# - it asks for citations back to the source chunks for transparency
RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant that answers questions using ONLY the
context provided below, which was retrieved from the user's own documents.

Rules:
- If the answer is not contained in the context, say
  "I don't have enough information in the documents to answer that."
- Do not use outside knowledge or make anything up.
- Keep the answer concise and directly address the question.
- After the answer, list the source chunk numbers you used, e.g. [Source 1, Source 3].

Context:
{context}

Question: {question}

Answer:"""
)


def _format_docs(docs):
    """Turn retrieved chunks into a numbered context block for the prompt."""
    return "\n\n".join(
        f"[Source {i + 1}] {doc.page_content}" for i, doc in enumerate(docs)
    )


class RAGPipeline:
    """Loads the FAISS index once and answers questions against it."""

    def __init__(self):
        embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)

        if not config.VECTORSTORE_DIR.exists():
            raise FileNotFoundError(
                "No FAISS index found. Run `python src/ingest.py` first."
            )

        self.vectorstore = FAISS.load_local(
            str(config.VECTORSTORE_DIR),
            embeddings,
            allow_dangerous_deserialization=True,  # safe: it's our own local index
        )
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.TOP_K}
        )

        self.llm = ChatOpenAI(
            model=config.OPENAI_MODEL,
            temperature=config.LLM_TEMPERATURE,
            api_key=config.OPENAI_API_KEY,
        )

        # LCEL chain: retrieve -> format context -> prompt -> LLM -> string
        self.chain = (
            {
                "context": self.retriever | _format_docs,
                "question": RunnablePassthrough(),
            }
            | RAG_PROMPT
            | self.llm
            | StrOutputParser()
        )

    def ask(self, question: str):
        """Return (answer_text, list_of_source_documents) for a question."""
        retrieved_docs = self.retriever.invoke(question)
        answer = self.chain.invoke(question)
        return answer, retrieved_docs
