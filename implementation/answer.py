from pathlib import Path
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv(override=True)

MODEL = "gpt-oss:latest"
DB_NAME = str(Path(__file__).parent.parent / "vector_db")

# ✅ CHANGED — use Ollama embeddings instead of HuggingFace
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:8b"
)

RETRIEVAL_K = 10

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
If relevant, use the given context to answer any question.
If you don't know the answer, say so.
Context:
{context}
"""

vectorstore = Chroma(
    persist_directory=DB_NAME,
    embedding_function=embeddings
)

# 🔥 optional but recommended improvement
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": RETRIEVAL_K, "fetch_k": 20},
)

llm = ChatOllama(
    model=MODEL,
    temperature=0
)


def fetch_context(question: str) -> list[Document]:
    """
    Retrieve relevant context documents for a question.
    """
    if not isinstance(question, str):
        question = str(question)
    return retriever.invoke(question)


def combined_question(question: str, history) -> str:
    """
    Gradio history format:
    [{"role": "user", "content": "..."}]
    """
    if not history:
        return question

    prior_user_msgs = [
        msg["content"]
        for msg in history
        if msg["role"] == "user"
    ]

    return "\n".join(prior_user_msgs + [question])


def answer_question(question: str, history) -> tuple[str, list[Document]]:
    combined = combined_question(question, history)
    docs = fetch_context(combined)

    context = "\n\n".join(doc.page_content for doc in docs)
    system_prompt = SYSTEM_PROMPT.format(context=context)

    messages = [SystemMessage(content=system_prompt)]

    for msg in history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))

    messages.append(HumanMessage(content=question))

    response = llm.invoke(messages)
    return response.content, docs