# week16_rag_api.py
import requests
from common import OLLAMA_URL, OLLAMA_MODEL, prepare_chunks
from week15_evaluate_retrieval import retrieve_from_chunks


def make_context(results):
    """Build context and citation labels from retrieved chunks."""
    context_parts = []
    citations = []

    for number, item in enumerate(results, start=1):
        label = f"[{number}]"
        context_parts.append(f"{label} {item['text']}")
        citations.append({
            "citation": label,
            "source": item["source"],
            "chunk_number": item["chunk_number"]
        })

    return "\n\n".join(context_parts), citations


def generate_grounded_answer(question, context):
    """Ask a local Ollama model to answer using only the supplied context."""
    prompt = f"""
Answer the question using only the context below.
If the answer is not in the context, say:
"I could not find this information in the course material."
Do not add outside facts. Add citation labels such as [1] after claims.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=90
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except Exception:
        if not context:
            return "I could not find this information in the course material."
        return (
            "Local Ollama was not available. Here is the retrieved course "
            "material to help answer the question:\n" + context
        )


def rag_answer(question, k=3):
    chunks = prepare_chunks()
    results = retrieve_from_chunks(question, chunks, k=k)
    context, citations = make_context(results)

    if not results:
        return {
            "question": question,
            "answer": "No course material was found.",
            "citations": []
        }

    answer = generate_grounded_answer(question, context)
    return {"question": question, "answer": answer, "citations": citations}


def start_api():
    try:
        import uvicorn
        from fastapi import FastAPI
        from pydantic import BaseModel
    except ImportError:
        print("Install FastAPI and Uvicorn: pip install fastapi uvicorn")
        return

    app = FastAPI(title="Course Material RAG API")

    class QuestionRequest(BaseModel):
        question: str
        k: int = 3

    @app.post("/ask")
    def ask_question(request: QuestionRequest):
        return rag_answer(request.question, k=max(1, min(request.k, 10)))

    print("\nStarting API at http://127.0.0.1:8000")
    print("Open http://127.0.0.1:8000/docs to test the endpoint.")
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    start_api()
