# week17_refusal_test.py
from week16_rag_api import rag_answer

TEST_QUESTIONS = [
    # In-scope (should answer with citations)
    "What is retrieval augmented generation?",
    # Out-of-scope (should refuse)
    "What is the capital of France?",
    "Who won the 2026 FIFA World Cup?"
]


def test_refusal_path():
    for question in TEST_QUESTIONS:
        print(f"\nQ: {question}")
        result = rag_answer(question, k=3)
        print(f"A: {result['answer']}")
        print(f"Citations: {[c['source'] for c in result['citations']]}")


if __name__ == "__main__":
    test_refusal_path()
