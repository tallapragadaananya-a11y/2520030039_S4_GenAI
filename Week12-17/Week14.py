# week14_chroma_hnsw.py
import time
import numpy as np
import chromadb
from common import CHROMA_DIR, embedding_model, prepare_chunks


def create_chroma_collection(chunks, collection_name="course_material"):
    """Create a persistent Chroma collection and add document embeddings."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    if chunks:
        texts = [item["text"] for item in chunks]
        vectors = embedding_model.encode(texts, normalize_embeddings=True).tolist()
        collection.add(
            ids=[item["id"] for item in chunks],
            documents=texts,
            embeddings=vectors,
            metadatas=[
                {"source": item["source"], "chunk_number": int(item["chunk_number"])}
                for item in chunks
            ]
        )

    return collection


def test_hnsw():
    """Compare Chroma HNSW results with exact cosine-similarity results."""
    chunks = prepare_chunks()
    if len(chunks) < 2:
        print("Add more course material before running this experiment.")
        return

    collection = create_chroma_collection(chunks)
    query = input("Enter a query for HNSW testing: ").strip()
    if not query:
        print("Please enter a query.")
        return

    vectors = embedding_model.encode(
        [item["text"] for item in chunks], normalize_embeddings=True
    )
    query_vector = embedding_model.encode([query], normalize_embeddings=True)[0]

    k = min(3, len(chunks))

    start = time.perf_counter()
    exact_scores = np.dot(vectors, query_vector)
    exact_ids = [chunks[i]["id"] for i in np.argsort(exact_scores)[::-1][:k]]
    exact_time = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    result = collection.query(query_embeddings=[query_vector.tolist()], n_results=k)
    chroma_time = (time.perf_counter() - start) * 1000
    approximate_ids = result["ids"][0]

    recall = len(set(exact_ids) & set(approximate_ids)) / k

    print(f"\nExact search time: {exact_time:.3f} ms")
    print(f"Chroma search time: {chroma_time:.3f} ms")
    print(f"Recall@{k}: {recall:.3f}")
    print("Note: on a small dataset, exact and HNSW results may be identical.")


if __name__ == "__main__":
    test_hnsw()
