# week13_ingestion.py
from pymongo import MongoClient
from common import MONGO_URI, MONGO_DATABASE, MONGO_COLLECTION, prepare_chunks


def save_chunks_to_mongodb(chunks):
    """Store chunk text and metadata in MongoDB."""
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        collection = client[MONGO_DATABASE][MONGO_COLLECTION]
        collection.delete_many({})
        if chunks:
            collection.insert_many(chunks)
        client.close()
        print(f"Saved {len(chunks)} chunks in MongoDB.")
    except Exception as error:
        print("\nMongoDB connection failed.")
        print("Start MongoDB and try again.")
        print("Details:", error)


def read_chunks_from_mongodb():
    """Read chunks from MongoDB."""
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    collection = client[MONGO_DATABASE][MONGO_COLLECTION]
    chunks = list(collection.find({}, {"_id": 0}))
    client.close()
    return chunks


def run_ingestion():
    chunks = prepare_chunks(chunk_size=120, overlap=30)
    if not chunks:
        print("No course documents found. Add .txt files inside data/.")
        return
    print(f"Created {len(chunks)} chunks.")
    save_chunks_to_mongodb(chunks)


if __name__ == "__main__":
    run_ingestion()
