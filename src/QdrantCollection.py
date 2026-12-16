
import json
import uuid
from pathlib import Path

from tqdm import tqdm

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from embeddings import EmbeddingGenerator, MODEL_NAME


# ==================== CONFIGURATION ====================

QDRANT_URL = "http://localhost:6333"

COLLECTION_NAME = "anime_rag_multilingual"

VECTOR_SIZE = 384

BATCH_SIZE = 128

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCS_PATH = PROJECT_ROOT / "data" / "processed" / "anime_rag_docs.jsonl"


# ==================== LOAD DOCUMENTS ====================

def load_documents():

    documents = []
    document_ids = []

    with DOCS_PATH.open("r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            data = json.loads(line)

            text = data.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            metadata = dict(data.get("metadata", {}))

            # Preserve document identification and source.
            metadata["document_id"] = str(data["id"])
            metadata["source_file"] = "anime_rag_docs.jsonl"

            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata
                )
            )

            # Deterministic ID: safe for repeated indexing.
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"ani-verse-document-{data['id']}"
                )
            )

            document_ids.append(point_id)

    if len(set(document_ids)) != len(document_ids):
        raise ValueError("Duplicate document IDs detected.")

    print(f"Documents loaded: {len(documents)}")

    return documents, document_ids


# ==================== CREATE COLLECTION ====================

def initialize_collection(client):

    if not client.collection_exists(COLLECTION_NAME):

        print(f"Creating collection: {COLLECTION_NAME}")

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE
            )
        )

    else:

        print(f"Collection already exists: {COLLECTION_NAME}")

        info = client.get_collection(COLLECTION_NAME)

        vectors_config = info.config.params.vectors

        # This script expects the default unnamed vector.
        if not isinstance(vectors_config, VectorParams):
            raise ValueError(
                "Unexpected Qdrant vector configuration. "
                "Inspect the collection before indexing."
            )

        if vectors_config.size != VECTOR_SIZE:
            raise ValueError(
                f"Incorrect vector size: {vectors_config.size}. "
                f"Expected: {VECTOR_SIZE}."
            )

        if vectors_config.distance != Distance.COSINE:
            raise ValueError("Collection must use Cosine distance.")


# ==================== INDEX DOCUMENTS ====================

def index_documents():

    print("Connecting to Qdrant...")

    client = QdrantClient(url=QDRANT_URL)

    print("Preparing multilingual embedding model...")

    generator = EmbeddingGenerator()

    print("Loading anime documents...")

    documents, document_ids = load_documents()

    if not documents:
        raise ValueError("No valid documents found.")

    initialize_collection(client)

    print("Initializing Qdrant vector store...")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=generator.model
    )

    print("\nStarting indexing...")

    for start in tqdm(
        range(0, len(documents), BATCH_SIZE),
        desc="Indexing anime documents"
    ):

        end = min(start + BATCH_SIZE, len(documents))

        batch_documents = documents[start:end]
        batch_ids = document_ids[start:end]

        vector_store.add_documents(
            documents=batch_documents,
            ids=batch_ids
        )

    # Exact final count.
    result = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    )

    print("\n========== INDEXING RESULTS ==========")

    print("Embedding model:", MODEL_NAME)
    print("Collection:", COLLECTION_NAME)
    print("Expected documents:", len(documents))
    print("Stored points:", result.count)

    if result.count != len(documents):
        raise RuntimeError(
            "Indexing validation failed. "
            f"Expected {len(documents)}, found {result.count}."
        )

    print("\nAll anime documents indexed successfully!")

    client.close()


# ==================== MAIN ====================

if __name__ == "__main__":

    index_documents()
