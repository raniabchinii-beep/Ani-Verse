
import json
from tqdm import tqdm

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models


# ==========================================
# CONFIGURATION
# ==========================================

QDRANT_URL = "http://localhost:6333"

SOURCE_COLLECTION = "anime_rag_multilingual"
TARGET_COLLECTION = "anime_rag_hybrid"

SPARSE_MODEL = "Qdrant/bm25"

BATCH_SIZE = 128


# ==========================================
# INITIALIZATION
# ==========================================

def initialize_collection(client):

    if not client.collection_exists(TARGET_COLLECTION):

        print(f"Creating collection: {TARGET_COLLECTION}")

        client.create_collection(
            collection_name=TARGET_COLLECTION,

            vectors_config={
                "dense": models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE
                )
            },

            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            }
        )

    else:
        print(
            f"Collection {TARGET_COLLECTION} already exists. "
            "Resuming indexing with deterministic point IDs."
        )


# ==========================================
# EXTRACT DENSE VECTOR
# ==========================================

def extract_dense_vector(point):

    vector = point.vector

    if vector is None:
        raise ValueError(
            f"Missing vector for point {point.id}"
        )

    # Source collection uses an unnamed dense vector.
    if isinstance(vector, dict):

        if "" in vector:
            vector = vector[""]

        else:
            raise ValueError(
                f"Unexpected named vector for point {point.id}"
            )

    return [float(value) for value in vector]


# ==========================================
# HYBRID INDEXING
# ==========================================

def build_hybrid_collection():

    client = QdrantClient(url=QDRANT_URL)

    print("Initializing BM25 model...")

    sparse_model = SparseTextEmbedding(
        model_name=SPARSE_MODEL
    )

    initialize_collection(client)

    offset = None
    total_indexed = 0

    print("\nStarting hybrid indexing...")

    try:

        while True:

            # Retrieve existing points and dense vectors.
            points, next_offset = client.scroll(
                collection_name=SOURCE_COLLECTION,
                limit=BATCH_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=True
            )

            if not points:
                break

            texts = []

            for point in points:

                payload = point.payload or {}

                text = payload.get("page_content")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Missing page_content for point {point.id}"
                    )

                texts.append(text)

            # Generate sparse BM25 vectors.
            sparse_vectors = list(
                sparse_model.passage_embed(texts)
            )

            if len(sparse_vectors) != len(points):
                raise ValueError(
                    "Mismatch between documents and sparse vectors."
                )

            hybrid_points = []

            for point, sparse_vector in zip(
                points,
                sparse_vectors
            ):

                dense_vector = extract_dense_vector(point)

                hybrid_points.append(
                    models.PointStruct(
                        id=point.id,

                        vector={
                            "dense": dense_vector,

                            "bm25": models.SparseVector(
                                indices=[
                                    int(i)
                                    for i in sparse_vector.indices
                                ],
                                values=[
                                    float(v)
                                    for v in sparse_vector.values
                                ]
                            )
                        },

                        payload=point.payload
                    )
                )

            # Upsert preserves the original point IDs and payloads.
            client.upsert(
                collection_name=TARGET_COLLECTION,
                points=hybrid_points,
                wait=True
            )

            total_indexed += len(hybrid_points)

            print(
                f"Processed: {total_indexed} documents"
            )

            if next_offset is None:
                break

            offset = next_offset

        # ======================================
        # FINAL VALIDATION
        # ======================================

        result = client.count(
            collection_name=TARGET_COLLECTION,
            exact=True
        )

        source_count = client.count(
            collection_name=SOURCE_COLLECTION,
            exact=True
        ).count

        print("\n" + "=" * 50)
        print("HYBRID INDEXING RESULTS")
        print("=" * 50)

        print("Source documents:", source_count)
        print("Processed documents:", total_indexed)
        print("Stored points:", result.count)

        if result.count != source_count:
            raise RuntimeError(
                "Hybrid collection count does not match source collection."
            )

        print("\nHybrid collection created successfully!")

    finally:
        client.close()


if __name__ == "__main__":
    build_hybrid_collection()
