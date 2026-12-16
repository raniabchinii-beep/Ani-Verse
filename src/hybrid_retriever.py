
from qdrant_client import QdrantClient, models
from langchain_huggingface import HuggingFaceEmbeddings
from fastembed import SparseTextEmbedding


# ==========================================
# CONFIGURATION
# ==========================================

QDRANT_URL = "http://localhost:6333"
COLLECTION = "anime_rag_hybrid"

DENSE_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

SPARSE_MODEL = "Qdrant/bm25"

TOP_K = 5
CANDIDATE_K = 20


# ==========================================
# HYBRID RETRIEVER
# ==========================================

class AnimeHybridRetriever:

    def __init__(self):

        print("Loading dense embedding model...")

        self.dense_model = HuggingFaceEmbeddings(
            model_name=DENSE_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

        print("Loading sparse BM25 model...")

        self.sparse_model = SparseTextEmbedding(
            model_name=SPARSE_MODEL
        )

        print("Connecting to Qdrant...")

        self.client = QdrantClient(url=QDRANT_URL)

        if not self.client.collection_exists(COLLECTION):
            raise ValueError(
                f"Collection {COLLECTION} does not exist."
            )

        print("Hybrid retriever initialized!")

    # ======================================
    # VECTOR GENERATION
    # ======================================

    def _build_query_vectors(self, query):

        dense_vector = self.dense_model.embed_query(query)

        sparse_vector = list(
            self.sparse_model.query_embed(query)
        )[0]

        sparse_vector = models.SparseVector(
            indices=[
                int(i) for i in sparse_vector.indices
            ],
            values=[
                float(v) for v in sparse_vector.values
            ]
        )

        return dense_vector, sparse_vector

    # ======================================
    # DENSE SEARCH
    # ======================================

    def dense_search(self, query, k=TOP_K):

        vector = self.dense_model.embed_query(query)

        result = self.client.query_points(
            collection_name=COLLECTION,
            query=vector,
            using="dense",
            limit=k,
            with_payload=True
        )

        return result.points

    # ======================================
    # SPARSE SEARCH
    # ======================================

    def sparse_search(self, query, k=TOP_K):

        sparse_vector = list(
            self.sparse_model.query_embed(query)
        )[0]

        result = self.client.query_points(
            collection_name=COLLECTION,
            query=models.SparseVector(
                indices=[
                    int(i) for i in sparse_vector.indices
                ],
                values=[
                    float(v) for v in sparse_vector.values
                ]
            ),
            using="bm25",
            limit=k,
            with_payload=True
        )

        return result.points

    # ======================================
    # STANDARD HYBRID SEARCH
    # ======================================

    def hybrid_search(self, query, k=TOP_K):

        dense_vector, sparse_vector = (
            self._build_query_vectors(query)
        )

        result = self.client.query_points(
            collection_name=COLLECTION,

            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    limit=CANDIDATE_K
                ),

                models.Prefetch(
                    query=sparse_vector,
                    using="bm25",
                    limit=CANDIDATE_K
                )
            ],

            query=models.FusionQuery(
                fusion=models.Fusion.RRF
            ),

            limit=k,
            with_payload=True
        )

        return result.points

    # ======================================
    # FILTERED HYBRID SEARCH
    # ======================================

    def hybrid_search_filtered(
        self,
        query,
        anime_ids,
        k=None
    ):
        """
        Hybrid retrieval restricted to a list of anime IDs.

        The IDs come from the CSV after exact genre filtering.

        Qdrant still performs Dense + BM25 + RRF,
        but only among eligible anime.
        """

        if not anime_ids:
            return []

        # Normalize IDs.
        # The Qdrant payload stores anime_id as an integer
        # in the current collection.

        normalized_ids = []

        for anime_id in anime_ids:

            if anime_id is None:
                continue

            anime_id = str(anime_id).strip()

            if not anime_id:
                continue

            if anime_id.endswith(".0"):
                anime_id = anime_id[:-2]

            if anime_id.isdigit():
                normalized_ids.append(int(anime_id))
            else:
                normalized_ids.append(anime_id)

        # Remove duplicates while preserving order.

        normalized_ids = list(
            dict.fromkeys(normalized_ids)
        )

        if not normalized_ids:
            return []

        # Exact eligible anime IDs filter.

        eligible_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.anime_id",
                    match=models.MatchAny(
                        any=normalized_ids
                    )
                )
            ]
        )

        dense_vector, sparse_vector = (
            self._build_query_vectors(query)
        )

        # Retrieve all eligible candidates.
        # This avoids the old Top 20 limitation.

        retrieval_limit = (
            len(normalized_ids)
            if k is None
            else min(int(k), len(normalized_ids))
        )

        result = self.client.query_points(
            collection_name=COLLECTION,

            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    filter=eligible_filter,
                    limit=retrieval_limit
                ),

                models.Prefetch(
                    query=sparse_vector,
                    using="bm25",
                    filter=eligible_filter,
                    limit=retrieval_limit
                )
            ],

            query=models.FusionQuery(
                fusion=models.Fusion.RRF
            ),

            query_filter=eligible_filter,

            limit=retrieval_limit,
            with_payload=True
        )

        return result.points

    # ======================================
    # CLEANUP
    # ======================================

    def close(self):

        self.client.close()


# ==========================================
# DISPLAY RESULTS
# ==========================================

def display_results(title, results):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    for rank, point in enumerate(results, start=1):

        payload = point.payload or {}
        metadata = payload.get("metadata", {})

        print(
            f"{rank}. {metadata.get('name', 'Unknown')}"
        )

        print(
            f"   Anime ID: {metadata.get('anime_id')}"
        )

        print(
            f"   Genres: {metadata.get('genres', [])}"
        )

        print(
            f"   Studio: {metadata.get('studios', [])}"
        )

        print(
            f"   RRF score: {point.score:.6f}"
        )


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    retriever = AnimeHybridRetriever()

    try:

        query = "fantasy adventure anime"

        # Example IDs from the CSV.
        # These are only test IDs; the pipeline will
        # supply the real matching IDs automatically.

        test_ids = [
            14813,
            18245,
            52991
        ]

        results = retriever.hybrid_search_filtered(
            query=query,
            anime_ids=test_ids
        )

        display_results(
            "FILTERED HYBRID SEARCH",
            results
        )

    finally:

        retriever.close()
