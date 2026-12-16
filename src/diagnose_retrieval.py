from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from retriever import AnimeRetriever

COLLECTION = "anime_rag_multilingual"

client = QdrantClient(url="http://localhost:6333")

# ==========================================
# 1. Vérifier la présence de Frieren
# ==========================================

print("\n" + "=" * 70)
print("1. DIRECT DATABASE CHECK")
print("=" * 70)

results, _ = client.scroll(
    collection_name=COLLECTION,
    scroll_filter=Filter(
        must=[
            FieldCondition(
                key="metadata.name",
                match=MatchValue(value="Sousou no Frieren")
            )
        ]
    ),
    limit=10,
    with_payload=True,
    with_vectors=False
)

if results:
    for point in results:
        metadata = point.payload.get("metadata", {})

        print("Found:", metadata.get("name"))
        print("Genres:", metadata.get("genres"))
        print("Studio:", metadata.get("studios"))
        print("Document ID:", metadata.get("document_id"))

        content = point.payload.get("page_content", "")
        print("\nStored text:")
        print(content[:1500])
else:
    print("Sousou no Frieren NOT FOUND!")

# ==========================================
# 2. Test de plusieurs formulations
# ==========================================

print("\n" + "=" * 70)
print("2. SEMANTIC SEARCH DIAGNOSTIC")
print("=" * 70)

retriever = AnimeRetriever()

queries = [
    "Sousou no Frieren",
    "Frieren: Beyond Journey's End",
    "Frieren",
    "What are the genres of Sousou no Frieren?",
    "Madhouse",
    "Fantasy adventure drama anime"
]

for query in queries:

    print("\n" + "-" * 70)
    print("QUERY:", query)

    results = retriever.search(query, k=5)

    for rank, (doc, score) in enumerate(results, start=1):
        metadata = doc.metadata

        print(
            f"{rank}. {metadata.get('name')} "
            f"| Score: {score:.4f}"
        )

client.close()