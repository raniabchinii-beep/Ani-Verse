"""Retrieval: Qdrant (dense / sparse / hybrid) + metadata filters + cross-encoder reranking.

Mirrors labs 14 (metadata), 15 (BM25 / hybrid) and 16 (reranking).
Heavy models are loaded lazily (once) so importing this file is cheap.
"""
from functools import lru_cache

from langchain_core.documents import Document
from qdrant_client.models import FieldCondition, Filter, MatchValue, Range

from src import config


# ---------------------------------------------------------------- models / store
@lru_cache(maxsize=1)
def get_dense():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=config.DENSE_MODEL)


@lru_cache(maxsize=1)
def get_sparse():
    from langchain_qdrant import FastEmbedSparse
    return FastEmbedSparse(model_name=config.SPARSE_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL)


@lru_cache(maxsize=3)
def get_store(mode: str = "hybrid"):
    """One QdrantVectorStore per retrieval mode: 'dense', 'sparse' or 'hybrid'."""
    from langchain_qdrant import QdrantVectorStore, RetrievalMode
    return QdrantVectorStore.from_existing_collection(
        embedding=get_dense(),
        sparse_embedding=get_sparse(),
        retrieval_mode=RetrievalMode(mode),
        url=config.QDRANT_URL,
        collection_name=config.COLLECTION_NAME,
    )


# ---------------------------------------------------------------- metadata filter
def build_filter(genres=None, exclude_genres=None, themes=None, anime_type=None, min_score=None,
                 year_from=None, year_to=None, max_episodes=None) -> Filter | None:
    """Translate the filters into a Qdrant Filter (AND between conditions). Empty / 0 = ignored."""
    must, must_not = [], []

    for genre in genres or []:                 # "romance AND comedy" -> one condition per genre
        must.append(FieldCondition(key="metadata.genres", match=MatchValue(value=genre)))
    for theme in themes or []:
        must.append(FieldCondition(key="metadata.themes", match=MatchValue(value=theme)))
    for genre in exclude_genres or []:
        must_not.append(FieldCondition(key="metadata.genres", match=MatchValue(value=genre)))
    if anime_type:
        must.append(FieldCondition(key="metadata.type", match=MatchValue(value=anime_type)))
    if min_score:
        must.append(FieldCondition(key="metadata.score", range=Range(gte=float(min_score))))
    if year_from or year_to:
        must.append(FieldCondition(key="metadata.year", range=Range(
            gte=int(year_from) if year_from else None,
            lte=int(year_to) if year_to else None)))
    if max_episodes:
        must.append(FieldCondition(key="metadata.episodes", range=Range(lte=int(max_episodes))))

    if not must and not must_not:
        return None
    return Filter(must=must or None, must_not=must_not or None)


# ---------------------------------------------------------------- retrieve
def retrieve(query: str, k: int = config.TOP_K, mode: str = "hybrid", use_reranker: bool = True,
             flt: Filter | None = None, n_candidates: int = config.N_CANDIDATES) -> list[Document]:
    """Search -> (rerank) -> keep the best chunk of each anime -> top k.

    A long synopsis can give several chunks of the same anime: we only keep one,
    otherwise the recommendations would contain duplicates.
    """
    documents = get_store(mode).similarity_search(query, k=n_candidates, filter=flt)

    if use_reranker and documents:
        scores = get_reranker().predict([(query, doc.page_content) for doc in documents])
        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        documents = []
        for doc, score in ranked:
            doc.metadata["rerank_score"] = float(score)
            documents.append(doc)

    seen, unique = set(), []
    for doc in documents:
        anime_id = doc.metadata["anime_id"]
        if anime_id not in seen:
            seen.add(anime_id)
            unique.append(doc)
    return unique[:k]


# ---------------------------------------------------------------- formatting
def format_doc(doc: Document, number: int) -> str:
    """What the LLM sees for one anime. The number is used for the citations [1], [2]..."""
    m = doc.metadata
    facts = [f"{m['type']}"]
    if m.get("year"):
        facts.append(str(m["year"]))
    if m.get("episodes"):
        facts.append(f"{m['episodes']} episodes")
    facts.append(f"MAL score {m['score']}")
    return f"[{number}] {m['title']} (anime_id: {m['anime_id']}) | {', '.join(facts)}\n{doc.page_content}"


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(format_doc(doc, i) for i, doc in enumerate(docs, start=1))


def docs_to_sources(docs: list[Document]) -> list[dict]:
    """Light dicts for the UI / citations."""
    return [{
        "number": i,
        "anime_id": d.metadata["anime_id"],
        "title": d.metadata["title"],
        "type": d.metadata["type"],
        "score": d.metadata["score"],
        "year": d.metadata.get("year"),
        "episodes": d.metadata.get("episodes"),
        "genres": d.metadata.get("genres", []),
        "themes": d.metadata.get("themes", []),
        "url": d.metadata.get("url"),
        "image_url": d.metadata.get("image_url"),
    } for i, d in enumerate(docs, start=1)]
