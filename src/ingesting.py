"""Chunk the anime synopses, embed them (dense + BM25) and store them in Qdrant.

Run:  python -m src.ingesting
Same recipe as labs 10 / 14 / 15: RecursiveCharacterTextSplitter -> HuggingFace embeddings
+ FastEmbed BM25 -> QdrantVectorStore (HYBRID), with a hash on the CSV so we never index twice.
"""
import hashlib
import uuid

import pandas as pd
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, PayloadSchemaType

from src import config
from src.data import load_anime
from src.retrieval import get_dense, get_sparse


def calculate_file_hash(file_path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def _none_if_nan(value):
    return None if pd.isna(value) else value


def build_header(row) -> str:
    """Repeated at the top of every chunk, so a chunk is never anonymous."""
    parts = [f"Title: {row.title}"]
    if row.name != row.title:
        parts.append(f"Original title: {row.name}")
    parts.append(f"Type: {row.type}")
    if row.genres_list:
        parts.append("Genres: " + ", ".join(row.genres_list))
    if row.themes_list:
        parts.append("Themes: " + ", ".join(row.themes_list))
    return "\n".join(parts)


def build_chunks(df: pd.DataFrame, file_hash: str = "") -> tuple[list[Document], list[str]]:
    """One anime = 1 to n chunks. Returns the chunks and a deterministic id for each of them."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks, ids = [], []

    for row in df.itertuples():
        header = build_header(row)
        metadata = {
            "anime_id": int(row.anime_id),
            "title": row.title,
            "name": row.name,
            "genres": row.genres_list,
            "themes": row.themes_list,
            "demographics": row.demographics_list,
            "studios": row.studios_list,
            "type": row.type,
            "episodes": None if pd.isna(row.episodes) else int(row.episodes),
            "score": float(row.score),
            "year": None if pd.isna(row.year) else int(row.year),
            "season": _none_if_nan(row.season),
            "source": _none_if_nan(row.source),
            "rating": _none_if_nan(row.rating),
            "rank": None if pd.isna(row.rank) else int(row.rank),
            "popularity": int(row.popularity),
            "members": int(row.members),
            "url": row.anime_url,
            "image_url": row.image_url,
            "file_hash": file_hash,
        }

        for i, piece in enumerate(splitter.split_text(row.synopsis)):
            chunks.append(Document(
                page_content=f"{header}\n\nSynopsis: {piece}",
                metadata={**metadata, "chunk": i},
            ))
            ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, f"anime/{row.anime_id}/{i}")))

    return chunks, ids


def create_or_update_qdrant_collection(batch_size: int = 256) -> str:
    file_hash = calculate_file_hash(config.DATA_PATH)

    client = QdrantClient(url=config.QDRANT_URL)
    collection_exists = client.collection_exists(config.COLLECTION_NAME)

    df = load_anime()
    chunks, ids = build_chunks(df, file_hash)
    print(f"{len(df)} anime -> {len(chunks)} chunks")

    # Skip if this exact CSV is fully indexed (same idea as lab 14). If a previous run was
    # interrupted, we simply index everything again: the ids are deterministic, so points are overwritten.
    if collection_exists:
        already = client.count(
            config.COLLECTION_NAME,
            count_filter=Filter(must=[FieldCondition(key="metadata.file_hash", match=MatchValue(value=file_hash))]),
            exact=True,
        ).count
        if already >= len(chunks):
            print("Dataset already indexed, nothing to do.")
            return "already_indexed"

    dense, sparse = get_dense(), get_sparse()      # same models as at query time (src/retrieval.py)

    first_chunks, first_ids = chunks[:batch_size], ids[:batch_size]
    if collection_exists:
        vector_store = QdrantVectorStore.from_existing_collection(
            embedding=dense,
            sparse_embedding=sparse,
            retrieval_mode=RetrievalMode.HYBRID,
            url=config.QDRANT_URL,
            collection_name=config.COLLECTION_NAME,
        )
        vector_store.add_documents(first_chunks, ids=first_ids)
    else:
        vector_store = QdrantVectorStore.from_documents(
            documents=first_chunks,
            ids=first_ids,
            embedding=dense,
            sparse_embedding=sparse,
            retrieval_mode=RetrievalMode.HYBRID,
            url=config.QDRANT_URL,
            collection_name=config.COLLECTION_NAME,
        )

    for i in range(batch_size, len(chunks), batch_size):
        vector_store.add_documents(chunks[i:i + batch_size], ids=ids[i:i + batch_size])
        print(f"  indexed {min(i + batch_size, len(chunks))}/{len(chunks)}")

    create_payload_indexes(client)
    print("Anime successfully stored in Qdrant.")
    return "indexed"


def create_payload_indexes(client: QdrantClient) -> None:
    """Indexes make the metadata filters (genre, score, year...) fast."""
    for field, schema in [("metadata.genres", PayloadSchemaType.KEYWORD),
                          ("metadata.themes", PayloadSchemaType.KEYWORD),
                          ("metadata.type", PayloadSchemaType.KEYWORD),
                          ("metadata.anime_id", PayloadSchemaType.INTEGER),
                          ("metadata.score", PayloadSchemaType.FLOAT),
                          ("metadata.year", PayloadSchemaType.INTEGER),
                          ("metadata.episodes", PayloadSchemaType.INTEGER),
                          ("metadata.file_hash", PayloadSchemaType.KEYWORD)]:
        client.create_payload_index(config.COLLECTION_NAME, field, schema)


if __name__ == "__main__":
    create_or_update_qdrant_collection()
