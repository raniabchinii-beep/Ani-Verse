"""Central configuration. Same stack as the course labs (Groq + Qdrant + HuggingFace)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "top_15000_anime.csv"

# Vector DB
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "anime_hybrid"

# Models (dense / sparse / reranker are the ones used in labs 15-16)
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

LLM_MODEL = "openai/gpt-oss-20b"      # answers
JUDGE_MODEL = "openai/gpt-oss-120b"   # RAGAS judge (bigger than the answering model)

# Chunking (same values as lab 10)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# Retrieval
N_CANDIDATES = 30   # fetched from Qdrant, then reranked
TOP_K = 5           # anime given to the LLM

# Decision taken after the EDA: adult content (Hentai / Erotica / rating Rx) is NOT indexed
INCLUDE_ADULT = False
