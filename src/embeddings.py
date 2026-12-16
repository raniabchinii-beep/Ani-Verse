
import json
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings


# ==================== CONFIGURATION ====================

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

BATCH_SIZE = 16
DEVICE = "cpu"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_PATH = PROJECT_ROOT / "data" / "processed" / "anime_rag_docs.jsonl"


# ==================== EMBEDDING GENERATOR ====================

class EmbeddingGenerator:

    def __init__(self):
        """Initialize the multilingual embedding model."""

        self.model = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs={"device": DEVICE},
            encode_kwargs={
                "batch_size": BATCH_SIZE,
                "normalize_embeddings": True
            }
        )

    def load_documents(self, file_path=DOCS_PATH):
        """Load anime documents from a JSONL file."""

        documents = []

        with Path(file_path).open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    documents.append(json.loads(line))

        print(f"Documents loaded: {len(documents)}")

        return documents

    def generate_embeddings(self, texts):
        """Generate normalized embeddings for documents."""

        return self.model.embed_documents(texts)

    def generate_query_embedding(self, query):
        """Generate an embedding for a user query."""

        return self.model.embed_query(query)

    def process_documents(self, file_path=DOCS_PATH):
        """Load documents and generate aligned embeddings."""

        documents = self.load_documents(file_path)

        # Keep only documents containing valid text.
        valid_documents = [
            doc for doc in documents
            if isinstance(doc.get("text"), str) and doc["text"].strip()
        ]

        texts = [doc["text"] for doc in valid_documents]

        embeddings = self.generate_embeddings(texts)

        print("Documents processed:", len(valid_documents))
        print("Embeddings shape:", (len(embeddings), len(embeddings[0]) if embeddings else 0))

        return valid_documents, embeddings


# ==================== MAIN ====================

if __name__ == "__main__":

    generator = EmbeddingGenerator()

    documents, embeddings = generator.process_documents()

    print("\nEmbedding generation completed.")
    print("Model:", MODEL_NAME)
    print("Documents:", len(documents))
