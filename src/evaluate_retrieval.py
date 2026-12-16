
from hybrid_retriever import AnimeHybridRetriever
import unicodedata
import re

# ==========================================
# CONFIGURATION
# ==========================================

TOP_K = 5

# Chaque question possède un anime attendu.
# On utilise le nom canonique présent dans Qdrant.
TEST_CASES = [
    {
        "query": "Sousou no Frieren",
        "expected": "Sousou no Frieren"
    },
    {
        "query": "Frieren: Beyond Journey's End",
        "expected": "Sousou no Frieren"
    },
    {
        "query": "Padak Padak",
        "expected": "Padak Padak"
    },
    {
        "query": "Kakumei no Wakaki Sora",
        "expected": "Kakumei no Wakaki Sora"
    },
    {
        "query": "Steins;Gate: Oukoubakko no Poriomania",
        "expected": "Steins;Gate: Oukoubakko no Poriomania"
    },
    {
        "query": "Fantasy Bishoujo Juniku Ojisan to",
        "expected": "Fantasy Bishoujo Juniku Ojisan to"
    },
    {
        "query": "Otona no Bouguya-san (Rimen)",
        "expected": "Otona no Bouguya-san (Rimen)"
    },
    {
        "query": "Kogepan",
        "expected": "Kogepan"
    },
    {
        "query": "Kyoei Tankou-sho",
        "expected": "Kyoei Tankou-sho"
    },
    {
        "query": "Jin Zhan Fashi",
        "expected": "Jin Zhan Fashi"
    }
]


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def normalize(text):
    """Normalise les titres pour faciliter leur comparaison."""
    text = str(text).lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


# ==========================================
# RETRIEVAL EVALUATION
# ==========================================

def get_rank(results, expected):
    """
    Retourne le rang du premier document attendu.
    Retourne None si le document n'est pas retrouvé.
    """
    expected = normalize(expected)

    for rank, point in enumerate(results, start=1):
        metadata = (point.payload or {}).get("metadata", {})
        name = normalize(metadata.get("name", ""))

        if name == expected:
            return rank

    return None


def calculate_metrics(ranks, total_queries):
    """Calcule Hit Rate@K et MRR."""

    hits = sum(rank is not None for rank in ranks)

    reciprocal_ranks = [
        1 / rank if rank is not None else 0
        for rank in ranks
    ]

    hit_rate = hits / total_queries
    mrr = sum(reciprocal_ranks) / total_queries

    return hit_rate, mrr


# ==========================================
# MAIN
# ==========================================

def main():

    retriever = AnimeHybridRetriever()

    methods = {
        "Dense": retriever.dense_search,
        "BM25": retriever.sparse_search,
        "Hybrid": retriever.hybrid_search
    }

    ranks_by_method = {
        method: [] for method in methods
    }

    try:

        print("\n" + "=" * 75)
        print("ANIME RAG - RETRIEVAL BENCHMARK")
        print("=" * 75)

        for index, test in enumerate(TEST_CASES, start=1):

            query = test["query"]
            expected = test["expected"]

            print(f"\nTEST {index}/{len(TEST_CASES)}")
            print(f"Query    : {query}")
            print(f"Expected : {expected}")

            for method_name, search_function in methods.items():

                results = search_function(query, k=TOP_K)

                rank = get_rank(results, expected)

                ranks_by_method[method_name].append(rank)

                if rank is not None:
                    print(f"{method_name:8}: Found at rank {rank}")
                else:
                    print(f"{method_name:8}: Not found in Top {TOP_K}")

        # ==================================
        # FINAL METRICS
        # ==================================

        print("\n" + "=" * 75)
        print("FINAL EVALUATION")
        print("=" * 75)

        total = len(TEST_CASES)

        print(f"\nNumber of test queries: {total}")
        print(f"Evaluation cutoff: Top {TOP_K}\n")

        print(
            f"{'Method':<12}"
            f"{'Hit Rate@5':<18}"
            f"{'MRR':<12}"
        )

        print("-" * 42)

        for method_name, ranks in ranks_by_method.items():

            hit_rate, mrr = calculate_metrics(ranks, total)

            print(
                f"{method_name:<12}"
                f"{hit_rate * 100:>7.2f}%"
                f"{'':<10}"
                f"{mrr:.4f}"
            )

        print("\nDetailed ranks:")

        for method_name, ranks in ranks_by_method.items():
            print(f"{method_name}: {ranks}")

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
