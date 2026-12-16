
import sys
import math
from pathlib import Path

import pandas as pd


# ======================================================
# CONFIGURATION
# ======================================================

DATA_PATH = Path("data/processed/recommendation_judgments.csv")

METRICS_PATH = Path("data/processed/recommendation_metrics.csv")

SUMMARY_PATH = Path("data/processed/recommendation_summary.csv")

ERRORS_PATH = Path("data/processed/recommendation_errors.csv")

DETAILS_PATH = Path("data/processed/recommendation_details.csv")

TOP_K = 5
CANDIDATE_POOL_SIZE = 10

VALID_RELEVANCE = [0, 1, 2]


# ======================================================
# RELEVANCE LABELS
# ======================================================

def relevance_label(value):

    labels = {
        0: "Non pertinent",
        1: "Partiellement pertinent",
        2: "Pertinent",
    }

    return labels.get(value, "Inconnu")


# ======================================================
# METRICS
# ======================================================

def precision_at_k(relevances, k=TOP_K):

    top_results = relevances[:k]

    if not top_results:
        return 0.0

    relevant_count = sum(
        relevance >= 1
        for relevance in top_results
    )

    return relevant_count / len(top_results)


def recall_at_k(relevances, k=TOP_K):

    relevant_total = sum(
        relevance >= 1
        for relevance in relevances
    )

    if relevant_total == 0:
        return 0.0

    relevant_at_k = sum(
        relevance >= 1
        for relevance in relevances[:k]
    )

    return relevant_at_k / relevant_total


def hit_rate_at_k(relevances, k=TOP_K):

    return float(
        any(
            relevance >= 1
            for relevance in relevances[:k]
        )
    )


def dcg_at_k(relevances, k=TOP_K):

    score = 0.0

    for index, relevance in enumerate(relevances[:k]):

        gain = (2 ** relevance) - 1

        discount = math.log2(index + 2)

        score += gain / discount

    return score


def ndcg_at_k(relevances, k=TOP_K):

    actual_dcg = dcg_at_k(relevances, k)

    ideal_relevances = sorted(
        relevances,
        reverse=True
    )

    ideal_dcg = dcg_at_k(
        ideal_relevances,
        k
    )

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


# ======================================================
# VALIDATE DATASET
# ======================================================

def validate_dataset(df):

    required_columns = [
        "query",
        "anime_name",
        "recommendation_rank",
        "relevance",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        print("\nMissing columns:", missing_columns)

        return False

    if df[required_columns].isna().any().any():

        print("\nMissing values detected in required columns.")

        print(
            df[
                df[required_columns].isna().any(axis=1)
            ][required_columns].to_string(index=False)
        )

        return False

    df["relevance"] = pd.to_numeric(
        df["relevance"],
        errors="coerce"
    )

    if df["relevance"].isna().any():

        print("\nInvalid or missing relevance annotations.")

        return False

    if not df["relevance"].isin(VALID_RELEVANCE).all():

        print("\nOnly relevance values 0, 1 and 2 are accepted.")

        return False

    df["recommendation_rank"] = pd.to_numeric(
        df["recommendation_rank"],
        errors="coerce"
    )

    if df["recommendation_rank"].isna().any():

        print("\nInvalid recommendation ranks.")

        return False

    if (df["recommendation_rank"] < 1).any():

        print("\nRecommendation ranks must be positive.")

        return False

    # Check duplicate anime within the same query.
    if "anime_id" in df.columns:

        identifiers = df["anime_id"].where(
            df["anime_id"].notna(),
            df["anime_name"]
        )

    else:

        identifiers = df["anime_name"]

    duplicate_keys = pd.DataFrame({
        "query": df["query"],
        "anime_identifier": identifiers,
    })

    duplicates = duplicate_keys.duplicated(
        keep=False
    )

    if duplicates.any():

        print("\nDuplicate candidates detected:")

        print(
            df.loc[
                duplicates,
                ["query", "anime_name"]
            ].to_string(index=False)
        )

        return False

    # Check that recommendation ranks are unique.
    duplicated_ranks = df.duplicated(
        subset=["query", "recommendation_rank"],
        keep=False
    )

    if duplicated_ranks.any():

        print("\nDuplicate recommendation ranks detected.")

        return False

    # Check the candidate pool size.
    counts = df.groupby("query").size()

    for query, count in counts.items():

        if count != CANDIDATE_POOL_SIZE:

            print(
                f"\nWarning: '{query}' has {count} candidates "
                f"instead of {CANDIDATE_POOL_SIZE}."
            )

    print("\nDataset validation successful.")

    return True


# ======================================================
# EVALUATE EACH QUERY
# ======================================================

def evaluate_queries(df):

    metrics_rows = []

    detail_rows = []

    error_rows = []

    for query, group in df.groupby(
        "query",
        sort=False
    ):

        group = group.sort_values(
            "recommendation_rank"
        ).copy()

        group["relevance"] = group["relevance"].astype(int)

        relevances = group["relevance"].tolist()

        top_group = group.head(TOP_K)

        top_relevances = top_group["relevance"].tolist()

        relevant_in_pool = sum(
            relevance >= 1
            for relevance in relevances
        )

        relevant_in_top_k = sum(
            relevance >= 1
            for relevance in top_relevances
        )

        metrics_rows.append({

            "query": query,

            "Candidates": len(group),

            "Relevant_in_pool": relevant_in_pool,

            "Relevant_in_Top5": relevant_in_top_k,

            "Precision@5": precision_at_k(relevances),

            "Recall@5": recall_at_k(relevances),

            "HitRate@5": hit_rate_at_k(relevances),

            "NDCG@5": ndcg_at_k(relevances),

        })

        # Detailed analysis of all candidates.
        for _, anime in group.iterrows():

            relevance = int(anime["relevance"])

            rank = int(anime["recommendation_rank"])

            detail = anime.to_dict()

            detail["relevance_label"] = relevance_label(
                relevance
            )

            detail["in_top_5"] = rank <= TOP_K

            detail["is_relevant"] = relevance >= 1

            detail_rows.append(detail)

            # Strict errors: non-relevant recommendations in Top 5.
            if rank <= TOP_K and relevance == 0:

                error_rows.append({

                    "query": query,

                    "anime_name": anime["anime_name"],

                    "recommendation_rank": rank,

                    "ranking_score": anime.get(
                        "ranking_score"
                    ),

                    "genres": anime.get("genres"),

                    "mal_score": anime.get("mal_score"),

                    "relevance": relevance,

                    "error_type": "Non pertinent dans le Top 5",

                })

    return (
        pd.DataFrame(metrics_rows),
        pd.DataFrame(detail_rows),
        pd.DataFrame(error_rows),
    )


# ======================================================
# DISPLAY RESULTS
# ======================================================

def display_results(metrics_df, errors_df):

    print("\n" + "=" * 75)

    print("ANI-VERSE RECOMMENDATION EVALUATION")

    print("=" * 75)

    print(
        metrics_df.to_string(
            index=False,
            formatters={
                "Precision@5": "{:.4f}".format,
                "Recall@5": "{:.4f}".format,
                "HitRate@5": "{:.4f}".format,
                "NDCG@5": "{:.4f}".format,
            }
        )
    )

    metric_columns = [
        "Precision@5",
        "Recall@5",
        "HitRate@5",
        "NDCG@5",
    ]

    print("\n" + "-" * 75)

    print("MACRO AVERAGE")

    print("-" * 75)

    for metric in metric_columns:

        value = metrics_df[metric].mean()

        print(f"{metric}: {value:.4f}")

    print("\n" + "=" * 75)

    print("TOP 5 ERROR ANALYSIS")

    print("=" * 75)

    print(
        "Non-relevant recommendations in Top 5:",
        len(errors_df)
    )

    if errors_df.empty:

        print("No strictly non-relevant recommendation found.")

    else:

        print(
            errors_df[
                [
                    "query",
                    "anime_name",
                    "recommendation_rank",
                    "ranking_score",
                    "genres",
                ]
            ].to_string(index=False)
        )


# ======================================================
# EVALUATION SUMMARY
# ======================================================

def save_summary(metrics_df):

    metric_columns = [
        "Precision@5",
        "Recall@5",
        "HitRate@5",
        "NDCG@5",
    ]

    summary = {
        "number_of_queries": len(metrics_df),
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "evaluation_k": TOP_K,
    }

    for metric in metric_columns:

        summary[metric] = metrics_df[metric].mean()

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSummary saved to:", SUMMARY_PATH)


# ======================================================
# MAIN EVALUATION
# ======================================================

def evaluate_dataset():

    if not DATA_PATH.exists():

        print("\nEvaluation file not found:", DATA_PATH)

        return

    df = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig"
    )

    if not validate_dataset(df):

        print("\nEvaluation stopped. Correct the dataset first.")

        return

    metrics_df, details_df, errors_df = evaluate_queries(df)

    if metrics_df.empty:

        print("\nNo queries available for evaluation.")

        return

    display_results(
        metrics_df,
        errors_df
    )

    # Save per-query metrics.
    metrics_df.to_csv(
        METRICS_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # Save all candidate details.
    details_df.to_csv(
        DETAILS_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # Save non-relevant Top 5 recommendations.
    errors_df.to_csv(
        ERRORS_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # Save macro-average summary.
    save_summary(metrics_df)

    print("\n" + "=" * 75)

    print("EVALUATION FILES GENERATED")

    print("=" * 75)

    print("Per-query metrics:", METRICS_PATH)

    print("Detailed candidates:", DETAILS_PATH)

    print("Top 5 errors:", ERRORS_PATH)

    print("Macro summary:", SUMMARY_PATH)


# ======================================================
# MAIN
# ======================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("\nUsage:")

        print("python src/evaluate_recommendations.py evaluate")

        sys.exit(1)

    mode = sys.argv[1].casefold()

    if mode == "evaluate":

        evaluate_dataset()

    elif mode == "generate":

        from aniverse_pipeline import AniVersePipeline

        # Import and use the existing generation workflow here.
        print(
            "Use your existing generate_dataset() function "
            "from the previous version to preserve your workflow."
        )

    else:

        print("\nUnknown mode:", mode)

        print("Use evaluate.")

        sys.exit(1)
