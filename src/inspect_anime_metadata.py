
from pathlib import Path
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = PROJECT_ROOT / "data" / "processed" / "anime_clean.csv"


# ==========================================
# INSPECTION
# ==========================================

def inspect_anime_metadata():

    print("Loading anime dataset...")

    df = pd.read_csv(CSV_PATH)

    print("Dataset loaded successfully!")

    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)

    print("Total anime:", len(df))

    if "anime_id" in df.columns:
        print("Unique anime IDs:", df["anime_id"].nunique())

    if "name" in df.columns:
        print("Unique anime names:", df["name"].nunique())

    # ======================================
    # ANIME TYPES
    # ======================================

    print("\n" + "=" * 60)
    print("ANIME TYPES")
    print("=" * 60)

    if "type" in df.columns:

        print(
            df["type"]
            .fillna("Unknown")
            .value_counts()
            .to_string()
        )

    # ======================================
    # EXAMPLES BY TYPE
    # ======================================

    print("\n" + "=" * 60)
    print("EXAMPLES BY TYPE")
    print("=" * 60)

    if "type" in df.columns and "name" in df.columns:

        for anime_type, group in df.groupby("type"):

            print(f"\n{anime_type}:")

            for name in group["name"].head(5):
                print("  -", name)

    # ======================================
    # METADATA COLUMNS
    # ======================================

    print("\n" + "=" * 60)
    print("METADATA COLUMNS")
    print("=" * 60)

    for column in df.columns:
        print("-", column)

    # ======================================
    # DOCUMENT FREQUENCY
    # ======================================

    print("\n" + "=" * 60)
    print("MOST FREQUENT STUDIOS")
    print("=" * 60)

    if "studios" in df.columns:

        print(
            df["studios"]
            .dropna()
            .value_counts()
            .head(10)
            .to_string()
        )

    # ======================================
    # FRIEREN EXAMPLE
    # ======================================

    print("\n" + "=" * 60)
    print("FRIEREN METADATA")
    print("=" * 60)

    frieren = df[
        df["name"].str.contains(
            "Frieren",
            case=False,
            na=False
        )
    ]

    columns = [
        "anime_id",
        "name",
        "type",
        "year",
        "genres",
        "studios",
        "score",
        "episodes",
    ]

    available_columns = [
        col for col in columns if col in df.columns
    ]

    print(
        frieren[available_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nInspection completed!")


if __name__ == "__main__":
    inspect_anime_metadata()
