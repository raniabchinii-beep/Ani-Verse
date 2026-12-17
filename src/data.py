"""Load and clean the Kaggle anime dataset (decisions are justified in notebooks/01_eda.ipynb)."""
import re
from functools import lru_cache

import pandas as pd

from src import config

NO_SYNOPSIS = "No synopsis has been added"
ADULT_GENRES = {"Hentai", "Erotica"}
LIST_COLUMNS = ["genres", "themes", "demographics", "studios", "producers"]


def split_list(value) -> list[str]:
    """'Action, Comedy' -> ['Action', 'Comedy'] (NaN -> [])."""
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def clean_synopsis(text) -> str | None:
    if pd.isna(text) or NO_SYNOPSIS in text:
        return None
    text = re.sub(r"\(Source:.*?\)", "", text)            # '(Source: Crunchyroll)'
    text = re.sub(r"\[Written by MAL Rewrite\]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def load_raw() -> pd.DataFrame:
    return pd.read_csv(config.DATA_PATH)


@lru_cache(maxsize=2)
def load_anime(include_adult: bool = config.INCLUDE_ADULT) -> pd.DataFrame:
    """Clean dataframe: one row per anime, list columns parsed, adult content removed."""
    df = load_raw()

    for col in LIST_COLUMNS:
        df[f"{col}_list"] = df[col].apply(split_list)

    if not include_adult:
        is_adult = df["rating"].fillna("").str.startswith("Rx") | df["genres_list"].apply(
            lambda g: bool(ADULT_GENRES & set(g))
        )
        df = df[~is_adult]

    df["synopsis"] = df["synopsis"].apply(clean_synopsis)
    df = df.dropna(subset=["synopsis"])           # nothing to retrieve without a synopsis

    df["title"] = df["english_name"].fillna(df["name"])
    df["year"] = pd.to_numeric(df["premiered"].str.extract(r"(\d{4})")[0], errors="coerce")
    df["season"] = df["premiered"].str.extract(r"^(\w+)\s+\d{4}")[0]
    return df.reset_index(drop=True)


@lru_cache(maxsize=1)
def vocabulary() -> dict[str, list[str]]:
    """Allowed genre / theme / type values (given to the LLM and to the Streamlit filters)."""
    df = load_anime()
    return {
        "genres": sorted({g for lst in df["genres_list"] for g in lst}),
        "themes": sorted({t for lst in df["themes_list"] for t in lst}),
        "types": sorted(df["type"].unique()),
    }


GENRE_ALIASES = {
    "sci fi": "Sci-Fi", "scifi": "Sci-Fi", "science fiction": "Sci-Fi",
    "slice-of-life": "Slice of Life", "sol": "Slice of Life",
    "romantic": "Romance", "scary": "Horror", "funny": "Comedy",
    "bl": "Boys Love", "yaoi": "Boys Love", "yuri": "Girls Love", "gl": "Girls Love",
    "sports": "Sports", "sport": "Sports",
}


def normalize_values(values: list[str] | None, allowed: list[str], aliases: dict | None = None) -> list[str]:
    """Map free text coming from the LLM to the exact values stored in Qdrant."""
    lookup = {a.lower(): a for a in allowed}
    aliases = aliases or {}
    out = []
    for value in values or []:
        key = value.strip().lower()
        match = lookup.get(key) or lookup.get(aliases.get(key, "").lower())
        if match and match not in out:
            out.append(match)
    return out


def filter_dataframe(df: pd.DataFrame, genres=None, exclude_genres=None, themes=None, anime_type=None,
                     min_score=None, year_from=None, year_to=None, max_episodes=None) -> pd.DataFrame:
    """Same filters as the Qdrant ones (src/retrieval.py), but on the dataframe.
    Used by the stats tools and to build the benchmark ground truth."""
    for g in genres or []:
        df = df[df["genres_list"].apply(lambda lst: g in lst)]
    for g in exclude_genres or []:
        df = df[~df["genres_list"].apply(lambda lst: g in lst)]
    for t in themes or []:
        df = df[df["themes_list"].apply(lambda lst: t in lst)]
    if anime_type:
        df = df[df["type"] == anime_type]
    if min_score:
        df = df[df["score"] >= min_score]
    if year_from:
        df = df[df["year"] >= year_from]
    if year_to:
        df = df[df["year"] <= year_to]
    if max_episodes:
        df = df[df["episodes"] <= max_episodes]
    return df
