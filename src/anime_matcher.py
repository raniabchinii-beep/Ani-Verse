
import re
import unicodedata
from pathlib import Path

import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "anime_clean.csv"

TITLE_COLUMNS = [
    "name",
    "english_name",
    "japanese_names"
]

# Alias courts ajoutés manuellement.
# On pourra enrichir ce dictionnaire progressivement.
MANUAL_ALIASES = {
    "Sousou no Frieren": ["Frieren"]
}


# ==========================================
# NORMALIZATION
# ==========================================

def normalize_title(value):
    """Normalise un titre pour faciliter la comparaison."""

    if value is None:
        return ""

    text = str(value).strip()

    if not text or text.lower() == "nan":
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()

    # Uniformiser les espaces et la ponctuation.
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# ANIME MATCHER
# ==========================================

class AnimeMatcher:

    def __init__(self, csv_path=DATA_PATH):

        print("Loading anime dataset...")

        self.df = pd.read_csv(csv_path)

        self.alias_index = {}

        self._build_index()

        print(f"Loaded anime: {len(self.df)}")
        print(f"Indexed aliases: {len(self.alias_index)}")

    def _add_alias(self, alias, anime):

        normalized = normalize_title(alias)

        if not normalized:
            return

        self.alias_index.setdefault(normalized, [])

        anime_id = anime["anime_id"]

        # Éviter les doublons.
        if not any(
            item["anime_id"] == anime_id
            for item in self.alias_index[normalized]
        ):
            self.alias_index[normalized].append(anime)

    def _build_index(self):

        for _, row in self.df.iterrows():

            anime = row.to_dict()

            # Titres provenant du dataset.
            for column in TITLE_COLUMNS:

                if column in row.index:
                    self._add_alias(row[column], anime)

            # Alias manuels.
            main_title = str(row.get("name", ""))

            for canonical_title, aliases in MANUAL_ALIASES.items():

                if normalize_title(main_title) == normalize_title(
                    canonical_title
                ):
                    for alias in aliases:
                        self._add_alias(alias, anime)

    def search(self, query):

        normalized_query = normalize_title(query)

        if not normalized_query:
            return None

        # Les alias les plus longs sont testés en premier.
        candidates = sorted(
            self.alias_index.keys(),
            key=len,
            reverse=True
        )

        for alias in candidates:

            if re.search(
                r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
                normalized_query
            ):
                matches = self.alias_index[alias]

                if len(matches) == 1:
                    return matches[0]

                # Plusieurs animes partagent cet alias.
                return {
                    "ambiguous": True,
                    "alias": alias,
                    "matches": matches
                }

        return None


# ==========================================
# DISPLAY
# ==========================================

def display_anime(anime):

    if anime is None:
        print("No anime found.")
        return

    if anime.get("ambiguous"):
        print("Ambiguous title:", anime["alias"])

        for item in anime["matches"]:
            print("-", item.get("name"))

        return

    print("\nAnime found!")
    print("-" * 45)

    fields = [
        "anime_id",
        "name",
        "english_name",
        "japanese_names",
        "type",
        "year",
        "genres",
        "studios",
        "score"
    ]

    for field in fields:
        print(f"{field}: {anime.get(field)}")


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    matcher = AnimeMatcher()

    queries = [
        "Sousou no Frieren",
        "Frieren: Beyond Journey's End",
        "What are the genres of Frieren?",
        "葬送のフリーレン",
        "Fullmetal Alchemist: Brotherhood",
        "STEINS;GATE"
    ]

    for query in queries:

        print("\n" + "=" * 60)
        print("QUERY:", query)

        result = matcher.search(query)

        display_anime(result)
