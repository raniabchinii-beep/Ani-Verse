
from anime_matcher import AnimeMatcher


class AnimeMetadataLookup:
    """
    Retrieves factual anime information directly from the cleaned CSV.

    Supported intents:
        - genres
        - studio
        - score
        - year
        - episodes
        - general

    Note:
        The synopsis is never returned automatically
        to preserve the spoiler-free behavior of Ani-Verse.
    """

    def __init__(self):
        print("Initializing Anime Metadata Lookup...")
        self.matcher = AnimeMatcher()
        print("Metadata Lookup initialized!")

    @staticmethod
    def format_value(value):
        """Format values for clean user-facing responses."""

        if value is None:
            return None

        # Convert 2023.0 -> 2023 and 28.0 -> 28
        if isinstance(value, float) and value.is_integer():
            return str(int(value))

        value = str(value).strip()

        if value.lower() in ["nan", "none", ""]:
            return None

        return value

    def answer(self, query, intent=None):
        """
        Generate a factual answer using anime metadata.

        Args:
            query (str): User question.
            intent (str): Detected intent from Query Router.

        Returns:
            str: User-facing answer.
        """

        anime = self.matcher.search(query)

        # 1. Anime not found
        if anime is None:
            return "I couldn't identify this anime in my database."

        # 2. Ambiguous anime title
        if isinstance(anime, dict) and anime.get("ambiguous"):
            return (
                "This anime title is ambiguous. "
                "Please specify the exact anime title."
            )

        # 3. General information (without synopsis)
        if intent == "general":

            safe_fields = [
                ("name", "Title"),
                ("english_name", "English title"),
                ("type", "Type"),
                ("year", "Release year"),
                ("genres", "Genres"),
                ("studios", "Studio"),
                ("score", "Score"),
            ]

            lines = []

            for column, label in safe_fields:
                value = self.format_value(anime.get(column))

                if value is not None:
                    lines.append(f"{label}: {value}")

            if not lines:
                return "No metadata is available for this anime."

            return "\n".join(lines)

        # 4. Specific factual questions
        fields = {
            "genres": ("genres", "Genres"),
            "studio": ("studios", "Studio"),
            "score": ("score", "Score"),
            "year": ("year", "Release year"),
            "episodes": ("episodes", "Number of episodes"),
        }

        # Unsupported intent
        if intent not in fields:
            return (
                "I can answer questions about genres, studios, "
                "score, release year and number of episodes."
            )

        column, label = fields[intent]

        value = self.format_value(anime.get(column))

        # Missing metadata
        if value is None:
            return f"{label} information is not available in the database."

        anime_name = self.format_value(anime.get("name"))

        return f"{anime_name}\n{label}: {value}"


# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":

    lookup = AnimeMetadataLookup()

    test_queries = [
        ("What are the genres of Frieren?", "genres"),
        ("Who produced Frieren?", "studio"),
        ("What is the score of Frieren?", "score"),
        ("When was Frieren released?", "year"),
        ("How many episodes does Frieren have?", "episodes"),
        ("Tell me about Frieren", "general"),
    ]

    for query, intent in test_queries:

        print("\n" + "=" * 60)
        print("Question:", query)
        print("Intent:", intent)
        print("-" * 60)
        print("Answer:")
        print(lookup.answer(query, intent))

    print("\n" + "=" * 60)
    print("All metadata lookup tests completed!")
