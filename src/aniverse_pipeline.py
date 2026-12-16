
import math
import re
from pathlib import Path

import pandas as pd

from query_router import AnimeQueryRouter
from metadata_lookup import AnimeMetadataLookup
from hybrid_retriever import AnimeHybridRetriever


class AniVersePipeline:

    # ==================================================
    # CONFIGURATION
    # ==================================================

    ALLOWED_TYPES = {"tv", "movie", "ona", "ova"}

    TOP_K = 5
    CANDIDATE_K = 30

    # Experimental weights. Validate them through evaluation.
    WEIGHTS = {
        "genres": 0.55,
        "themes": 0.15,
        "demographics": 0.10,
        "type": 0.10,
        "retrieval": 0.05,
        "quality": 0.05,
    }

    AVAILABLE_GENRES = {
        "action", "adventure", "comedy", "drama",
        "fantasy", "horror", "mystery", "romance",
        "sci-fi", "slice of life", "sports",
        "supernatural", "suspense", "ecchi",
        "avant garde", "award winning", "girls love",
        "boys love", "hentai",
    }

    # ==================================================
    # INITIALIZATION
    # ==================================================

    def __init__(self):

        print("\nInitializing Ani-Verse Pipeline...")

        self.router = AnimeQueryRouter()
        self.metadata_lookup = AnimeMetadataLookup()
        self.retriever = AnimeHybridRetriever()

        csv_path = Path("data/processed/anime_clean.csv")

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {csv_path}"
            )

        self.df = pd.read_csv(
            csv_path,
            dtype={"anime_id": str}
        )

        self.metadata_index = {}

        for _, row in self.df.iterrows():

            anime_id = self.normalize_id(
                row.get("anime_id")
            )

            if anime_id is not None:
                self.metadata_index[anime_id] = row.to_dict()

        self.available_genres = set(self.AVAILABLE_GENRES)

        for value in self.df["genres"].dropna():

            for genre in self.parse_list(value):
                self.available_genres.add(
                    self.normalize_genre(genre)
                )

        valid_ranks = pd.to_numeric(
            self.df["rank"],
            errors="coerce"
        ).dropna()

        self.max_rank = (
            float(valid_ranks.max())
            if not valid_ranks.empty
            else 1.0
        )

        print(
            f"Loaded metadata: {len(self.metadata_index)} anime"
        )

        print(
            f"Available genres: {len(self.available_genres)}"
        )

        print("\nAni-Verse Pipeline initialized successfully!")

    # ==================================================
    # UTILITIES
    # ==================================================

    @staticmethod
    def normalize_id(value):

        if value is None:
            return None

        value = str(value).strip()

        if value.casefold() in {"", "nan", "none", "null"}:
            return None

        if value.endswith(".0") and value[:-2].isdigit():
            value = value[:-2]

        return value

    @staticmethod
    def normalize_title(title):

        if title is None:
            return ""

        title = str(title).casefold()

        title = re.sub(r"[^\w\s]", " ", title)

        return " ".join(title.split())

    @staticmethod
    def normalize_genre(genre):

        if genre is None:
            return ""

        return " ".join(
            str(genre).casefold().strip().split()
        )

    @staticmethod
    def safe_float(value):

        try:
            number = float(value)

            if math.isnan(number) or math.isinf(number):
                return None

            return number

        except (TypeError, ValueError):
            return None

    @staticmethod
    def is_missing(value):

        if value is None:
            return True

        try:
            return bool(pd.isna(value))

        except (TypeError, ValueError):
            return False

    @staticmethod
    def parse_list(value):

        if value is None:
            return []

        if isinstance(value, (list, tuple, set)):
            items = value

        elif isinstance(value, str):
            items = value.split(",")

        else:

            try:
                if pd.isna(value):
                    return []

            except (TypeError, ValueError):
                pass

            items = str(value).split(",")

        return [
            str(item).strip()
            for item in items
            if item is not None
            and str(item).strip().casefold()
            not in {"", "nan", "none", "null"}
        ]

    # ==================================================
    # GENRE NORMALIZATION
    # ==================================================

    @classmethod
    def normalize_genre_set(cls, genres):

        return {
            cls.normalize_genre(genre)
            for genre in genres
            if cls.normalize_genre(genre)
        }

    # ==================================================
    # QUERY ANALYSIS
    # ==================================================

    def extract_requested_genres(self, query):

        query = str(query).casefold()

        requested = set()

        sorted_genres = sorted(
            self.available_genres,
            key=len,
            reverse=True
        )

        for genre in sorted_genres:

            escaped = re.escape(genre)

            pattern = (
                r"(?<!\w)"
                + escaped
                + r"(?!\w)"
            )

            if re.search(pattern, query):
                requested.add(genre)

        return requested

    def build_recommendation_query(
        self,
        query,
        source_anime
    ):

        if source_anime is None:
            return query

        genres = self.parse_list(
            source_anime.get("genres")
        )

        themes = self.parse_list(
            source_anime.get("themes")
        )

        demographics = self.parse_list(
            source_anime.get("demographics")
        )

        characteristics = (
            genres
            + themes
            + demographics
        )

        if not characteristics:
            return query

        return " ".join(characteristics) + " anime"

    # ==================================================
    # METADATA SIMILARITY
    # ==================================================

    @staticmethod
    def calculate_jaccard_similarity(
        values_a,
        values_b
    ):

        set_a = {
            str(value).casefold().strip()
            for value in values_a
            if str(value).strip()
        }

        set_b = {
            str(value).casefold().strip()
            for value in values_b
            if str(value).strip()
        }

        if not set_a or not set_b:
            return None

        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))

        return intersection / union if union else None

    @classmethod
    def calculate_genre_coverage(
        cls,
        requested_genres,
        candidate_genres
    ):

        requested = cls.normalize_genre_set(
            requested_genres
        )

        candidate = cls.normalize_genre_set(
            candidate_genres
        )

        if not requested:
            return None

        return (
            len(requested.intersection(candidate))
            / len(requested)
        )

    @classmethod
    def matches_exact_genres(
        cls,
        requested_genres,
        candidate_genres
    ):

        requested = cls.normalize_genre_set(
            requested_genres
        )

        candidate = cls.normalize_genre_set(
            candidate_genres
        )

        if not requested or not candidate:
            return False

        # Strict matching: no missing or additional genres.
        return requested == candidate

    def calculate_genre_score(
        self,
        source_anime,
        candidate,
        requested_genres
    ):

        candidate_genres = self.parse_list(
            candidate.get("genres")
        )

        # Anime-to-anime recommendation: Jaccard similarity.
        if source_anime is not None:

            source_genres = self.parse_list(
                source_anime.get("genres")
            )

            return self.calculate_jaccard_similarity(
                source_genres,
                candidate_genres
            )

        # Explicit genre recommendation: strict matching.
        if requested_genres:

            if self.matches_exact_genres(
                requested_genres,
                candidate_genres
            ):
                return 1.0

            return 0.0

        return None

    @staticmethod
    def calculate_demographic_similarity(
        source_demographics,
        candidate_demographics
    ):

        if (
            not source_demographics
            or not candidate_demographics
        ):
            return None

        return AniVersePipeline.calculate_jaccard_similarity(
            source_demographics,
            candidate_demographics
        )

    @staticmethod
    def calculate_type_similarity(
        source_type,
        candidate_type
    ):

        if (
            AniVersePipeline.is_missing(source_type)
            or AniVersePipeline.is_missing(candidate_type)
        ):
            return None

        source_type = str(source_type).casefold().strip()
        candidate_type = str(candidate_type).casefold().strip()

        return 1.0 if source_type == candidate_type else 0.5

    # ==================================================
    # QUALITY SCORE
    # ==================================================

    def calculate_quality_score(self, anime):

        score = self.safe_float(
            anime.get("score")
        )

        if score is None:
            return None

        return max(0.0, min(score / 10.0, 1.0))

    # ==================================================
    # SOURCE ANIME FILTERING
    # ==================================================

    def is_source_anime(
        self,
        candidate,
        source_anime
    ):

        if source_anime is None:
            return False

        source_id = self.normalize_id(
            source_anime.get("anime_id")
        )

        candidate_id = self.normalize_id(
            candidate.get("anime_id")
        )

        if source_id and candidate_id == source_id:
            return True

        source_name = self.normalize_title(
            source_anime.get("name")
        )

        candidate_name = self.normalize_title(
            candidate.get("name")
        )

        # Exclude source and derivative titles.
        if (
            source_name
            and candidate_name
            and candidate_name.startswith(source_name)
        ):
            return True

        return False

    def is_allowed_type(self, anime):

        anime_type = anime.get("type")

        if self.is_missing(anime_type):
            return False

        anime_type = str(anime_type).strip().casefold()

        return anime_type in self.ALLOWED_TYPES

    # ==================================================
    # MULTI-CRITERIA RERANKING
    # ==================================================

    def calculate_metadata_score(
        self,
        candidate,
        source_anime,
        requested_genres,
        retrieval_rank
    ):

        criteria = {}

        # 1. Genre score.
        genre_score = self.calculate_genre_score(
            source_anime=source_anime,
            candidate=candidate,
            requested_genres=requested_genres
        )

        if genre_score is not None:
            criteria["genres"] = genre_score

        # 2. Theme similarity.
        if source_anime is not None:

            source_themes = self.parse_list(
                source_anime.get("themes")
            )

            candidate_themes = self.parse_list(
                candidate.get("themes")
            )

            theme_score = self.calculate_jaccard_similarity(
                source_themes,
                candidate_themes
            )

            if theme_score is not None:
                criteria["themes"] = theme_score

        # 3. Demographic similarity.
        if source_anime is not None:

            source_demographics = self.parse_list(
                source_anime.get("demographics")
            )

            candidate_demographics = self.parse_list(
                candidate.get("demographics")
            )

            demographic_score = (
                self.calculate_demographic_similarity(
                    source_demographics,
                    candidate_demographics
                )
            )

            if demographic_score is not None:
                criteria["demographics"] = demographic_score

        # 4. Type similarity.
        if source_anime is not None:

            type_score = self.calculate_type_similarity(
                source_anime.get("type"),
                candidate.get("type")
            )

            if type_score is not None:
                criteria["type"] = type_score

        # 5. Hybrid retrieval score.
        if retrieval_rank is not None and retrieval_rank >= 1:

            retrieval_score = 1.0 / math.log2(
                retrieval_rank + 1
            )

            criteria["retrieval"] = retrieval_score

        # 6. Quality score.
        quality_score = self.calculate_quality_score(
            candidate
        )

        if quality_score is not None:
            criteria["quality"] = quality_score

        # Adaptive weight normalization.
        total_weight = sum(
            self.WEIGHTS[name]
            for name in criteria
        )

        if total_weight == 0:
            return 0.0, criteria

        final_score = sum(
            self.WEIGHTS[name] * value
            for name, value in criteria.items()
        ) / total_weight

        return final_score, criteria

    def rerank_candidates(
        self,
        candidates,
        source_anime,
        requested_genres
    ):

        for anime in candidates:

            score, criteria = self.calculate_metadata_score(
                candidate=anime,
                source_anime=source_anime,
                requested_genres=requested_genres,
                retrieval_rank=anime.get("retrieval_rank")
            )

            anime["ranking_score"] = round(score, 4)

            anime["criteria_scores"] = {
                key: round(value, 4)
                for key, value in criteria.items()
            }

        # Higher recommendation score first.
        # Smaller popularity rank breaks ties.
        def sorting_key(anime):

            popularity = self.safe_float(
                anime.get("popularity")
            )

            if popularity is None:
                popularity = float("inf")

            return (
                anime["ranking_score"],
                -popularity
            )

        candidates.sort(
            key=sorting_key,
            reverse=True
        )

        return candidates

    # ==================================================
    # METADATA LOOKUP
    # ==================================================

    def metadata_search(
        self,
        query,
        intent
    ):

        answer = self.metadata_lookup.answer(
            query=query,
            intent=intent
        )

        return {
            "route": "metadata_lookup",
            "intent": intent,
            "answer": answer,
            "sources": ["anime_clean.csv"],
        }

    # ==================================================
    # HYBRID RETRIEVAL + STRICT FILTERING
    # ==================================================

    def hybrid_search(
        self,
        query,
        source_anime=None
    ):

        search_query = self.build_recommendation_query(
            query,
            source_anime
        )

        print("\nRetrieval query:", search_query)

        is_genre_search = source_anime is None

        if source_anime is not None:

            requested_genres = self.normalize_genre_set(
                self.parse_list(source_anime.get("genres"))
            )

        else:

            requested_genres = self.extract_requested_genres(
                query
            )

        print(
            "\nRequested genres:",
            sorted(requested_genres)
        )

        # --------------------------------------------------
        # RETRIEVAL
        # --------------------------------------------------

        if is_genre_search and requested_genres:

            print("Genre matching mode: STRICT")

            eligible_ids = []

            for _, row in self.df.iterrows():

                anime = row.to_dict()

                if not self.is_allowed_type(anime):
                    continue

                candidate_genres = self.parse_list(
                    anime.get("genres")
                )

                if not self.matches_exact_genres(
                    requested_genres,
                    candidate_genres
                ):
                    continue

                anime_id = self.normalize_id(
                    anime.get("anime_id")
                )

                if anime_id is not None:
                    eligible_ids.append(anime_id)

            # Remove duplicate IDs while preserving order.
            eligible_ids = list(dict.fromkeys(eligible_ids))

            print(
                "Eligible anime after CSV filtering:",
                len(eligible_ids)
            )

            if eligible_ids:

                results = self.retriever.hybrid_search_filtered(
                    query=search_query,
                    anime_ids=eligible_ids
                )

            else:
                results = []

        else:

            if source_anime is not None:
                print("Recommendation mode: ANIME SIMILARITY")
            else:
                print("Genre matching mode: NOT APPLICABLE")

            results = self.retriever.hybrid_search(
                search_query,
                k=self.CANDIDATE_K
            )

        # --------------------------------------------------
        # PROCESS RETRIEVED CANDIDATES
        # --------------------------------------------------

        candidates = []
        seen_ids = set()

        for retrieval_rank, point in enumerate(results, start=1):

            payload = point.payload or {}
            metadata = payload.get("metadata", {})

            anime_id = self.normalize_id(
                metadata.get("anime_id")
            )

            if anime_id is None or anime_id in seen_ids:
                continue

            seen_ids.add(anime_id)

            # Enrich Qdrant payload with CSV metadata.
            csv_metadata = self.metadata_index.get(
                anime_id,
                {}
            )

            anime = {
                **metadata,
                **csv_metadata,
            }

            anime["anime_id"] = anime_id

            if self.is_missing(anime.get("name")):
                anime["name"] = "Unknown"

            anime["similarity_score"] = point.score
            anime["retrieval_rank"] = retrieval_rank

            # Keep only supported anime types.
            if not self.is_allowed_type(anime):
                continue

            # Exclude source anime and derivatives.
            if self.is_source_anime(anime, source_anime):
                continue

            # Defensive strict genre check.
            if is_genre_search and requested_genres:

                candidate_genres = self.parse_list(
                    anime.get("genres")
                )

                if not self.matches_exact_genres(
                    requested_genres,
                    candidate_genres
                ):
                    continue

            candidates.append(anime)

        print(
            "\nCandidates after filtering:",
            len(candidates)
        )

        # --------------------------------------------------
        # RERANKING
        # --------------------------------------------------

        candidates = self.rerank_candidates(
            candidates=candidates,
            source_anime=source_anime,
            requested_genres=requested_genres
        )

        anime_results = candidates[:self.TOP_K]

        for rank, anime in enumerate(anime_results, start=1):
            anime["recommendation_rank"] = rank

        # --------------------------------------------------
        # RESPONSE FORMATTING
        # --------------------------------------------------

        if not anime_results:

            if is_genre_search and requested_genres:

                answer = (
                    "No anime with exactly these genres were found: "
                    + ", ".join(sorted(requested_genres))
                    + ". Try a broader search."
                )

            else:

                answer = (
                    "No relevant anime were found in the database. "
                    "Try another query."
                )

        else:

            answer_lines = [
                "Here are the most relevant anime I found:\n"
            ]

            for anime in anime_results:

                answer_lines.append(
                    f"{anime['recommendation_rank']}. {anime['name']}"
                )

                genres = self.parse_list(
                    anime.get("genres")
                )

                if genres:
                    answer_lines.append(
                        f"   Genres: {', '.join(genres)}"
                    )

                studios = self.parse_list(
                    anime.get("studios")
                )

                if studios:
                    answer_lines.append(
                        f"   Studio: {', '.join(studios)}"
                    )

                year = self.safe_float(anime.get("year"))

                if year is not None:
                    answer_lines.append(
                        f"   Year: {int(year)}"
                    )

                score = self.safe_float(anime.get("score"))

                if score is not None:
                    answer_lines.append(
                        f"   Score: {score:.2f}"
                    )

                answer_lines.append(
                    f"   Recommendation score: "
                    f"{anime['ranking_score']:.4f}"
                )

                answer_lines.append("   Scoring details:")

                for criterion, value in anime[
                    "criteria_scores"
                ].items():

                    answer_lines.append(
                        f"      {criterion}: {value:.4f}"
                    )

                answer_lines.append("")

            answer = "\n".join(answer_lines)

        return {
            "route": "hybrid_search",
            "intent": "recommendation_or_general",
            "answer": answer,
            "results": anime_results,
            "sources": [
                "Qdrant: anime_rag_hybrid",
                "CSV: anime_clean.csv",
            ],
        }

    # ==================================================
    # MAIN PIPELINE
    # ==================================================

    def ask(self, query):

        print("\n" + "=" * 70)
        print("ANI-VERSE")
        print("=" * 70)

        print("User query:", query)

        routing = self.router.route(query)

        route = routing["route"]
        intent = routing["intent"]
        source_anime = routing.get("anime")

        print("\nDetected intent:", intent)
        print("Selected route:", route)

        if (
            source_anime
            and not source_anime.get("ambiguous")
        ):

            print(
                "Identified anime:",
                source_anime.get("name")
            )

        if route == "clarification":

            return {
                "route": "clarification",
                "intent": intent,
                "answer": (
                    "Your query matches multiple anime titles. "
                    "Please specify which anime you mean."
                ),
            }

        if route == "metadata_lookup":

            result = self.metadata_search(
                query=query,
                intent=intent
            )

        elif route == "hybrid_search":

            result = self.hybrid_search(
                query=query,
                source_anime=source_anime
            )

        else:

            result = {
                "route": "unknown",
                "intent": intent,
                "answer": "I couldn't process your question.",
            }

        print("\n" + "-" * 70)
        print("ANI-VERSE RESPONSE")
        print("-" * 70)

        print(result["answer"])

        print(
            "\nSource:",
            result.get("sources", [])
        )

        return result

    # ==================================================
    # CLEANUP
    # ==================================================

    def close(self):

        self.retriever.close()

        print("\nAni-Verse Pipeline closed.")


# ======================================================
# UNIT TESTS
# ======================================================

if __name__ == "__main__":

    pipeline = AniVersePipeline()

    try:

        # ----------------------------------------------
        # TEST 1: STRICT GENRE MATCHING
        # ----------------------------------------------

        print("\n" + "=" * 70)
        print("STRICT GENRE MATCHING TEST")
        print("=" * 70)

        requested = [
            "Adventure",
            "Fantasy"
        ]

        test_candidates = [
            ["Adventure", "Fantasy"],
            ["Action", "Adventure", "Fantasy"],
            ["Adventure", "Comedy", "Fantasy"],
            ["Comedy", "Romance"],
        ]

        for genres in test_candidates:

            matched = pipeline.matches_exact_genres(
                requested,
                genres
            )

            print(
                f"{genres} -> "
                f"{'ACCEPTED' if matched else 'REJECTED'}"
            )

        # ----------------------------------------------
        # TEST 2: JACCARD SIMILARITY
        # ----------------------------------------------

        print("\n" + "=" * 70)
        print("JACCARD SIMILARITY TEST")
        print("=" * 70)

        source_genres = [
            "Adventure",
            "Drama",
            "Fantasy"
        ]

        candidate_genres = [
            "Adventure",
            "Fantasy"
        ]

        similarity = pipeline.calculate_jaccard_similarity(
            source_genres,
            candidate_genres
        )

        print(
            f"Jaccard similarity: {similarity:.4f}"
        )

        # ----------------------------------------------
        # TEST 3: GENRE EXTRACTION
        # ----------------------------------------------

        print("\n" + "=" * 70)
        print("GENRE EXTRACTION TEST")
        print("=" * 70)

        test_query = "Recommend fantasy adventure anime"

        extracted = pipeline.extract_requested_genres(
            test_query
        )

        print("Query:", test_query)
        print("Extracted genres:", sorted(extracted))

        # ----------------------------------------------
        # TEST 4: RECOMMENDATION QUERIES
        # ----------------------------------------------

        test_queries = [
            "Recommend anime like Frieren",
            "Recommend fantasy adventure anime",
            "Recommend action comedy anime",
            "Recommend romance drama anime",
        ]

        for query in test_queries:

            result = pipeline.ask(query)

            print("\nSelected route:", result["route"])
            print("\n" + "#" * 70)

    finally:

        pipeline.close()
