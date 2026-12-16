
from anime_matcher import AnimeMatcher


# ==========================================
# INTENT CLASSIFICATION
# ==========================================

INTENT_PATTERNS = {
    "recommendation": [
        "recommend",
        "recommendation",
        "suggest",
        "similar anime",
        "anime like",
        "propose",
        "recommande",
        "recommander",
        "suggere",
        "suggérer",
        "similaire",
        "comme",
        "اقترح",
        "رشح",
        "مشابه",
    ],

    "genres": [
        "genre",
        "genres",
        "category",
        "categories",
        "categorie",
        "catégorie",
        "نوع",
        "أنواع",
    ],

    "studio": [
        "studio",
        "produced",
        "producer",
        "production",
        "produit",
        "produire",
        "استوديو",
        "أنتج",
    ],

    "score": [
        "score",
        "rating",
        "note",
        "évaluation",
        "evaluation",
        "تقييم",
        "التقييم",
    ],

    "year": [
        "year",
        "release date",
        "released",
        "année",
        "sortie",
        "date de sortie",
        "سنة",
        "تاريخ الإصدار",
    ],

    "episodes": [
        "episode",
        "episodes",
        "number of episodes",
        "combien d'épisodes",
        "nombre d'épisodes",
        "عدد الحلقات",
    ],
}


# ==========================================
# QUERY ROUTER
# ==========================================

class AnimeQueryRouter:

    def __init__(self):

        self.matcher = AnimeMatcher()

        print("Anime Query Router initialized!")

    def detect_intent(self, query):

        query_lower = query.casefold()

        # La recommandation est prioritaire.
        for keyword in INTENT_PATTERNS["recommendation"]:
            if keyword in query_lower:
                return "recommendation"

        for intent, keywords in INTENT_PATTERNS.items():

            if intent == "recommendation":
                continue

            for keyword in keywords:
                if keyword in query_lower:
                    return intent

        return "general"

    def route(self, query):

        intent = self.detect_intent(query)

        anime = self.matcher.search(query)

        # Plusieurs animes correspondent au même alias.
        if isinstance(anime, dict) and anime.get("ambiguous"):
            return {
                "route": "clarification",
                "intent": intent,
                "anime": anime,
                "query": query,
            }

        # Les recommandations nécessitent une recherche
        # dans les documents ou les métadonnées.
        if intent == "recommendation":
            selected_route = "hybrid_search"

        # Si un anime est identifié et que la question
        # concerne ses informations factuelles.
        elif anime is not None:
            selected_route = "metadata_lookup"

        # Si aucun titre n'est identifié.
        else:
            selected_route = "hybrid_search"

        return {
            "route": selected_route,
            "intent": intent,
            "anime": anime,
            "query": query,
        }


# ==========================================
# DISPLAY
# ==========================================

def display_route(result):

    print("\nQuery:", result["query"])
    print("Intent:", result["intent"])
    print("Selected route:", result["route"])

    anime = result["anime"]

    if anime is not None:

        if isinstance(anime, dict) and anime.get("ambiguous"):
            print("Ambiguous alias:", anime["alias"])
        else:
            print("Identified anime:", anime.get("name"))

    else:
        print("No anime title identified.")


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    router = AnimeQueryRouter()

    test_queries = [
        "What are the genres of Frieren?",
        "Who produced Frieren?",
        "What is the score of Frieren?",
        "When was Frieren released?",
        "How many episodes does Frieren have?",
        "Recommend fantasy anime",
        "Recommend anime like Frieren",
        "Quels sont les genres de Frieren ?",
        "ما هو الاستوديو الذي أنتج أنمي Frieren؟",
        "Tell me about an unknown anime",
    ]

    for query in test_queries:

        result = router.route(query)

        print("\n" + "=" * 65)
        display_route(result)
