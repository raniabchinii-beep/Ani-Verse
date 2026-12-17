"""Retrieval metrics (lab 05 + MRR and hit rate). `q_rels` = relevant anime_ids, `q_ret` = retrieved anime_ids."""


def precision(k: int, q_rels: list, q_ret: list) -> float:
    return sum(1 for doc in q_ret[:k] if doc in q_rels) / k


def recall(k: int, q_rels: list, q_ret: list) -> float:
    return sum(1 for doc in q_ret[:k] if doc in q_rels) / len(q_rels) if q_rels else 0


def hit_rate(k: int, q_rels: list, q_ret: list) -> float:
    """1 if at least one relevant anime is in the top k."""
    return float(any(doc in q_rels for doc in q_ret[:k]))


def reciprocal_rank(q_rels: list, q_ret: list) -> float:
    """1 / rank of the first relevant anime (0 if none). The mean over questions is the MRR."""
    for rank, doc in enumerate(q_ret, start=1):
        if doc in q_rels:
            return 1 / rank
    return 0.0
