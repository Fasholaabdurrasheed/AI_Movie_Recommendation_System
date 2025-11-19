# src/evaluation.py
import numpy as np


def precision_at_k(recommended_list, relevant_set, k):
    recommended = recommended_list[:k]
    hits = sum(1 for r in recommended if r in relevant_set)
    return hits / k


def recall_at_k(recommended_list, relevant_set, k):
    recommended = recommended_list[:k]
    hits = sum(1 for r in recommended if r in relevant_set)
    return hits / len(relevant_set) if relevant_set else 0.0


def ndcg_at_k(recommended_list, relevant_set, k):
    dcg = 0.0
    for i, rec in enumerate(recommended_list[:k]):
        if rec in relevant_set:
            dcg += 1.0 / np.log2(i + 2)
    # ideal dcg
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_set), k)))
    return dcg / idcg if idcg > 0 else 0.0
