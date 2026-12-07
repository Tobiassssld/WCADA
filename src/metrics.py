"""Ranking metrics and paper-aligned score fusion."""
import math


def top_k(scores: dict, k: int) -> list:
    return sorted(scores, key=lambda node: (-scores[node], str(node)))[:max(0, k)]


def f1_score(pred, true) -> float:
    p, t = set(pred), set(true)
    return 2 * len(p & t) / (len(p) + len(t)) if p or t else 0.0


def jaccard_sim(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a or b else 1.0


def minmax(scores: dict) -> dict:
    if not scores:
        return {}
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError('Non-finite score')
    lo, hi = min(scores.values()), max(scores.values())
    return {k: (v-lo)/(hi-lo) if hi > lo else 0.0 for k, v in scores.items()}


def ensemble(cada_scores: dict, oddball_scores: dict, coef: float) -> dict:
    if not 0 <= coef <= 1 or cada_scores.keys() != oddball_scores.keys():
        raise ValueError('Expected matching node sets and coefficient in [0, 1]')
    c, o = minmax(cada_scores), minmax(oddball_scores)
    return {k: coef*c[k] + (1-coef)*o[k] for k in c}
