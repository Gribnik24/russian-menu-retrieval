"""Deterministic BM25 and full-corpus ranking with optional direct filters"""

import math
import re
from collections import Counter


class BM25:
    def __init__(self, texts, *, k1=1.5, b=0.75):
        self.k1, self.b = (k1, b)
        self.counts = [Counter(self.tokens(text)) for text in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(texts)
        self.df = Counter((word for count in self.counts for word in count))

    @staticmethod
    def tokens(text):
        return re.findall("\\w+", text.casefold().replace("ё", "е"))

    def score(self, query):
        n = len(self.counts)
        scores = [0.0] * n
        for word in sorted(set(self.tokens(query))):
            idf = math.log(1 + (n - self.df[word] + 0.5) / (self.df[word] + 0.5))
            for i, count in enumerate(self.counts):
                tf = count[word]
                if tf:
                    scores[i] += (
                        idf
                        * tf
                        * (self.k1 + 1)
                        / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average))
                    )
        return scores


def rank_positions(scores, corpus, *, target_level, allowed=None, limit=20):
    if target_level not in ("dish", "position") or len(scores) != len(corpus):
        raise ValueError("Ranking target or score count is invalid")
    if not all(math.isfinite(float(v)) for v in scores):
        raise ValueError("Nonfinite similarity")
    allowed = [True] * len(corpus) if allowed is None else allowed
    if len(allowed) != len(corpus):
        raise ValueError("Invalid filter mask")
    order = sorted(
        (i for i, ok in enumerate(allowed) if ok),
        key=lambda i: (-float(scores[i]), corpus[i]["menu_item_id"]),
    )
    result, seen = [], set()
    for i in order:
        card = corpus[i]
        if target_level == "dish" and card["dish_id"] in seen:
            continue
        seen.add(card["dish_id"])
        result.append(
            {
                "rank": len(result) + 1,
                "menu_item_id": card["menu_item_id"],
                "dish_id": card["dish_id"],
                "score": float(scores[i]),
                "variant": card["facts"].get("variant_description"),
                "weight": card["facts"].get("weight"),
                "delivery_price": card["facts"].get("delivery_price"),
                "pickup_price": card["facts"].get("pickup_price"),
            }
        )
        if len(result) == limit:
            break
    return result
