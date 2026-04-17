"""Intent recognition for SmartShop-Agent.

Maps user queries to one of several predefined shopping intents using
simple keyword scoring.  Falls back to ``"general"`` when no keyword
matches are found.
"""

from __future__ import annotations

from typing import Dict, List

# Keyword list per intent.  The *general* intent is the catch-all default.
INTENTS: Dict[str, List[str]] = {
    "search": ["搜索", "找", "有没有", "想买", "看看"],
    "compare": ["对比", "比较", "哪个好", "区别"],
    "recommend": ["推荐", "建议", "适合", "选哪个"],
    "review": ["评价", "评论", "口碑", "怎么样"],
    "price": ["多少钱", "价格", "便宜", "贵"],
    "order": ["下单", "购买", "买", "订单"],
    "inventory": ["库存", "有货", "缺货"],
    "general": [],
}


def recognize_intent(query: str) -> str:
    """Return the highest-scoring intent for *query*, or ``"general"``.

    Each keyword that appears in *query* contributes one point to its
    associated intent.  The intent with the most points wins.  Ties are
    broken by iteration order (first listed intent wins).
    """
    best_intent = "general"
    best_score = 0

    for intent, keywords in INTENTS.items():
        if intent == "general":
            continue
        score = sum(1 for kw in keywords if kw in query)
        if score > best_score:
            best_score = score
            best_intent = intent

    return best_intent
