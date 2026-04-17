"""Task planner for SmartShop-Agent.

Maps recognised intents to an ordered list of tool names that should be
available (or executed in sequence) for handling the user's request.
"""

from __future__ import annotations

from typing import Dict, List

from .intent import recognize_intent

# Intent -> ordered list of tool names.
INTENT_TOOL_MAP: Dict[str, List[str]] = {
    "search": ["search_products"],
    "compare": ["search_products", "compare_prices"],
    "recommend": ["search_products", "filter_products", "recommend_products"],
    "review": ["search_products", "analyze_reviews"],
    "price": ["search_products", "compare_prices"],
    "order": ["search_products", "check_inventory", "place_order"],
    "inventory": ["check_inventory"],
    "general": ["search_products"],
}


def plan_tools(query: str) -> List[str]:
    """Return an ordered list of tool names based on the recognised intent.

    Falls back to ``["search_products"]`` for the ``"general"`` intent so
    that every plan has at least one tool.
    """
    intent = recognize_intent(query)
    return list(INTENT_TOOL_MAP.get(intent, ["search_products"]))
