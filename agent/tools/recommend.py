"""RecommendTool - generate personalized product recommendations."""

from typing import Any, Dict, List

from .base import Tool
from .mock_data import MOCK_PRODUCTS


class RecommendTool(Tool):
    """Generate personalized product recommendations."""

    name = "recommend_products"
    description = "Get personalized product recommendations based on category, budget, and preferences."
    parameters = {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "description": "Product category to recommend (e.g. shoes, phones, laptops)",
            },
            "min_budget": {
                "type": "number",
                "description": "Minimum budget",
            },
            "max_budget": {
                "type": "number",
                "description": "Maximum budget",
            },
            "preferences": {
                "type": "string",
                "description": "Additional preference keywords (e.g. 'lightweight durable')",
            },
        },
        "required": ["category"],
    }

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Generate product recommendations.

        Args:
            category: Category to focus recommendations on.
            min_budget: Optional minimum budget.
            max_budget: Optional maximum budget.
            preferences: Optional preference keywords.

        Returns:
            Dict with 'recommendations' list and 'total' count.
        """
        category = kwargs.get("category", "").lower()
        min_budget = kwargs.get("min_budget")
        max_budget = kwargs.get("max_budget")
        preferences = kwargs.get("preferences", "").lower()

        candidates: List[Dict[str, Any]] = []
        for product in MOCK_PRODUCTS:
            if product["category"].lower() != category:
                continue
            if min_budget is not None and product["price"] < min_budget:
                continue
            if max_budget is not None and product["price"] > max_budget:
                continue

            # Score based on rating, sales, and preference matching
            score = product["rating"] * 10 + product["sales"] / 5000

            if preferences:
                pref_words = preferences.split()
                name_matches = sum(
                    1 for w in pref_words if w in product["name"].lower()
                )
                feature_matches = sum(
                    1
                    for w in pref_words
                    for f in product.get("features", [])
                    if w in f.lower()
                )
                score += (name_matches + feature_matches) * 5

            candidates.append({**product, "recommendation_score": round(score, 2)})

        # Sort by recommendation score descending
        candidates.sort(key=lambda p: p["recommendation_score"], reverse=True)

        return {
            "recommendations": candidates,
            "total": len(candidates),
            "category": category,
        }
