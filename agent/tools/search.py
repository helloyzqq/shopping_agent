"""SearchTool - search products by keywords, category, and brand."""

from typing import Any, Dict

from .base import Tool
from .mock_data import MOCK_PRODUCTS


class SearchTool(Tool):
    """Search products by keywords, category, and/or brand."""

    name = "search_products"
    description = "Search products by keywords, category, and brand. Returns a list of matching products."
    parameters = {
        "type": "object",
        "properties": {
            "keywords": {
                "type": "string",
                "description": "Search keywords to match against product name and features",
            },
            "category": {
                "type": "string",
                "description": "Product category (e.g. shoes, phones, laptops, home_appliances, headphones, tablets)",
            },
            "brand": {
                "type": "string",
                "description": "Brand name (e.g. Nike, Apple, Xiaomi, Sony)",
            },
        },
        "required": ["keywords"],
    }

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Search products matching the given criteria.

        Args:
            keywords: Search text to match against name and features.
            category: Optional category filter.
            brand: Optional brand filter.

        Returns:
            Dict with 'results' list and 'total' count.
        """
        keywords = kwargs.get("keywords", "").lower()
        category = kwargs.get("category", "").lower()
        brand = kwargs.get("brand", "").lower()

        results = []
        for product in MOCK_PRODUCTS:
            # Keyword matching against name and features
            name_match = keywords in product["name"].lower()
            feature_match = any(keywords in f.lower() for f in product.get("features", []))
            if keywords and not name_match and not feature_match:
                continue

            # Category filter
            if category and product["category"].lower() != category:
                continue

            # Brand filter
            if brand and product["brand"].lower() != brand:
                continue

            results.append(product)

        return {"results": results, "total": len(results)}
