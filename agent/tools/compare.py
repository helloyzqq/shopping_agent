"""CompareTool - compare products by price, rating, and features."""

from typing import Any, Dict, List

from .base import Tool
from .mock_data import MOCK_PRODUCTS


class CompareTool(Tool):
    """Compare multiple products side by side."""

    name = "compare_prices"
    description = "Compare products by ID. Returns a comparison table with price, rating, and features."
    parameters = {
        "type": "object",
        "properties": {
            "product_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "List of product IDs to compare",
            },
        },
        "required": ["product_ids"],
    }

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Compare products specified by their IDs.

        Args:
            product_ids: List of product IDs to compare.

        Returns:
            Dict with 'comparison' list and 'product_count'.
        """
        product_ids: List[int] = kwargs.get("product_ids", [])
        product_map = {p["id"]: p for p in MOCK_PRODUCTS}

        comparison: List[Dict[str, Any]] = []
        not_found: List[int] = []

        for pid in product_ids:
            product = product_map.get(pid)
            if product is None:
                not_found.append(pid)
                continue
            comparison.append({
                "id": product["id"],
                "name": product["name"],
                "brand": product["brand"],
                "category": product["category"],
                "price": product["price"],
                "rating": product["rating"],
                "sales": product["sales"],
                "stock": product["stock"],
                "features": product.get("features", []),
            })

        result: Dict[str, Any] = {
            "comparison": comparison,
            "product_count": len(comparison),
        }
        if not_found:
            result["not_found"] = not_found

        return result
