"""FilterTool - filter products by price range, rating, sales, and category."""

from typing import Any, Dict, List, Optional

from .base import Tool
from .mock_data import MOCK_PRODUCTS


class FilterTool(Tool):
    """Filter products by price range, minimum rating, minimum sales, and category."""

    name = "filter_products"
    description = "Filter products by price range, minimum rating, minimum sales, and category. Returns filtered product list."
    parameters = {
        "type": "object",
        "properties": {
            "min_price": {
                "type": "number",
                "description": "Minimum price (inclusive)",
            },
            "max_price": {
                "type": "number",
                "description": "Maximum price (inclusive)",
            },
            "min_rating": {
                "type": "number",
                "description": "Minimum rating (0-5, inclusive)",
            },
            "min_sales": {
                "type": "integer",
                "description": "Minimum sales count (inclusive)",
            },
            "category": {
                "type": "string",
                "description": "Product category to filter by",
            },
        },
        "required": [],
    }

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Filter products based on the given criteria.

        Args:
            min_price: Minimum price threshold.
            max_price: Maximum price threshold.
            min_rating: Minimum rating threshold.
            min_sales: Minimum sales threshold.
            category: Category to filter by.

        Returns:
            Dict with 'results' list and 'total' count.
        """
        min_price = kwargs.get("min_price")
        max_price = kwargs.get("max_price")
        min_rating = kwargs.get("min_rating")
        min_sales = kwargs.get("min_sales")
        category = kwargs.get("category", "").lower()

        results: List[Dict[str, Any]] = []
        for product in MOCK_PRODUCTS:
            if min_price is not None and product["price"] < min_price:
                continue
            if max_price is not None and product["price"] > max_price:
                continue
            if min_rating is not None and product["rating"] < min_rating:
                continue
            if min_sales is not None and product["sales"] < min_sales:
                continue
            if category and product["category"].lower() != category:
                continue

            results.append(product)

        return {"results": results, "total": len(results)}
