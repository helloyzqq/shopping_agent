"""ReviewTool - analyze product reviews and return summary."""

from typing import Any, Dict, List

from .base import Tool
from .mock_data import MOCK_PRODUCTS


# Mock review data keyed by product id
_MOCK_REVIEWS = {
    1: {
        "positive_keywords": ["comfortable", "stylish", "great cushioning", "durable"],
        "negative_keywords": ["runs small", "pricey"],
        "score_breakdown": {"comfort": 4.8, "design": 4.7, "value": 4.3, "durability": 4.6},
        "total_reviews": 3420,
    },
    2: {
        "positive_keywords": ["amazing comfort", "responsive", "great for running"],
        "negative_keywords": ["expensive", "narrow fit"],
        "score_breakdown": {"comfort": 4.9, "design": 4.7, "value": 4.2, "durability": 4.5},
        "total_reviews": 2890,
    },
    3: {
        "positive_keywords": ["fast performance", "excellent camera", "premium build"],
        "negative_keywords": ["expensive", "battery could be better"],
        "score_breakdown": {"performance": 4.9, "camera": 4.9, "value": 4.0, "battery": 4.3},
        "total_reviews": 12500,
    },
    4: {
        "positive_keywords": ["great value", "fast charging", "good camera"],
        "negative_keywords": ["software bugs", "heavy"],
        "score_breakdown": {"performance": 4.5, "camera": 4.6, "value": 4.8, "battery": 4.4},
        "total_reviews": 8700,
    },
    5: {
        "positive_keywords": ["blazing fast", "beautiful display", "long battery"],
        "negative_keywords": ["expensive", "limited ports"],
        "score_breakdown": {"performance": 5.0, "display": 4.9, "value": 4.1, "battery": 4.8},
        "total_reviews": 6200,
    },
    6: {
        "positive_keywords": ["excellent keyboard", "durable", "lightweight"],
        "negative_keywords": ["average display", "fan noise"],
        "score_breakdown": {"performance": 4.5, "display": 4.2, "value": 4.5, "battery": 4.6},
        "total_reviews": 4100,
    },
    7: {
        "positive_keywords": ["powerful suction", "smart detection", "easy to use"],
        "negative_keywords": ["expensive", "heavy"],
        "score_breakdown": {"performance": 4.8, "design": 4.6, "value": 4.0, "ease_of_use": 4.7},
        "total_reviews": 2300,
    },
    8: {
        "positive_keywords": ["best noise cancellation", "comfortable", "great sound"],
        "negative_keywords": ["expensive", "touch controls finicky"],
        "score_breakdown": {"sound_quality": 4.9, "comfort": 4.8, "value": 4.3, "anc": 5.0},
        "total_reviews": 7800,
    },
    9: {
        "positive_keywords": ["great display", "good stylus support"],
        "negative_keywords": ["limited apps", "average performance"],
        "score_breakdown": {"performance": 4.0, "display": 4.6, "value": 4.2, "battery": 4.3},
        "total_reviews": 1850,
    },
    10: {
        "positive_keywords": ["fast chip", "great ecosystem", "excellent display"],
        "negative_keywords": ["expensive accessories", "no headphone jack"],
        "score_breakdown": {"performance": 4.8, "display": 4.7, "value": 4.3, "battery": 4.6},
        "total_reviews": 9500,
    },
    11: {
        "positive_keywords": ["classic design", "very comfortable", "durable"],
        "negative_keywords": ["heavy", "expensive for what it is"],
        "score_breakdown": {"comfort": 4.7, "design": 4.5, "value": 4.0, "durability": 4.8},
        "total_reviews": 2100,
    },
    12: {
        "positive_keywords": ["good mapping", "auto-empty dock", "quiet operation"],
        "negative_keywords": ["gets stuck sometimes", "small dustbin"],
        "score_breakdown": {"performance": 4.2, "design": 4.3, "value": 4.4, "ease_of_use": 4.5},
        "total_reviews": 1600,
    },
}


class ReviewTool(Tool):
    """Analyze product reviews and return a summary."""

    name = "analyze_reviews"
    description = "Analyze reviews for a product. Returns positive/negative keywords and score breakdown."
    parameters = {
        "type": "object",
        "properties": {
            "product_id": {
                "type": "integer",
                "description": "The product ID to analyze reviews for",
            },
        },
        "required": ["product_id"],
    }

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Analyze reviews for a specific product.

        Args:
            product_id: The ID of the product to analyze.

        Returns:
            Dict with review summary including positive/negative keywords
            and score breakdown.
        """
        product_id: int = kwargs.get("product_id")

        product = next((p for p in MOCK_PRODUCTS if p["id"] == product_id), None)
        if product is None:
            return {"error": f"Product with id {product_id} not found"}

        review = _MOCK_REVIEWS.get(product_id)
        if review is None:
            return {
                "product_id": product_id,
                "product_name": product["name"],
                "message": "No reviews available for this product",
            }

        return {
            "product_id": product_id,
            "product_name": product["name"],
            "positive_keywords": review["positive_keywords"],
            "negative_keywords": review["negative_keywords"],
            "score_breakdown": review["score_breakdown"],
            "total_reviews": review["total_reviews"],
            "overall_rating": product["rating"],
        }
