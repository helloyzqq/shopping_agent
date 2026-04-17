"""InventoryTool - check stock availability for products."""

from typing import Any, Dict

from .base import Tool
from .mock_data import MOCK_PRODUCTS


class InventoryTool(Tool):
    """Check inventory / stock availability for a product."""

    name = "check_inventory"
    description = "Check stock availability for a product given product ID and desired quantity."
    parameters = {
        "type": "object",
        "properties": {
            "product_id": {
                "type": "integer",
                "description": "The product ID to check inventory for",
            },
            "quantity": {
                "type": "integer",
                "description": "Desired quantity to check availability for",
            },
        },
        "required": ["product_id", "quantity"],
    }

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Check whether a product has sufficient stock.

        Args:
            product_id: The product ID.
            quantity: The desired quantity.

        Returns:
            Dict with availability status and stock details.
        """
        product_id: int = kwargs.get("product_id")
        quantity: int = kwargs.get("quantity", 1)

        product = next((p for p in MOCK_PRODUCTS if p["id"] == product_id), None)
        if product is None:
            return {
                "error": f"Product with id {product_id} not found",
                "available": False,
            }

        current_stock = product["stock"]
        available = current_stock >= quantity

        return {
            "product_id": product_id,
            "product_name": product["name"],
            "requested_quantity": quantity,
            "current_stock": current_stock,
            "available": available,
            "shortage": max(0, quantity - current_stock) if not available else 0,
        }
