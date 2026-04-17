"""OrderTool - place mock orders for products."""

import hashlib
import time
from typing import Any, Dict

from .base import Tool
from .mock_data import MOCK_PRODUCTS


class OrderTool(Tool):
    """Place a mock order for a product."""

    name = "place_order"
    description = "Place an order for a product. Returns a mock order ID and status."
    parameters = {
        "type": "object",
        "properties": {
            "product_id": {
                "type": "integer",
                "description": "The product ID to order",
            },
            "quantity": {
                "type": "integer",
                "description": "Quantity to order",
            },
            "address": {
                "type": "string",
                "description": "Delivery address",
            },
        },
        "required": ["product_id", "quantity", "address"],
    }

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Place a mock order.

        Args:
            product_id: The product to order.
            quantity: How many units.
            address: Delivery address.

        Returns:
            Dict with order confirmation including order_id and status.
        """
        product_id: int = kwargs.get("product_id")
        quantity: int = kwargs.get("quantity", 1)
        address: str = kwargs.get("address", "")

        product = next((p for p in MOCK_PRODUCTS if p["id"] == product_id), None)
        if product is None:
            return {
                "error": f"Product with id {product_id} not found",
                "status": "failed",
            }

        if not address.strip():
            return {
                "error": "Delivery address is required",
                "status": "failed",
            }

        if product["stock"] < quantity:
            return {
                "error": f"Insufficient stock. Requested {quantity}, available {product['stock']}",
                "status": "failed",
                "product_id": product_id,
            }

        # Generate a deterministic-ish mock order ID
        raw = f"{product_id}-{quantity}-{time.time()}"
        order_id = "ORD-" + hashlib.md5(raw.encode()).hexdigest()[:8].upper()

        total_price = product["price"] * quantity

        return {
            "order_id": order_id,
            "status": "confirmed",
            "product_id": product_id,
            "product_name": product["name"],
            "quantity": quantity,
            "unit_price": product["price"],
            "total_price": total_price,
            "address": address,
            "estimated_delivery": "3-5 business days",
        }
