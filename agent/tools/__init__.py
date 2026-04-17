"""Tool registry for SmartShop-Agent shopping tools."""

from typing import Dict, List, Optional

from .base import Tool
from .compare import CompareTool
from .filter import FilterTool
from .inventory import InventoryTool
from .order import OrderTool
from .recommend import RecommendTool
from .review import ReviewTool
from .search import SearchTool

_ALL_TOOLS: List[Tool] = [
    SearchTool(),
    FilterTool(),
    CompareTool(),
    ReviewTool(),
    InventoryTool(),
    RecommendTool(),
    OrderTool(),
]


def get_all_tools() -> List[Tool]:
    """Return a list of all registered tool instances."""
    return list(_ALL_TOOLS)


def get_tool_by_name(name: str) -> Optional[Tool]:
    """Look up a tool by its registered name.

    Args:
        name: The tool's ``name`` attribute (e.g. ``search_products``).

    Returns:
        The matching ``Tool`` instance, or ``None`` if not found.
    """
    for tool in _ALL_TOOLS:
        if tool.name == name:
            return tool
    return None


def get_tool_schemas() -> List[Dict]:
    """Return OpenAI function-calling schemas for every registered tool."""
    return [tool.to_schema() for tool in _ALL_TOOLS]
