"""Tests for the shopping tools."""

import pytest

from agent.tools import get_all_tools, get_tool_by_name, get_tool_schemas
from agent.tools.base import Tool
from agent.tools.compare import CompareTool
from agent.tools.filter import FilterTool
from agent.tools.inventory import InventoryTool
from agent.tools.order import OrderTool
from agent.tools.recommend import RecommendTool
from agent.tools.review import ReviewTool
from agent.tools.search import SearchTool


# ---------------------------------------------------------------------------
# Tool base class
# ---------------------------------------------------------------------------

class TestToolBase:
    def test_tool_base_cannot_execute(self):
        tool = Tool()
        with pytest.raises(NotImplementedError):
            tool.execute()

    def test_tool_to_schema(self):
        tool = Tool()
        tool.name = "test_tool"
        tool.description = "A test tool"
        tool.parameters = {"type": "object", "properties": {}}
        schema = tool.to_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "test_tool"
        assert schema["function"]["description"] == "A test tool"
        assert "parameters" in schema["function"]


# ---------------------------------------------------------------------------
# SearchTool
# ---------------------------------------------------------------------------

class TestSearchTool:
    def test_search_by_keywords_returns_products(self):
        tool = SearchTool()
        result = tool.execute(keywords="Nike")
        assert result["total"] > 0
        assert all("Nike" in p["name"] or "nike" in p["name"].lower() for p in result["results"])

    def test_search_by_category(self):
        tool = SearchTool()
        result = tool.execute(keywords="pro", category="phones")
        assert result["total"] > 0
        assert all(p["category"] == "phones" for p in result["results"])

    def test_search_by_brand(self):
        tool = SearchTool()
        result = tool.execute(keywords="", brand="Sony")
        assert result["total"] > 0
        assert all(p["brand"] == "Sony" for p in result["results"])

    def test_search_no_results(self):
        tool = SearchTool()
        result = tool.execute(keywords="nonexistent_product_xyz")
        assert result["total"] == 0
        assert result["results"] == []


# ---------------------------------------------------------------------------
# FilterTool
# ---------------------------------------------------------------------------

class TestFilterTool:
    def test_filter_by_price_range(self):
        tool = FilterTool()
        result = tool.execute(min_price=2000, max_price=5000)
        assert result["total"] > 0
        for p in result["results"]:
            assert 2000 <= p["price"] <= 5000

    def test_filter_by_min_rating(self):
        tool = FilterTool()
        result = tool.execute(min_rating=4.8)
        assert result["total"] > 0
        for p in result["results"]:
            assert p["rating"] >= 4.8

    def test_filter_by_category(self):
        tool = FilterTool()
        result = tool.execute(category="shoes")
        assert result["total"] > 0
        for p in result["results"]:
            assert p["category"] == "shoes"

    def test_filter_by_min_sales(self):
        tool = FilterTool()
        result = tool.execute(min_sales=20000)
        assert result["total"] > 0
        for p in result["results"]:
            assert p["sales"] >= 20000

    def test_filter_no_match(self):
        tool = FilterTool()
        result = tool.execute(min_price=100000)
        assert result["total"] == 0


# ---------------------------------------------------------------------------
# CompareTool
# ---------------------------------------------------------------------------

class TestCompareTool:
    def test_compare_returns_structured_data(self):
        tool = CompareTool()
        result = tool.execute(product_ids=[1, 2])
        assert result["product_count"] == 2
        assert len(result["comparison"]) == 2
        for item in result["comparison"]:
            assert "price" in item
            assert "rating" in item
            assert "features" in item

    def test_compare_with_invalid_id(self):
        tool = CompareTool()
        result = tool.execute(product_ids=[1, 999])
        assert result["product_count"] == 1
        assert 999 in result["not_found"]

    def test_compare_empty_list(self):
        tool = CompareTool()
        result = tool.execute(product_ids=[])
        assert result["product_count"] == 0
        assert result["comparison"] == []


# ---------------------------------------------------------------------------
# ReviewTool
# ---------------------------------------------------------------------------

class TestReviewTool:
    def test_review_returns_keywords(self):
        tool = ReviewTool()
        result = tool.execute(product_id=1)
        assert "positive_keywords" in result
        assert "negative_keywords" in result
        assert isinstance(result["positive_keywords"], list)
        assert isinstance(result["negative_keywords"], list)
        assert len(result["positive_keywords"]) > 0

    def test_review_score_breakdown(self):
        tool = ReviewTool()
        result = tool.execute(product_id=3)
        assert "score_breakdown" in result
        assert isinstance(result["score_breakdown"], dict)

    def test_review_product_not_found(self):
        tool = ReviewTool()
        result = tool.execute(product_id=999)
        assert "error" in result


# ---------------------------------------------------------------------------
# InventoryTool
# ---------------------------------------------------------------------------

class TestInventoryTool:
    def test_inventory_available(self):
        tool = InventoryTool()
        result = tool.execute(product_id=1, quantity=5)
        assert result["available"] is True
        assert result["current_stock"] >= 5

    def test_inventory_insufficient(self):
        tool = InventoryTool()
        result = tool.execute(product_id=1, quantity=9999)
        assert result["available"] is False
        assert result["shortage"] > 0

    def test_inventory_product_not_found(self):
        tool = InventoryTool()
        result = tool.execute(product_id=999, quantity=1)
        assert result["available"] is False
        assert "error" in result


# ---------------------------------------------------------------------------
# RecommendTool
# ---------------------------------------------------------------------------

class TestRecommendTool:
    def test_recommend_returns_results(self):
        tool = RecommendTool()
        result = tool.execute(category="shoes")
        assert result["total"] > 0
        assert "recommendations" in result
        for rec in result["recommendations"]:
            assert rec["category"] == "shoes"
            assert "recommendation_score" in rec

    def test_recommend_with_budget(self):
        tool = RecommendTool()
        result = tool.execute(category="phones", min_budget=4000, max_budget=7000)
        assert result["total"] > 0
        for rec in result["recommendations"]:
            assert 4000 <= rec["price"] <= 7000

    def test_recommend_with_preferences(self):
        tool = RecommendTool()
        result = tool.execute(category="headphones", preferences="noise cancellation")
        assert result["total"] > 0

    def test_recommend_no_match(self):
        tool = RecommendTool()
        result = tool.execute(category="nonexistent_category")
        assert result["total"] == 0


# ---------------------------------------------------------------------------
# OrderTool
# ---------------------------------------------------------------------------

class TestOrderTool:
    def test_order_returns_order_id(self):
        tool = OrderTool()
        result = tool.execute(
            product_id=1, quantity=2, address="123 Main St, City"
        )
        assert result["status"] == "confirmed"
        assert result["order_id"].startswith("ORD-")
        assert result["total_price"] == result["unit_price"] * 2

    def test_order_insufficient_stock(self):
        tool = OrderTool()
        result = tool.execute(
            product_id=1, quantity=9999, address="123 Main St"
        )
        assert result["status"] == "failed"

    def test_order_product_not_found(self):
        tool = OrderTool()
        result = tool.execute(
            product_id=999, quantity=1, address="123 Main St"
        )
        assert result["status"] == "failed"

    def test_order_empty_address(self):
        tool = OrderTool()
        result = tool.execute(product_id=1, quantity=1, address="")
        assert result["status"] == "failed"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_all_tools_registered(self):
        tools = get_all_tools()
        assert len(tools) == 7
        names = {t.name for t in tools}
        expected = {
            "search_products",
            "filter_products",
            "compare_prices",
            "analyze_reviews",
            "check_inventory",
            "recommend_products",
            "place_order",
        }
        assert names == expected

    def test_get_tool_by_name(self):
        tool = get_tool_by_name("search_products")
        assert tool is not None
        assert isinstance(tool, SearchTool)

    def test_get_tool_by_name_not_found(self):
        tool = get_tool_by_name("nonexistent_tool")
        assert tool is None

    def test_tool_schemas(self):
        schemas = get_tool_schemas()
        assert len(schemas) == 7
        for schema in schemas:
            assert schema["type"] == "function"
            assert "function" in schema
            assert "name" in schema["function"]
            assert "description" in schema["function"]
            assert "parameters" in schema["function"]
