"""Simple evaluation script for SmartShop-Agent.

Runs a set of test queries through the agent and checks:
1. Whether the correct tools were invoked.
2. Whether the response is non-empty and reasonable.

Usage:
    python scripts/eval_agent.py --backend api --api-key YOUR_KEY --model qwen-plus
    python scripts/eval_agent.py --backend local --model-path out/sft_1024.pth
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict, List

# Ensure project root is on the path.
sys.path.insert(0, ".")

from agent.backends.api import APIBackend
from agent.backends.base import LLMBackend
from agent.backends.local import LocalModelBackend
from agent.core.agent import ShoppingAgent


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

TEST_QUERIES: List[Dict[str, Any]] = [
    {
        "id": 1,
        "intent": "search",
        "query": "我想买一双运动鞋，帮我搜索一下",
        "expected_tools": ["search_products"],
    },
    {
        "id": 2,
        "intent": "filter",
        "query": "帮我筛选价格在500到1000之间的运动鞋",
        "expected_tools": ["filter_products"],
    },
    {
        "id": 3,
        "intent": "compare",
        "query": "对比一下Nike和Adidas的运动鞋，哪个更好",
        "expected_tools": ["compare_products"],
    },
    {
        "id": 4,
        "intent": "review",
        "query": "iPhone 15的评价怎么样？",
        "expected_tools": ["get_reviews"],
    },
    {
        "id": 5,
        "intent": "recommend",
        "query": "推荐一款适合学生用的笔记本电脑",
        "expected_tools": ["recommend_products"],
    },
    {
        "id": 6,
        "intent": "inventory",
        "query": "Sony WH-1000XM5耳机还有库存吗？",
        "expected_tools": ["check_inventory"],
    },
    {
        "id": 7,
        "intent": "order",
        "query": "我要下单购买MacBook Pro",
        "expected_tools": ["place_order"],
    },
    {
        "id": 8,
        "intent": "search",
        "query": "找一下华为的平板电脑",
        "expected_tools": ["search_products"],
    },
    {
        "id": 9,
        "intent": "compare",
        "query": "iPad和华为平板哪个更值得买？",
        "expected_tools": ["compare_products"],
    },
    {
        "id": 10,
        "intent": "recommend",
        "query": "帮我推荐一款性价比高的无线耳机",
        "expected_tools": ["recommend_products"],
    },
]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def run_single_query(agent: ShoppingAgent, test: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single test query through the agent and collect results."""
    # Reset short-term memory for a clean evaluation per query.
    agent.memory.new_session()

    start = time.time()
    try:
        response = agent.chat(test["query"])
    except Exception as exc:
        return {
            "id": test["id"],
            "intent": test["intent"],
            "query": test["query"],
            "response": f"ERROR: {exc}",
            "tools_called": [],
            "expected_tools": test["expected_tools"],
            "tools_match": False,
            "response_ok": False,
            "elapsed_s": round(time.time() - start, 2),
        }

    elapsed = round(time.time() - start, 2)

    # Extract tool names that were actually called.
    tools_called = [tc["tool"] for tc in agent.memory.short_term.tool_history]

    # Check whether any of the expected tools were called.
    expected = test["expected_tools"]
    tools_match = any(t in tools_called for t in expected)

    # Basic response quality check: non-empty and reasonable length.
    response_ok = len(response.strip()) > 5

    return {
        "id": test["id"],
        "intent": test["intent"],
        "query": test["query"],
        "response": response[:200] + ("..." if len(response) > 200 else ""),
        "tools_called": tools_called,
        "expected_tools": expected,
        "tools_match": tools_match,
        "response_ok": response_ok,
        "elapsed_s": elapsed,
    }


def print_summary(results: List[Dict[str, Any]]) -> None:
    """Print a summary table of evaluation results."""
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)

    total = len(results)
    tools_ok = sum(1 for r in results if r["tools_match"])
    response_ok = sum(1 for r in results if r["response_ok"])

    header = f"{'ID':>3}  {'Intent':<12} {'Tools':<8} {'Resp':<6} {'Time':>6}s  Query"
    print(header)
    print("-" * 80)

    for r in results:
        tools_mark = "PASS" if r["tools_match"] else "FAIL"
        resp_mark = "OK" if r["response_ok"] else "BAD"
        print(
            f"{r['id']:>3}  {r['intent']:<12} {tools_mark:<8} {resp_mark:<6} "
            f"{r['elapsed_s']:>5.2f}s  {r['query'][:30]}"
        )

    print("-" * 80)
    print(f"Total: {total}  |  Tools match: {tools_ok}/{total}  |  Response OK: {response_ok}/{total}")
    print(f"Tool accuracy:    {tools_ok / total * 100:.1f}%")
    print(f"Response quality: {response_ok / total * 100:.1f}%")
    print("=" * 80)

    # Per-intent breakdown.
    print("\nPer-intent breakdown:")
    intents = sorted(set(r["intent"] for r in results))
    for intent in intents:
        subset = [r for r in results if r["intent"] == intent]
        ok = sum(1 for r in subset if r["tools_match"])
        print(f"  {intent:<12}: {ok}/{len(subset)} tool match")

    # Print detailed tool calls for failed cases.
    failures = [r for r in results if not r["tools_match"]]
    if failures:
        print("\nFailed cases (tool mismatch):")
        for r in failures:
            print(
                f"  #{r['id']} expected {r['expected_tools']}, "
                f"got {r['tools_called'] or 'none'}"
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SmartShop-Agent")
    parser.add_argument(
        "--backend",
        choices=["api", "local"],
        default="api",
        help="LLM backend type",
    )
    parser.add_argument("--model", default="qwen-plus", help="Model name for API backend")
    parser.add_argument("--api-key", default="dummy", help="API key")
    parser.add_argument(
        "--base-url",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="API base URL",
    )
    parser.add_argument("--model-path", default="out/sft_1024.pth", help="Local model path")
    parser.add_argument("--device", default="auto", help="Device for local model")

    args = parser.parse_args()

    # Build backend.
    print(f"Initializing {args.backend} backend...")
    if args.backend == "api":
        backend: LLMBackend = APIBackend(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
        )
    else:
        backend = LocalModelBackend(
            model_path=args.model_path,
            device=args.device,
        )

    agent = ShoppingAgent(backend=backend)
    print(f"Agent ready. Running {len(TEST_QUERIES)} test queries...\n")

    # Run evaluations.
    results: List[Dict[str, Any]] = []
    for test in TEST_QUERIES:
        print(f"  [{test['id']}/{len(TEST_QUERIES)}] {test['intent']}: {test['query'][:40]}...")
        result = run_single_query(agent, test)
        results.append(result)

    # Print summary.
    print_summary(results)

    # Return exit code based on results.
    all_ok = all(r["tools_match"] and r["response_ok"] for r in results)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
