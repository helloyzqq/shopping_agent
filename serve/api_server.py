"""OpenAI-compatible API server for SmartShop-Agent.

Usage:
    # API backend (Qwen / DeepSeek / any OpenAI-compatible endpoint)
    python serve/api_server.py --backend api --api-key YOUR_KEY --model qwen-plus --port 8000

    # Local model backend (checkpoint on disk)
    python serve/api_server.py --backend local --model-path out/sft_1024.pth --port 8000
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.backends.api import APIBackend
from agent.backends.base import LLMBackend
from agent.backends.local import LocalModelBackend
from agent.core.agent import ShoppingAgent

# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    """A single chat message."""

    role: str
    content: str


class ChatRequest(BaseModel):
    """OpenAI-compatible chat completion request."""

    model: str = "smartshop"
    messages: List[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 1024
    stream: bool = False
    top_p: float = 1.0
    n: int = 1


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    id: str = ""
    object: str = "chat.completion"
    created: int = 0
    model: str = ""
    choices: List[ChatChoice] = []
    usage: Usage = Usage()


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "smartshop"


class ModelsResponse(BaseModel):
    object: str = "list"
    data: List[ModelInfo] = []


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SmartShop-Agent API",
    description="OpenAI-compatible API for the SmartShop shopping assistant agent.",
    version="1.0.0",
)

# Global agent -- initialised on startup via CLI arguments.
_agent: Optional[ShoppingAgent] = None
_model_name: str = "smartshop"


def _get_agent() -> ShoppingAgent:
    """Return the global agent, raising an error if not initialised."""
    if _agent is None:
        raise RuntimeError("Agent not initialised. Start the server with CLI args.")
    return _agent


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest) -> Any:
    """Handle a chat completion request (non-streaming)."""
    agent = _get_agent()

    # Use the last user message as input to the agent.
    user_message = ""
    for msg in reversed(request.messages):
        if msg.role == "user":
            user_message = msg.content
            break

    if not user_message:
        return ChatResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=_model_name,
            choices=[
                ChatChoice(
                    message=ChatMessage(role="assistant", content="Please provide a message."),
                    finish_reason="stop",
                )
            ],
            usage=Usage(),
        )

    response_text = agent.chat(user_message)

    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=_model_name,
        choices=[
            ChatChoice(
                message=ChatMessage(role="assistant", content=response_text),
                finish_reason="stop",
            )
        ],
        usage=Usage(),
    )


@app.post("/v1/chat/completions/stream")
async def chat_completions_stream(request: ChatRequest) -> Any:
    """Handle a streaming chat completion request.

    Returns Server-Sent Events (SSE) compatible with the OpenAI streaming
    protocol.
    """
    agent = _get_agent()

    # Use the last user message.
    user_message = ""
    for msg in reversed(request.messages):
        if msg.role == "user":
            user_message = msg.content
            break

    if not user_message:
        yield "data: [DONE]\n\n"
        return

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    # Run the agent and stream back in SSE chunks.
    response_text = agent.chat(user_message)

    # Simulate streaming by sending the full response in one chunk.
    chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": _model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": response_text},
                "finish_reason": None,
            }
        ],
    }
    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    # Final chunk with finish_reason.
    done_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": _model_name,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


@app.get("/v1/models", response_model=ModelsResponse)
async def list_models() -> ModelsResponse:
    """List available models."""
    return ModelsResponse(
        data=[
            ModelInfo(
                id=_model_name,
                created=int(time.time()),
                owned_by="smartshop",
            )
        ]
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    """Simple health-check endpoint."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def _build_backend(args: argparse.Namespace) -> LLMBackend:
    """Construct the appropriate LLM backend from CLI arguments."""
    if args.backend == "api":
        return APIBackend(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
        )
    else:
        return LocalModelBackend(
            model_path=args.model_path,
            device=args.device,
        )


def main() -> None:
    """Parse CLI arguments, initialise the agent, and start uvicorn."""
    global _agent, _model_name

    parser = argparse.ArgumentParser(
        description="SmartShop-Agent OpenAI-compatible API server"
    )
    parser.add_argument(
        "--backend",
        choices=["api", "local"],
        default="api",
        help="LLM backend type (default: api)",
    )
    parser.add_argument("--model", default="qwen-plus", help="Model name for API backend")
    parser.add_argument("--api-key", default="dummy", help="API key for remote endpoint")
    parser.add_argument(
        "--base-url",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="Base URL for the API endpoint",
    )
    parser.add_argument("--model-path", default="out/sft_1024.pth", help="Path for local model")
    parser.add_argument("--device", default="auto", help="Device for local model (auto/cpu/cuda)")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")

    args = parser.parse_args()

    backend = _build_backend(args)
    _model_name = args.model if args.backend == "api" else "smartshop-local"
    _agent = ShoppingAgent(backend=backend)

    print(f"SmartShop-Agent server starting on {args.host}:{args.port}")
    print(f"  Backend: {args.backend}")
    print(f"  Model:   {_model_name}")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
