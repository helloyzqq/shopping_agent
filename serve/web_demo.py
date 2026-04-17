"""Streamlit web demo for SmartShop-Agent.

Usage:
    streamlit run serve/web_demo.py -- --backend api --api-key YOUR_KEY --model qwen-plus
    streamlit run serve/web_demo.py -- --backend local --model-path out/sft_1024.pth
"""

from __future__ import annotations

import argparse
import sys

import streamlit as st

from agent.backends.api import APIBackend
from agent.backends.base import LLMBackend
from agent.backends.local import LocalModelBackend
from agent.core.agent import ShoppingAgent
from agent.tools import get_all_tools


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SmartShop Agent",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def parse_cli_args() -> argparse.Namespace:
    """Parse command-line arguments passed after ``--``."""
    # Streamlit captures some args; extract only the ones after "--"
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="SmartShop-Agent Web Demo")
    parser.add_argument("--backend", choices=["api", "local"], default="api")
    parser.add_argument("--model", default="qwen-plus")
    parser.add_argument("--api-key", default="dummy")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--model-path", default="out/sft_1024.pth")
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def init_agent(backend_type: str, **kwargs) -> ShoppingAgent:
    """Create a ShoppingAgent from the given configuration."""
    backend: LLMBackend
    if backend_type == "api":
        backend = APIBackend(
            model=kwargs.get("model", "qwen-plus"),
            api_key=kwargs.get("api_key", "dummy"),
            base_url=kwargs.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        )
    else:
        backend = LocalModelBackend(
            model_path=kwargs.get("model_path", "out/sft_1024.pth"),
            device=kwargs.get("device", "auto"),
        )
    return ShoppingAgent(backend=backend)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar() -> None:
    """Render the configuration and state sidebar."""
    with st.sidebar:
        st.header("Configuration")

        # -- Backend selection --
        backend_type = st.radio("Backend", ["api", "local"], index=0, horizontal=True)

        if backend_type == "api":
            model_name = st.text_input("Model", value="qwen-plus")
            api_key = st.text_input("API Key", type="password", value="dummy")
            base_url = st.text_input(
                "Base URL",
                value="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
        else:
            model_name = st.text_input("Model Path", value="out/sft_1024.pth")
            api_key = "dummy"
            base_url = ""

        if st.button("Initialize Agent", type="primary", use_container_width=True):
            with st.spinner("Initializing agent..."):
                try:
                    if backend_type == "api":
                        st.session_state.agent = init_agent(
                            "api",
                            model=model_name,
                            api_key=api_key,
                            base_url=base_url,
                        )
                    else:
                        st.session_state.agent = init_agent(
                            "local",
                            model_path=model_name,
                        )
                    st.session_state.chat_history = []
                    st.success("Agent initialized!")
                except Exception as exc:
                    st.error(f"Failed to initialize agent: {exc}")

        st.divider()

        # -- Memory state panel --
        st.subheader("Memory State")
        agent: ShoppingAgent | None = st.session_state.get("agent")
        if agent is not None:
            mem = agent.memory

            # Short-term memory
            st.markdown(
                f"**Short-term messages:** {len(mem.short_term.messages)}"
            )
            st.markdown(
                f"**Intent:** {mem.short_term.intent_state or 'N/A'}"
            )
            st.markdown(
                f"**Tool calls:** {len(mem.short_term.tool_history)}"
            )

            # Working memory
            st.markdown(
                f"**Working memory keys:** {', '.join(mem.working.results.keys()) or 'none'}"
            )

            # Long-term preferences
            prefs = mem.long_term.get_preferences(mem.user_id)
            if prefs:
                st.markdown("**User preferences:**")
                for k, v in prefs.items():
                    st.markdown(f"  - {k}: {v}")
        else:
            st.info("Initialize the agent to see memory state.")

        st.divider()

        # -- Available tools --
        st.subheader("Available Tools")
        for tool in get_all_tools():
            st.markdown(f"- **{tool.name}**: {tool.description}")


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------


def render_chat() -> None:
    """Render the main chat interface."""
    st.title("SmartShop Agent")
    st.caption("Your AI-powered shopping assistant")

    # Ensure chat history exists in session state.
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display prior messages.
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input box.
    if prompt := st.chat_input("Ask me anything about shopping..."):
        agent: ShoppingAgent | None = st.session_state.get("agent")
        if agent is None:
            st.warning("Please initialize the agent in the sidebar first.")
            return

        # User message.
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant response.
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = agent.chat(prompt)
                except Exception as exc:
                    response = f"Error: {exc}"
            st.markdown(response)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": response}
        )


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------


def main() -> None:
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
