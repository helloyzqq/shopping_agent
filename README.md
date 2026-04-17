# SmartShop-Agent

A 300M-parameter small language model trained for e-commerce, paired with a tool-using shopping agent. Built as an interview demonstration project covering the full pipeline from model architecture to agent deployment.

## Features

- **Dual-Track Training Pipeline**: Pretrain -> SFT -> GRPO (RL) -> Agent RL, with synthetic data generation at every stage
- **Custom Model Architecture**: ~300M decoder-only transformer with GQA, RoPE, SwiGLU, optional MoE, Flash Attention, and LoRA fine-tuning support
- **Model-Agnostic Agent**: ShoppingAgent works with any OpenAI-compatible API (Qwen, DeepSeek, etc.) or the local SmartShop model
- **7 Shopping Tools**: search, filter, compare, review, inventory, recommend, order -- with mock data for demo
- **3-Tier Memory**: Short-term conversation buffer, SQLite-backed long-term preferences, and working memory for tool results
- **RAG Pipeline**: Product knowledge base with FAISS indexing and retrieval
- **OpenAI-Compatible API**: FastAPI server with `/v1/chat/completions` and `/v1/models` endpoints
- **Web Demo**: Streamlit chat interface with live memory inspection

## Quick Start

### Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Generate Training Data

```bash
python scripts/generate_data.py --output-dir data --num-pretrain 500 --num-sft 200 --num-grpo 100 --num-agent 50
```

### Train the Model

```bash
# Stage 1: Pretraining
python trainer/train_pretrain.py --config model/config.json --data data/pretrain.jsonl --out out/pretrain

# Stage 2: Supervised Fine-Tuning
python trainer/train_sft.py --data data/sft.jsonl --out out/sft_1024 --epochs 3

# Stage 3: GRPO (Group Relative Policy Optimization)
python trainer/train_grpo.py --data data/grpo.jsonl --model out/sft_1024.pth

# Stage 4: Agent RL
python trainer/train_agent.py --data data/agent.jsonl --model out/sft_1024.pth
```

### Run the Agent

```bash
# API server (OpenAI-compatible)
python serve/api_server.py --backend api --api-key YOUR_KEY --model qwen-plus --port 8000

# Or with a local model checkpoint
python serve/api_server.py --backend local --model-path out/sft_1024.pth --port 8000

# Streamlit web demo
streamlit run serve/web_demo.py -- --backend api --api-key YOUR_KEY --model qwen-plus
```

### Evaluate

```bash
python scripts/eval_agent.py --backend api --api-key YOUR_KEY --model qwen-plus
```

## Project Structure

```
smartshop-agent/
├── model/                  # Model architecture and configuration
│   ├── config.py           # SmartShopConfig (300M params)
│   ├── model.py            # SmartShopForCausalLM (GQA, RoPE, SwiGLU, MoE)
│   ├── lora.py             # LoRA fine-tuning layers
│   └── provider.py         # Model/data provider utilities
├── dataset/                # Dataset classes for each training stage
│   ├── pretrain_dataset.py
│   ├── sft_dataset.py
│   ├── grpo_dataset.py
│   └── agent_dataset.py
├── trainer/                # Training scripts
│   ├── train_pretrain.py   # Stage 1: Pretraining
│   ├── train_sft.py        # Stage 2: SFT
│   ├── train_grpo.py       # Stage 3: GRPO RL
│   ├── train_agent.py      # Stage 4: Agent RL
│   ├── rollout_engine.py   # Rollout generation for RL
│   └── trainer_utils.py    # Shared training utilities
├── agent/                  # Shopping agent framework
│   ├── core/
│   │   ├── agent.py        # ShoppingAgent (ReAct loop)
│   │   ├── intent.py       # Keyword-based intent recognition
│   │   ├── planner.py      # Task planning
│   │   └── memory.py       # 3-tier memory (short/long/working)
│   ├── backends/
│   │   ├── base.py         # LLMBackend interface
│   │   ├── api.py          # OpenAI-compatible API backend
│   │   └── local.py        # Local model backend
│   ├── tools/              # 7 shopping tools
│   │   ├── search.py       # search_products
│   │   ├── filter.py       # filter_products
│   │   ├── compare.py      # compare_prices
│   │   ├── review.py       # get_reviews
│   │   ├── inventory.py    # check_inventory
│   │   ├── recommend.py    # recommend_products
│   │   └── order.py        # place_order
│   └── rag/                # Retrieval-Augmented Generation
│       ├── knowledge_base.py
│       ├── indexer.py
│       └── retriever.py
├── serve/                  # Serving layer
│   ├── api_server.py       # FastAPI OpenAI-compatible server
│   └── web_demo.py         # Streamlit web demo
├── scripts/
│   ├── generate_data.py    # Synthetic data generation
│   └── eval_agent.py       # Agent evaluation (10 test queries)
├── data/                   # Generated training data
└── requirements.txt
```

## Training Pipeline

```
  Raw Text / Product Data
          │
          v
  ┌──────────────┐
  │  Pretraining  │  Next-token prediction on raw e-commerce text
  └──────┬───────┘
         v
  ┌──────────────┐
  │     SFT      │  Supervised fine-tuning on multi-turn shopping conversations
  └──────┬───────┘
         v
  ┌──────────────┐
  │    GRPO      │  Group Relative Policy Optimization for response quality
  └──────┬───────┘
         v
  ┌──────────────┐
  │  Agent RL    │  Reinforcement learning for tool-use and task completion
  └──────┬───────┘
         v
    Final Model
```

## Agent Architecture

```
  User Query
      │
      v
  ┌─────────────────────────────────────────────────┐
  │                 ShoppingAgent                    │
  │                                                  │
  │  ┌──────────┐  ┌──────────┐  ┌───────────────┐ │
  │  │  Intent   │  │ Planner  │  │ ReAct Loop    │ │
  │  │ Recognizer│  │          │  │ (max 3 turns) │ │
  │  └────┬─────┘  └────┬─────┘  └───────┬───────┘ │
  │       │              │                │          │
  │       v              v                v          │
  │  ┌─────────────────────────────────────────┐    │
  │  │            3-Tier Memory                │    │
  │  │  Short-term │ Long-term │ Working       │    │
  │  │  (messages) │ (SQLite)  │ (tool results)│    │
  │  └─────────────────────────────────────────┘    │
  │       │              │                │          │
  │       v              v                v          │
  │  ┌──────────────────────────────────────────┐   │
  │  │           7 Shopping Tools               │   │
  │  │  search │ filter │ compare │ review      │   │
  │  │  inventory │ recommend │ order           │   │
  │  └──────────────────────────────────────────┘   │
  │                      │                           │
  │                      v                           │
  │  ┌──────────────────────────────────────────┐   │
  │  │          LLM Backend                     │   │
  │  │  API (Qwen/DeepSeek) or Local Model      │   │
  │  └──────────────────────────────────────────┘   │
  └─────────────────────────────────────────────────┘
      │
      v
  Assistant Response
```

## Model Architecture (SmartShop-300M)

| Parameter           | Value   |
|---------------------|---------|
| Hidden size         | 1024    |
| Layers              | 16      |
| Attention heads     | 16      |
| KV heads (GQA)      | 8       |
| Head dimension      | 64      |
| Intermediate size   | 3584    |
| Vocab size          | 32000   |
| Max sequence length | 8192    |
| RoPE theta          | 1e5     |
| Flash Attention     | Yes     |
| MoE support         | Optional|
| LoRA fine-tuning    | Yes     |

Key architectural choices:
- **Grouped-Query Attention (GQA)**: 16 query heads with 8 KV heads for efficient inference
- **Rotary Position Embeddings (RoPE)**: With YaRN scaling support for extended contexts
- **SwiGLU Activation**: Gate/up/down projection pattern in the MLP
- **RMSNorm**: Pre-norm configuration with Q/K head normalization
- **Mixture-of-Experts (optional)**: Top-K routing with auxiliary load-balancing loss
- **LoRA**: Low-rank adaptation for parameter-efficient fine-tuning

## Interview Highlights

This project demonstrates both algorithm and engineering capabilities:

**Algorithm**
- Custom transformer architecture from scratch (GQA, RoPE, SwiGLU, MoE)
- Four-stage training pipeline: Pretrain -> SFT -> GRPO -> Agent RL
- ReAct-style agent loop with tool-use parsing
- Keyword-based intent recognition and 3-tier memory management
- RAG pipeline with FAISS indexing

**Engineering**
- Clean modular codebase with clear separation of concerns
- Abstract backend interface supporting multiple LLM providers
- OpenAI-compatible REST API with streaming support
- SQLite-backed persistent memory with automatic preference extraction
- Synthetic data generation pipeline for all training stages
- Comprehensive evaluation harness with per-intent breakdown
