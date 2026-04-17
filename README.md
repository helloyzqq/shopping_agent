# SmartShop-Agent: 电商购物大模型 Agent 系统

> 面向大模型应用算法岗位实习面试的完整项目，涵盖 LLM 底座从零训练、RL 对齐训练、Agent 框架设计、RAG 检索增强、工具调用、记忆管理等核心能力。

---

## 项目简介

SmartShop-Agent 是一个端到端的电商购物 Agent 系统，包含以下核心模块：

- **从零训练的 300M 参数中文 LLM**：GPT-style decoder-only transformer，手写实现 GQA、RoPE、SwiGLU、MoE 等组件
- **双轨道训练架构**：支持从零训练 SmartShop 模型，也支持加载 Qwen3/Qwen3.5 等预训练模型直接做后训练
- **完整训练流水线**：Pretrain → SFT → GRPO → Agent RL，每个阶段都有对应的 trainer 和 dataset
- **模型无关的 Agent 框架**：通过 LLMBackend 抽象层，支持本地模型推理或调用外部 API（Qwen/DeepSeek/OpenAI）
- **7 个电商工具**：搜索、筛选、比价、评价分析、库存查询、推荐、下单
- **三层记忆管理**：短期对话记忆 + SQLite 持久化长期记忆 + 工作记忆
- **RAG 检索增强**：基于 FAISS 的商品知识库向量检索
- **部署服务**：OpenAI 兼容的 FastAPI 服务 + Streamlit 交互式演示

---

## 核心特性

### 算法能力展示
| 能力 | 具体实现 |
|------|----------|
| Transformer 底层 | RMSNorm、RoPE 旋转位置编码、GQA 分组查询注意力、SwiGLU 激活函数 |
| MoE 混合专家 | Top-K 路由 + 负载均衡辅助 Loss，可选开启 |
| LoRA 高效微调 | 低秩自适应，支持 apply/save/load/merge |
| RL 对齐训练 | GRPO（组相对策略优化）、DPO（直接偏好优化） |
| Agent RL | 多轮工具调用训练，GRPO-style rollout + 电商奖励设计 |
| 分布式训练 | PyTorch DDP，支持 4-6 卡并行 |

### 工程能力展示
| 能力 | 具体实现 |
|------|----------|
| 双轨道架构 | ModelProvider 统一接口，从零训练 / HuggingFace 微调无缝切换 |
| Agent 框架 | LLMBackend 抽象层，本地模型 / 外部 API / vLLM 无缝切换 |
| 记忆管理 | 三层架构（短期 / 长期 / 工作记忆），SQLite 持久化 |
| RAG 检索 | FAISS 向量索引 + sentence-transformers 编码 |
| API 服务 | OpenAI 兼容格式，支持 streaming |
| 数据流水线 | 合成数据生成脚本，覆盖所有训练阶段 |

---

## 快速开始

### 环境配置

```bash
# 创建并激活虚拟环境
cd smartshop-agent
uv venv .venv --python 3.12
source .venv/bin/activate

# 安装 PyTorch（CUDA 12.4）
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 安装其他依赖
uv pip install transformers datasets sentencepiece faiss-cpu \
    sentence-transformers fastapi uvicorn streamlit openai swanlab pytest
```

### 生成训练数据

```bash
# 生成各阶段的合成训练数据
python scripts/generate_data.py --stage pretrain --output data/pretrain/products.jsonl --count 5000
python scripts/generate_data.py --stage sft --output data/sft/sft_shopping.jsonl --count 3000
python scripts/generate_data.py --stage grpo --output data/grpo/grpo_shopping.jsonl --count 1000
python scripts/generate_data.py --stage agent --output data/agent/agent_rl.jsonl --count 500
```

> **提示**：合成数据仅用于快速验证流程。生产环境中建议使用 GPT-4/Claude 生成高质量对话数据，或从电商开放平台获取真实商品数据。

### 训练模型

#### 轨道 A：从零训练 SmartShop-300M

```bash
# 分布式训练（4卡）
torchrun --nproc_per_node=4 trainer/train_pretrain.py \
    --data_path data/pretrain/products.jsonl \
    --hidden_size 1024 --num_hidden_layers 16 \
    --epochs 2 --batch_size 32 --accumulation_steps 8 \
    --learning_rate 5e-4 --save_dir out

# SFT 微调
torchrun --nproc_per_node=4 trainer/train_sft.py \
    --data_path data/sft/sft_shopping.jsonl \
    --from_weight pretrain --hidden_size 1024 --num_hidden_layers 16 \
    --epochs 3 --batch_size 16 --learning_rate 1e-5

# GRPO 强化学习对齐
torchrun --nproc_per_node=4 trainer/train_grpo.py \
    --data_path data/grpo/grpo_shopping.jsonl \
    --from_weight full_sft --hidden_size 1024 --num_hidden_layers 16 \
    --num_generations 6 --learning_rate 3e-7

# Agent RL 工具调用训练
torchrun --nproc_per_node=4 trainer/train_agent.py \
    --data_path data/agent/agent_rl.jsonl \
    --from_weight full_sft --hidden_size 1024 --num_hidden_layers 16 \
    --num_generations 4 --learning_rate 3e-7
```

#### 轨道 B：基于 Qwen3 预训练模型微调

```bash
# SFT（直接加载 Qwen3 权重）
python trainer/train_sft.py \
    --data_path data/sft/sft_shopping.jsonl \
    --model_type qwen3 --model_name Qwen/Qwen3-1.7B \
    --epochs 3 --learning_rate 1e-5

# GRPO / Agent RL 同理，指定 model_type 和 model_name 即可
```

### 启动 Agent

#### 方式一：Streamlit Web 演示（推荐）

```bash
streamlit run serve/web_demo.py
```

在侧边栏配置后端：
- **API 模式**：填入 API 地址和 Key，即可使用 Qwen/DeepSeek 等外部模型
- **本地模式**：填入训练好的 .pth 模型路径

#### 方式二：FastAPI 服务

```bash
# 使用外部 API
python serve/api_server.py --backend api \
    --api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --api-key YOUR_API_KEY \
    --model qwen-plus --port 8000

# 使用本地训练模型
python serve/api_server.py --backend local \
    --model-path out/sft_1024.pth \
    --port 8000
```

调用示例：
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")
response = client.chat.completions.create(
    model="smartshop",
    messages=[{"role": "user", "content": "帮我推荐一款500元以内的跑步鞋"}]
)
print(response.choices[0].message.content)
```

### 评估

```bash
python scripts/eval_agent.py --backend api --api-key YOUR_KEY --model qwen-plus
```

---

## 项目结构

```
smartshop-agent/
├── model/                          # LLM 模型架构
│   ├── config.py                   # SmartShopConfig（300M 默认参数）
│   ├── model.py                    # SmartShopForCausalLM（GQA, RoPE, SwiGLU, MoE）
│   ├── lora.py                     # LoRA 低秩自适应（apply/save/load/merge）
│   └── provider.py                 # ModelProvider（双轨道统一加载）
├── dataset/                        # 数据处理
│   ├── pretrain_dataset.py         # 预训练数据集（JSONL text 格式）
│   ├── sft_dataset.py              # SFT 数据集（多轮对话 + 标签掩码）
│   ├── grpo_dataset.py             # GRPO 数据集（返回原始 prompt）
│   └── agent_dataset.py            # Agent RL 数据集（messages + tools + gt）
├── trainer/                        # 训练流水线
│   ├── trainer_utils.py            # 训练工具（DDP, LR调度, 断点续训, 奖励模型）
│   ├── rollout_engine.py           # Rollout 引擎（PyTorch / SGLang）
│   ├── train_pretrain.py           # 预训练（Next Token Prediction）
│   ├── train_sft.py                # 监督微调（双轨道共用）
│   ├── train_grpo.py               # GRPO 强化学习对齐
│   └── train_agent.py              # Agent RL（多轮工具调用训练）
├── agent/                          # Agent 框架（模型无关）
│   ├── core/
│   │   ├── agent.py                # ShoppingAgent（ReAct 主循环）
│   │   ├── memory.py               # 三层记忆管理（短期/长期/工作记忆）
│   │   ├── intent.py               # 意图识别（关键词匹配）
│   │   └── planner.py              # 任务规划（意图→工具映射）
│   ├── backends/
│   │   ├── base.py                 # LLMBackend 抽象基类
│   │   ├── local.py                # 本地模型后端
│   │   └── api.py                  # 外部 API 后端（OpenAI 兼容）
│   ├── tools/                      # 7 个电商工具
│   │   ├── base.py                 # Tool 基类
│   │   ├── mock_data.py            # 模拟商品数据
│   │   ├── search.py               # search_products（关键词/类别/品牌搜索）
│   │   ├── filter.py               # filter_products（价格/评分/销量筛选）
│   │   ├── compare.py              # compare_prices（跨商品比价）
│   │   ├── review.py               # analyze_reviews（评价分析+关键词提取）
│   │   ├── inventory.py            # check_inventory（库存查询）
│   │   ├── recommend.py            # recommend_products（个性化推荐）
│   │   └── order.py                # place_order（模拟下单）
│   └── rag/                        # RAG 检索增强
│       ├── knowledge_base.py       # 商品知识库
│       ├── indexer.py              # FAISS 向量索引
│       └── retriever.py            # 向量检索器
├── serve/                          # 部署服务
│   ├── api_server.py               # FastAPI 服务（OpenAI 兼容）
│   └── web_demo.py                 # Streamlit 交互式演示
├── scripts/                        # 辅助脚本
│   ├── generate_data.py            # 合成数据生成
│   └── eval_agent.py               # Agent 评估（10 个测试查询）
├── data/                           # 训练数据目录
├── tests/                          # 测试（112 个测试用例）
├── requirements.txt                # 依赖列表
└── README.md                       # 本文件
```

---

## 训练流水线详解

```
  原始文本 / 商品数据
          │
          v
  ┌──────────────┐
  │  预训练       │  Next Token Prediction，学习语言基础能力
  │  Pretrain     │  数据：电商商品描述 + 评论 + 通用中文（7:3）
  │  LR=5e-4      │  约 8-12 小时（4×4090）
  └──────┬───────┘
         v
  ┌──────────────┐
  │  监督微调     │  多轮购物对话，学习电商助手角色
  │  SFT          │  Label 只在 assistant 回答部分计算 loss
  │  LR=1e-5      │  约 2-3 小时（4×4090）
  └──────┬───────┘
         v
  ┌──────────────┐
  │  GRPO 对齐    │  组相对策略优化，提升回答质量
  │  RL           │  每个prompt生成6个回答，组内对比打分
  │  LR=3e-7      │  约 1-2 小时（4×4090）
  └──────┬───────┘
         v
  ┌──────────────┐
  │  Agent RL     │  多轮工具调用训练，学习何时调用哪个工具
  │  Tool Use     │  奖励：工具选择正确性 + 参数准确性 + GT验证
  │  LR=3e-7      │  约 1-2 小时（4×4090）
  └──────┬───────┘
         v
    最终模型
```

### 各阶段数据格式

**Pretrain**: `{"text": "商品描述文本..."}`
**SFT**: `{"conversations": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
**GRPO**: 同 SFT 格式，使用 prompt 部分
**Agent RL**: `{"conversations": [...], "tools": [...], "gt": ["expected_answer"]}`

---

## Agent 架构详解

```
  用户输入
      │
      v
  ┌──────────────────────────────────────────────────────────┐
  │                    ShoppingAgent                          │
  │                                                          │
  │  ┌────────────┐  ┌────────────┐  ┌───────────────────┐  │
  │  │  意图识别   │  │  任务规划   │  │  ReAct 推理循环   │  │
  │  │  Intent     │  │  Planner   │  │  (最多 3 轮)      │  │
  │  └─────┬──────┘  └─────┬──────┘  └────────┬──────────┘  │
  │        │               │                   │             │
  │        v               v                   v             │
  │  ┌────────────────────────────────────────────────────┐  │
  │  │                 三层记忆管理                        │  │
  │  │  短期记忆      │  长期记忆        │  工作记忆       │  │
  │  │  (对话历史)    │  (SQLite持久化)  │  (工具中间结果) │  │
  │  │  自动截断      │  用户偏好画像    │  任务完成后清空  │  │
  │  └────────────────────────────────────────────────────┘  │
  │        │               │                   │             │
  │        v               v                   v             │
  │  ┌────────────────────────────────────────────────────┐  │
  │  │              7 个电商工具                           │  │
  │  │  搜索 │ 筛选 │ 比价 │ 评价分析                      │  │
  │  │  库存查询 │ 商品推荐 │ 模拟下单                      │  │
  │  └────────────────────────────────────────────────────┘  │
  │        │                                                  │
  │        v                                                  │
  │  ┌────────────────────────────────────────────────────┐  │
  │  │              RAG 检索增强                           │  │
  │  │  商品知识库 → FAISS 向量索引 → Top-K 检索          │  │
  │  └────────────────────────────────────────────────────┘  │
  │        │                                                  │
  │        v                                                  │
  │  ┌────────────────────────────────────────────────────┐  │
  │  │              LLM Backend（模型无关）                │  │
  │  │  本地模型 (.pth) │ 外部API (Qwen/DeepSeek)         │  │
  │  └────────────────────────────────────────────────────┘  │
  └──────────────────────────────────────────────────────────┘
      │
      v
  助手回复
```

### ReAct 推理流程示例

```
用户：我想买一双跑步鞋，预算800左右

Thought: 用户想买跑步鞋，需要先搜索商品
Action: search_products(keywords="跑步鞋")
Observation: [Nike Air Max 270 ¥899, Adidas Ultraboost ¥1099, New Balance 990v5 ¥1499]

Thought: Nike Air Max 在预算附近，需要筛选一下
Action: filter_products(min_price=500, max_price=900)
Observation: [Nike Air Max 270 ¥899, 评分4.7, 月销1.5万+]

Answer: 为您推荐 Nike Air Max 270（¥899），评分4.7分，月销1.5万+，
       气垫缓震设计非常适合日常慢跑。略超预算但性价比很高，需要帮您下单吗？
```

---

## 模型架构规格（SmartShop-300M）

| 参数 | 值 | 说明 |
|------|-----|------|
| hidden_size | 1024 | 隐藏层维度 |
| num_hidden_layers | 16 | Transformer 层数 |
| num_attention_heads | 16 | 查询注意力头数 |
| num_key_value_heads | 8 | KV 头数（GQA 2:1） |
| head_dim | 64 | 每个头的维度 |
| intermediate_size | 3584 | SwiGLU FFN 中间层维度 |
| vocab_size | 32000 | 词表大小 |
| max_position_embeddings | 8192 | 最大序列长度 |
| rope_theta | 1e5 | RoPE 基础频率 |
| **总参数量** | **~259M** | 包含权重绑定 |

### 关键架构选择

- **GQA（分组查询注意力）**：16 个 query head / 8 个 KV head，减少 KV Cache 显存占用，推理更高效
- **RoPE（旋转位置编码）**：支持 YaRN 长文本外推，训练 8K 可外推到更长
- **SwiGLU 激活函数**：`down_proj(silu(gate_proj(x)) * up_proj(x))`，LLaMA-style 三投影设计
- **RMSNorm**：替代 LayerNorm，Pre-Norm 配置 + Q/K 头独立归一化
- **MoE（可选）**：Top-K=1 路由，4 个 Expert，带负载均衡辅助 Loss
- **LoRA**：低秩自适应微调，rank=16，支持 apply/save/load/merge
- **Flash Attention**：自动使用 `F.scaled_dot_product_attention`，无需额外库

---

## 奖励设计

### GRPO 奖励（回答质量对齐）

| 维度 | 分值 | 说明 |
|------|------|------|
| 信息准确性 | 0-1 | 商品信息是否正确 |
| 推荐相关性 | 0-1 | 是否匹配用户需求 |
| 格式规范性 | 0-1 | 回答是否结构清晰 |
| 完整性 | 0-1 | 是否完整回答了问题 |
| 外部 RM | -3~3 | 可选接入奖励模型 |

优势计算：`advantage = (reward - group_mean) / (group_std + 1e-4)`

### Agent RL 奖励（工具调用训练）

| 场景 | 奖励项 | 分值 |
|------|--------|------|
| 无工具调用 | 回答长度合理 | +0.5 / -0.5 |
| 无工具调用 | 思考质量 | +1.0 / -0.5 |
| 有工具调用 | 工具选择正确性 | +0.5 / -0.5×gap |
| 有工具调用 | GT 验证 | +2.5 × correct / total |
| 有工具调用 | 未完成惩罚 | -0.5 |

所有奖励 clip 到 [-3.0, 3.0]。

---

## 面试展示建议

### 算法亮点（深度讲解）

1. **GQA vs MHA 的 trade-off**：显存占用 vs 计算量，为什么 2:1 比例是好的选择
2. **RoPE 原理**：为什么旋转位置编码比绝对/相对位置编码更好，YaRN 外推策略
3. **SwiGLU vs ReLU/GLU**：为什么 LLaMA 系列都用 SwiGLU
4. **GRPO vs PPO vs DPO**：三种 RL 对齐算法的对比，为什么 GRPO 不需要 Critic 模型
5. **MoE 路由机制**：负载均衡为什么重要，auxiliary loss 的设计思路
6. **Agent RL 奖励设计**：如何设计多信号奖励函数平衡工具选择和回答质量

### 工程亮点（展示能力）

1. **双轨道架构**：同一个训练框架支持从零训练和预训练模型微调
2. **LLMBackend 抽象**：Agent 框架完全解耦模型实现，本地/API 无缝切换
3. **三层记忆管理**：短期对话 + 长期偏好 + 工作记忆的协作机制
4. **分布式训练**：DDP + gradient accumulation + 断点续训
5. **完整工具链**：从数据生成到训练到部署的全流程

### 演示建议

1. 用 Streamlit 做 Live Demo，展示多轮购物对话
2. 切换本地模型 vs API 模型，展示 Agent 框架的通用性
3. 打开记忆面板，展示三层记忆的工作过程
4. 对比不同训练阶段（pretrain / sft / grpo）的模型效果
