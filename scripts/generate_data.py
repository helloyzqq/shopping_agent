"""Synthetic data generation for all training stages.

Generates mock e-commerce data for:
  - Pretraining: raw text about products, shopping, reviews
  - SFT: multi-turn conversations with user/assistant roles
  - GRPO (RLAIF): conversations for RL fine-tuning
  - Agent RL: tool-use conversations with ground-truth labels

Usage:
    python scripts/generate_data.py [--output-dir data] [--num-pretrain 500]
"""

import argparse
import json
import os
import random

# ─── Product catalog ──────────────────────────────────────────────────────────

PRODUCTS = [
    {
        "name": "Nike Air Max 270",
        "category": "shoes",
        "brand": "Nike",
        "price": 1299,
        "description": "Nike Air Max 270运动鞋，采用大面积Air气垫，提供出色的缓震效果。透气网面鞋面，轻便舒适。",
        "features": ["Air气垫缓震", "透气网面", "轻量化设计"],
        "rating": 4.7,
        "reviews": 2340,
    },
    {
        "name": "Adidas Ultraboost 22",
        "category": "shoes",
        "brand": "Adidas",
        "price": 1499,
        "description": "Adidas Ultraboost 22跑鞋，Boost中底科技，Continental橡胶外底，适合日常跑步和休闲穿着。",
        "features": ["Boost中底", "Continental外底", "Primeknit鞋面"],
        "rating": 4.8,
        "reviews": 1890,
    },
    {
        "name": "iPhone 15 Pro",
        "category": "phone",
        "brand": "Apple",
        "price": 7999,
        "description": "iPhone 15 Pro，A17 Pro芯片，钛金属设计，4800万像素主摄，支持USB-C接口。",
        "features": ["A17 Pro芯片", "钛金属机身", "4800万像素", "USB-C"],
        "rating": 4.9,
        "reviews": 5670,
    },
    {
        "name": "小米14",
        "category": "phone",
        "brand": "小米",
        "price": 3999,
        "description": "小米14旗舰手机，搭载骁龙8 Gen3处理器，徕卡光学镜头，5000万像素三摄系统。",
        "features": ["骁龙8 Gen3", "徕卡镜头", "5000万像素", "120W快充"],
        "rating": 4.6,
        "reviews": 4230,
    },
    {
        "name": "MacBook Air M3",
        "category": "laptop",
        "brand": "Apple",
        "price": 8999,
        "description": "MacBook Air搭载M3芯片，13.6英寸Liquid Retina显示屏，18小时续航，8GB统一内存。",
        "features": ["M3芯片", "Liquid Retina屏", "18小时续航", "轻薄设计"],
        "rating": 4.8,
        "reviews": 3120,
    },
    {
        "name": "Sony WH-1000XM5",
        "category": "headphone",
        "brand": "Sony",
        "price": 2299,
        "description": "Sony WH-1000XM5无线降噪耳机，行业领先降噪技术，30小时续航，多点连接。",
        "features": ["主动降噪", "30小时续航", "多点连接", "自适应声音控制"],
        "rating": 4.7,
        "reviews": 1560,
    },
    {
        "name": "华为MatePad Pro 13.2",
        "category": "tablet",
        "brand": "华为",
        "price": 5199,
        "description": "华为MatePad Pro 13.2英寸平板，OLED柔性屏，麒麟9000S芯片，支持M-Pencil手写笔。",
        "features": ["OLED柔性屏", "麒麟9000S", "M-Pencil支持", "HarmonyOS"],
        "rating": 4.5,
        "reviews": 980,
    },
    {
        "name": "戴森V15 Detect",
        "category": "home",
        "brand": "Dyson",
        "price": 4990,
        "description": "戴森V15 Detect智能无绳吸尘器，激光探测微尘，LCD屏实时显示，强劲吸力。",
        "features": ["激光探测", "LCD显示", "压电式传感器", "整机HEPA过滤"],
        "rating": 4.6,
        "reviews": 750,
    },
]

# ─── Pretrain text templates ──────────────────────────────────────────────────

PRETRAIN_TEMPLATES = [
    # Product descriptions
    "{name}是一款优质的{category}产品，由{brand}品牌出品。{description}目前售价{price}元，用户评分{rating}分（满分5分），已有{reviews}条用户评价。",
    "在电商平台上，{brand} {name}是{category}类目中的热门商品。它的主要特点包括：{features_str}。当前价格为{price}元，性价比{rating_desc}。",
    "{name}，{brand}旗下的明星{category}产品。{description}该产品获得了{rating}分的用户好评，累计{reviews}人购买并留下评价。",
    "如果你正在寻找一款好的{category}，{name}值得考虑。价格{price}元，{description}用户评价中提到最多的优点是{top_feature}。",
    # Shopping knowledge
    "网购时选择商品需要注意以下几点：首先看商品评分，{rating}分以上的通常比较可靠；其次看评价数量，{reviews}条以上说明销量不错；最后对比价格和功能，选择性价比最高的。",
    "比较{brand} {name}和同类产品时，需要关注价格、性能参数和用户评价。{name}的优势在于{features_str}，这些特点使它在同价位产品中脱颖而出。",
    "电商平台上的商品推荐算法会根据用户的浏览和购买历史进行个性化推荐。例如，浏览过{category}类商品的用户可能会被推荐{name}等热门产品。",
    "商品评价分析：{name}在电商平台上的平均评分为{rating}分。用户普遍认为该产品的{top_feature}非常出色，但也有部分用户提到价格偏高。",
    # General e-commerce text
    "SmartShop是一个智能购物助手平台，旨在帮助消费者在海量商品中找到最适合自己的产品。通过AI技术分析用户需求，提供个性化的商品推荐和购买建议。",
    "电商购物节期间，很多品牌会推出优惠活动。例如{brand}经常在618和双11期间对{name}等热门商品进行打折，最低可以打到7折。",
    "选择{category}时，建议从以下几个方面考虑：1) 品牌口碑；2) 产品功能是否满足需求；3) 价格是否在预算范围内；4) 售后服务质量。",
    "物流配送是电商体验的重要环节。目前主流电商平台都支持次日达甚至当日达服务。购买{name}等大件商品时，建议选择有保障的物流服务。",
]

# ─── SFT conversation templates ───────────────────────────────────────────────

SFT_CONVERSATIONS = [
    # Product inquiry
    [
        {"role": "user", "content": "我想买一双跑鞋，有什么推荐吗？"},
        {"role": "assistant", "content": "根据您的需求，我为您推荐以下几款跑鞋：\n\n1. **Nike Air Max 270**（¥1299）- 采用Air气垫缓震技术，透气网面设计，适合日常慢跑。\n2. **Adidas Ultraboost 22**（¥1499）- Boost中底科技，脚感极佳，适合长距离跑步。\n\n如果您是初跑者，建议选择Nike Air Max 270，性价比更高。如果您追求专业跑步体验，Ultraboost 22会是更好的选择。\n\n请问您的预算范围是多少？我可以帮您进一步筛选。"},
    ],
    [
        {"role": "user", "content": "帮我比较一下iPhone 15 Pro和小米14"},
        {"role": "assistant", "content": "好的，以下是iPhone 15 Pro和小米14的详细对比：\n\n| 对比项 | iPhone 15 Pro | 小米14 |\n|--------|--------------|--------|\n| 价格 | ¥7,999 | ¥3,999 |\n| 处理器 | A17 Pro | 骁龙8 Gen3 |\n| 主摄 | 4800万像素 | 5000万像素(徕卡) |\n| 充电 | USB-C | 120W快充 |\n| 评分 | 4.9分 | 4.6分 |\n\n**总结：**\n- 如果追求生态系统和拍照体验，选择iPhone 15 Pro\n- 如果注重性价比和快充，小米14是更好的选择\n\n请问您更看重哪些方面？"},
    ],
    [
        {"role": "user", "content": "MacBook Air M3适合编程吗？"},
        {"role": "assistant", "content": "MacBook Air M3非常适合编程使用！以下是具体分析：\n\n**优点：**\n- M3芯片性能强劲，编译速度快\n- 18小时超长续航，移动办公无忧\n- 轻薄便携，只有1.24kg\n- macOS开发环境友好，支持多种编程语言\n\n**适用场景：**\n- Web开发、移动端开发、数据分析\n- 日常编码和轻量级机器学习\n\n**注意事项：**\n- 8GB统一内存对于大型项目可能稍显不足，建议选配16GB版本\n- 如果做重度机器学习训练，建议考虑MacBook Pro\n\n总体来说，对于大多数编程工作，MacBook Air M3是完全够用的。"},
    ],
    [
        {"role": "user", "content": "有没有推荐的降噪耳机？"},
        {"role": "assistant", "content": "为您推荐Sony WH-1000XM5无线降噪耳机（¥2,299）：\n\n**核心优势：**\n- 行业领先的主动降噪技术\n- 30小时超长续航\n- 自适应声音控制，智能调节降噪等级\n- 多点连接，同时连接两台设备\n- 用户评分4.7分，已有1560条好评\n\n这款耳机是降噪耳机中的标杆产品，无论是通勤、办公还是旅行，都能提供出色的降噪体验。\n\n需要了解更多详情或有其他需求吗？"},
    ],
    [
        {"role": "user", "content": "我想给家里买个吸尘器，戴森V15怎么样？"},
        {"role": "assistant", "content": "戴森V15 Detect是一款非常出色的智能吸尘器（¥4,990）：\n\n**亮点功能：**\n- 激光探测微尘技术，清洁可视化\n- LCD屏幕实时显示灰尘数据\n- 压电式传感器自动调节吸力\n- 整机HEPA过滤，过滤99.97%微尘\n\n**适合场景：**\n- 有宠物的家庭（强力吸除宠物毛发）\n- 对清洁度要求高的用户\n- 大户型家庭\n\n用户评分4.6分，是一款高端吸尘器的可靠选择。如果您预算充足，非常推荐入手。"},
    ],
    # Multi-turn conversations
    [
        {"role": "user", "content": "我想换手机，预算5000左右"},
        {"role": "assistant", "content": "5000元预算有很多不错的选择！我为您推荐以下几款：\n\n1. **小米14**（¥3,999）- 骁龙8 Gen3 + 徕卡镜头，性能旗舰\n2. **iPhone 15 Pro**（¥7,999）- 超出预算，但如果能等促销可能到5千多\n\n在5000元预算内，小米14是最优选择，性能和拍照都很出色。\n\n您更偏好哪个品牌？或者有什么特殊需求（如拍照、游戏等）？"},
        {"role": "user", "content": "我平时喜欢拍照，选哪个好？"},
        {"role": "assistant", "content": "如果注重拍照，我的建议如下：\n\n**小米14**（¥3,999）- 拍照之选\n- 徕卡光学镜头，色彩还原自然\n- 5000万像素三摄系统\n- 多种摄影模式（街拍、夜景等）\n\n在5000元预算内，小米14的徕卡镜头会让您获得非常专业的拍照体验。徕卡色彩调校在手机摄影中独树一帜。\n\n如果您愿意增加预算，iPhone 15 Pro的视频拍摄能力更强，但就静态拍照而言，小米14的性价比更高。\n\n需要了解小米14的具体拍照样张对比吗？"},
    ],
    [
        {"role": "user", "content": "帮我推荐一款平板电脑"},
        {"role": "assistant", "content": "为您推荐以下平板电脑：\n\n**华为MatePad Pro 13.2**（¥5,199）\n- 13.2英寸OLED柔性大屏\n- 麒麟9000S芯片，性能流畅\n- 支持M-Pencil手写笔，适合绘图和笔记\n- HarmonyOS系统，多设备协同\n- 用户评分4.5分\n\n这款平板适合办公、学习和娱乐。如果您有华为手机，还能享受多屏协同的便利。\n\n您的主要用途是什么？学习、办公还是娱乐？我可以给您更有针对性的建议。"},
        {"role": "user", "content": "主要是用来上课记笔记"},
        {"role": "assistant", "content": "记笔记的话，华为MatePad Pro 13.2非常适合：\n\n**笔记体验优势：**\n- M-Pencil手写笔延迟极低，书写流畅\n- 13.2英寸大屏，做笔记空间充足\n- OLED屏幕色彩准确，长时间使用不伤眼\n- 支持分屏，可以一边看课件一边记笔记\n\n**推荐配件：**\n- M-Pencil第二代手写笔\n- 磁吸键盘（如需打字）\n\n总体来说，这款平板在学习场景下体验优秀，5199元的价格也是合理的投资。"},
    ],
]

# ─── Tool definitions for agent RL ────────────────────────────────────────────

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_products",
        "description": "搜索电商平台商品",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "category": {"type": "string", "description": "商品类目"},
                "price_max": {"type": "number", "description": "最高价格"},
                "price_min": {"type": "number", "description": "最低价格"},
                "sort_by": {"type": "string", "enum": ["price_asc", "price_desc", "rating", "sales"]},
            },
            "required": ["query"],
        },
    },
}

COMPARE_TOOL = {
    "type": "function",
    "function": {
        "name": "compare_products",
        "description": "比较多个商品的详细参数和评价",
        "parameters": {
            "type": "object",
            "properties": {
                "product_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "要比较的商品名称列表",
                },
            },
            "required": ["product_names"],
        },
    },
}

AGENT_SYSTEM_PROMPT = (
    "你是SmartShop智能购物助手，能够帮助用户搜索和比较商品。"
    "你可以使用search_products工具搜索商品，使用compare_products工具比较商品。"
    "请根据用户需求调用合适的工具，并提供专业的购物建议。"
)

AGENT_CONVERSATIONS = [
    {
        "conversations": [
            {
                "role": "system",
                "content": AGENT_SYSTEM_PROMPT,
                "tools": json.dumps([SEARCH_TOOL, COMPARE_TOOL]),
            },
            {"role": "user", "content": "帮我搜索一下1000到2000元的跑鞋"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_products",
                            "arguments": json.dumps({
                                "query": "跑鞋",
                                "category": "shoes",
                                "price_min": 1000,
                                "price_max": 2000,
                                "sort_by": "rating",
                            }),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps([
                    {"name": "Nike Air Max 270", "price": 1299, "rating": 4.7, "reviews": 2340},
                    {"name": "Adidas Ultraboost 22", "price": 1499, "rating": 4.8, "reviews": 1890},
                ]),
            },
            {
                "role": "assistant",
                "content": "在1000-2000元价位，我为您找到了以下跑鞋：\n\n1. **Adidas Ultraboost 22**（¥1,499）- 评分4.8分，1890条评价\n2. **Nike Air Max 270**（¥1,299）- 评分4.7分，2340条评价\n\n两款都是非常优秀的选择。需要我帮您详细比较这两款吗？",
            },
        ],
        "gt": {
            "expected_tools": ["search_products"],
            "expected_products": ["Nike Air Max 270", "Adidas Ultraboost 22"],
            "intent": "search_shoes",
        },
    },
    {
        "conversations": [
            {
                "role": "system",
                "content": AGENT_SYSTEM_PROMPT,
                "tools": json.dumps([SEARCH_TOOL, COMPARE_TOOL]),
            },
            {"role": "user", "content": "比较一下iPhone 15 Pro和小米14"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "compare_products",
                            "arguments": json.dumps({
                                "product_names": ["iPhone 15 Pro", "小米14"],
                            }),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps({
                    "iPhone 15 Pro": {"price": 7999, "rating": 4.9, "brand": "Apple"},
                    "小米14": {"price": 3999, "rating": 4.6, "brand": "小米"},
                }),
            },
            {
                "role": "assistant",
                "content": "以下是iPhone 15 Pro和小米14的对比：\n\n| 对比项 | iPhone 15 Pro | 小米14 |\n|--------|--------------|--------|\n| 价格 | ¥7,999 | ¥3,999 |\n| 评分 | 4.9分 | 4.6分 |\n\niPhone 15 Pro在评分上略胜一筹，但小米14的性价比更高。您更看重哪些方面呢？",
            },
        ],
        "gt": {
            "expected_tools": ["compare_products"],
            "expected_products": ["iPhone 15 Pro", "小米14"],
            "intent": "compare_phones",
        },
    },
]


# ─── Helper functions ──────────────────────────────────────────────────────────


def _product_features_str(product):
    return "、".join(product["features"])


def _product_top_feature(product):
    return product["features"][0] if product["features"] else "综合表现"


def _rating_desc(rating):
    if rating >= 4.8:
        return "极高"
    elif rating >= 4.5:
        return "很高"
    elif rating >= 4.0:
        return "较高"
    else:
        return "一般"


def generate_pretrain_data(num_samples=500):
    """Generate pretraining text data."""
    samples = []
    for _ in range(num_samples):
        product = random.choice(PRODUCTS)
        template = random.choice(PRETRAIN_TEMPLATES)
        text = template.format(
            name=product["name"],
            category=product["category"],
            brand=product["brand"],
            price=product["price"],
            description=product["description"],
            features_str=_product_features_str(product),
            rating=product["rating"],
            reviews=product["reviews"],
            rating_desc=_rating_desc(product["rating"]),
            top_feature=_product_top_feature(product),
        )
        samples.append({"text": text})
    return samples


def generate_sft_data():
    """Generate SFT conversation data."""
    return [{"conversations": conv} for conv in SFT_CONVERSATIONS]


def generate_grpo_data():
    """Generate GRPO / RLAIF data (same format as SFT but used for RL)."""
    # Reuse SFT conversations for GRPO
    return [{"conversations": conv} for conv in SFT_CONVERSATIONS]


def generate_agent_data():
    """Generate agent RL data with tool use."""
    return AGENT_CONVERSATIONS


def write_jsonl(data, filepath):
    """Write a list of dicts as JSONL."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic training data for SmartShop")
    parser.add_argument("--output-dir", default="data", help="Output directory for generated data")
    parser.add_argument("--num-pretrain", type=int, default=500, help="Number of pretrain samples")
    args = parser.parse_args()

    base_dir = args.output_dir

    # Pretrain
    pretrain_data = generate_pretrain_data(args.num_pretrain)
    write_jsonl(pretrain_data, os.path.join(base_dir, "pretrain", "pretrain_data.jsonl"))
    print(f"Generated {len(pretrain_data)} pretrain samples")

    # SFT
    sft_data = generate_sft_data()
    write_jsonl(sft_data, os.path.join(base_dir, "sft", "sft_data.jsonl"))
    print(f"Generated {len(sft_data)} SFT samples")

    # GRPO
    grpo_data = generate_grpo_data()
    write_jsonl(grpo_data, os.path.join(base_dir, "grpo", "grpo_data.jsonl"))
    print(f"Generated {len(grpo_data)} GRPO samples")

    # Agent RL
    agent_data = generate_agent_data()
    write_jsonl(agent_data, os.path.join(base_dir, "agent", "agent_data.jsonl"))
    print(f"Generated {len(agent_data)} Agent RL samples")

    print(f"\nAll data saved to {base_dir}/")


if __name__ == "__main__":
    main()
