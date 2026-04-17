"""SmartShop GRPO (Group Relative Policy Optimization) trainer.

Implements online RL fine-tuning with shopping-specific reward design:
- Information accuracy: product info correct (0-1)
- Recommendation relevance: matches user needs (0-1)
- Format quality: structured and polite (0-1)
- Completeness: fully answers question (0-1)
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import math
import re
import warnings
import torch
import torch.nn.functional as F
import torch.distributed as dist
from transformers import AutoTokenizer
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from model.config import SmartShopConfig
from dataset.grpo_dataset import RLAIFDataset
from trainer.trainer_utils import (
    Logger, is_main_process, lm_checkpoint, init_distributed_mode,
    setup_seed, SkipBatchSampler, init_model, LMForRewardModel
)
from trainer.rollout_engine import create_rollout_engine, compute_per_token_logps

warnings.filterwarnings('ignore')


def rep_penalty(text, n=3, cap=0.5):
    """Compute repetition penalty based on n-gram overlap."""
    toks = re.findall(r"\w+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0


def calculate_rewards(prompts, responses, reward_model):
    """Calculate GRPO rewards with shopping-specific scoring.

    Shopping reward design:
    - Length score: appropriate response length (+0.5 / -0.5)
    - Thinking quality: good thinking structure (+1.0 / -0.5)
    - Thinking closure: single think block (+0.25 / -0.25)
    - Repetition penalty: n-gram repetition (-penalty)
    - External RM score: reward model score
    """
    rewards = torch.zeros(len(responses), device=args.device)

    with torch.no_grad():
        reward_model_scores = []

        for i in range(len(prompts)):
            for j in range(args.num_generations):
                response_idx = i * args.num_generations + j
                response = responses[response_idx]
                prompt = prompts[i]

                # Parse messages from prompt
                pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
                matches = re.findall(pattern, prompt, re.DOTALL)
                messages = [{"role": role, "content": content.strip()} for role, content in matches]
                answer = response

                # Length score: reward appropriate-length responses
                rewards[response_idx] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5

                # Thinking quality
                if '}</think' in response:
                    thinking_content, answer_content = response.split('}</think', 1)
                    rewards[response_idx] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5
                    rewards[response_idx] += 0.25 if response.count('}</think') == 1 else -0.25
                    answer = answer_content.strip()

                # Repetition penalty
                rewards[response_idx] -= rep_penalty(answer)

                # External reward model score
                score = reward_model.get_score(messages, answer)
                reward_model_scores.append(score)

        reward_model_scores = torch.tensor(reward_model_scores, device=args.device)
        rewards += reward_model_scores

    return rewards


def grpo_train_epoch(epoch, loader, iters, rollout_engine, ref_model,
                     reward_model, start_step=0, wandb=None, use_sglang=False):
    """Run one GRPO training epoch."""
    for step, batch in enumerate(loader, start=start_step + 1):
        prompts = batch['prompt']  # list[str], length B
        prompt_inputs = tokenizer(
            prompts, return_tensors="pt", padding=True,
            return_token_type_ids=False, padding_side="left",
            add_special_tokens=False
        ).to(args.device)
        if args.max_seq_len:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -args.max_seq_len:]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -args.max_seq_len:]

        rollout_result = rollout_engine.rollout(
            prompt_ids=prompt_inputs["input_ids"],
            attention_mask=prompt_inputs["attention_mask"],
            num_generations=args.num_generations,
            max_new_tokens=args.max_gen_len,
            temperature=0.8,
        )
        outputs = rollout_result.output_ids
        completion_ids = rollout_result.completion_ids
        completions = rollout_result.completions
        old_per_token_logps = rollout_result.per_token_logps.to(args.device)

        # Recompute logps with current policy
        model_unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
        with autocast_ctx:
            if use_sglang or lm_config.use_moe:
                res = model_unwrapped(outputs)
                aux_loss = res.aux_loss if lm_config.use_moe else torch.tensor(0.0, device=args.device)
                logits = res.logits[:, :-1, :]
                per_token_logps = F.log_softmax(logits, dim=-1).gather(
                    2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1)[:, -completion_ids.size(1):]
            else:
                aux_loss = torch.tensor(0.0, device=args.device)
                per_token_logps = rollout_result.per_token_logps

        # Reference model logps
        with torch.no_grad():
            ref_per_token_logps = compute_per_token_logps(
                ref_model, outputs, completion_ids.size(1))

        # Calculate rewards
        rewards = calculate_rewards(prompts, completions, reward_model).to(args.device)

        # Debug logging
        if args.debug_mode and is_main_process() and step % args.debug_interval == 0:
            for i in range(len(prompts)):
                Logger(f"[DEBUG] step={step}, sample[{i}]")
                Logger('-' * 100)
                Logger(f"{'=' * 30} [DEBUG] sample[{i}] CONTEXT_BEGIN {'=' * 30}")
                Logger(prompts[i])
                Logger(f"{'=' * 31} [DEBUG] sample[{i}] CONTEXT_END {'=' * 31}")
                for j in range(args.num_generations):
                    idx = i * args.num_generations + j
                    Logger(f"{'=' * 28} [DEBUG] gen[{j}] RESPONSE_BEGIN {'=' * 28}")
                    Logger(completions[idx])
                    Logger(f"{'=' * 29} [DEBUG] gen[{j}] RESPONSE_END {'=' * 29}")
                    Logger(f"[DEBUG] gen[{j}] reward={rewards[idx].item():.4f}")
                Logger('=' * 100)

        # Group rewards and compute advantages
        grouped_rewards = rewards.view(-1, args.num_generations)
        mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
        std_r = grouped_rewards.std(dim=1).repeat_interleave(args.num_generations)
        advantages = (rewards - mean_r) / (std_r + 1e-4)

        # Completion mask (stop at EOS)
        is_eos = completion_ids == tokenizer.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1),
                             dtype=torch.long, device=args.device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        completion_mask = (torch.arange(is_eos.size(1), device=args.device)
                          .expand(is_eos.size(0), -1) <= eos_idx.unsqueeze(1)).int()

        # KL divergence and policy loss
        kl_div = ref_per_token_logps - per_token_logps
        per_token_kl = torch.exp(kl_div) - kl_div - 1
        ratio = torch.exp(per_token_logps - old_per_token_logps)

        if args.loss_type == "cispo":
            clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()
            per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps
                               - args.beta * per_token_kl)
        else:
            clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
            per_token_loss1 = ratio * advantages.unsqueeze(1)
            per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
            per_token_loss = -(torch.min(per_token_loss1, per_token_loss2)
                               - args.beta * per_token_kl)

        policy_loss = ((per_token_loss * completion_mask).sum(dim=1)
                       / completion_mask.sum(dim=1)).mean()
        loss = (policy_loss + aux_loss) / args.accumulation_steps
        loss.backward()

        if step % args.accumulation_steps == 0:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if is_main_process() and step % args.save_interval == 0:
                rollout_engine.update_policy(model)

        if step % args.log_interval == 0 or step == iters:
            policy_loss_val = loss.item() * args.accumulation_steps
            current_aux_loss = aux_loss.item()
            avg_reward_val = rewards.mean().item()
            avg_len_val = completion_mask.sum(dim=1).float().mean().item()
            kl_ref_val = (((ref_per_token_logps - per_token_logps) * completion_mask).sum().item()
                          / completion_mask.sum().item())
            advantages_mean_val = advantages.mean().item()
            advantages_std_val = advantages.std().item()
            current_lr = optimizer.param_groups[0]['lr']

            Logger(
                f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), '
                f'Reward: {avg_reward_val:.4f}, KL_ref: {kl_ref_val:.4f}, '
                f'Adv Std: {advantages_std_val:.4f}, Adv Mean: {advantages_mean_val:.4f}, '
                f'Actor Loss: {policy_loss_val:.4f}, Avg Response Len: {avg_len_val:.2f}, '
                f'Learning Rate: {current_lr:.8f}'
            )

            if wandb and is_main_process():
                wandb.log({
                    "reward": avg_reward_val,
                    "kl_ref": kl_ref_val,
                    "advantages_std": advantages_std_val,
                    "advantages_mean": advantages_mean_val,
                    "policy_loss": policy_loss_val,
                    "avg_response_len": avg_len_val,
                    "learning_rate": current_lr
                })

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model,
                          optimizer=optimizer, epoch=epoch, step=step,
                          wandb=wandb, save_dir='../checkpoints', scheduler=scheduler)
            model.train()
            del state_dict

    if step > start_step and step % args.accumulation_steps != 0:
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if is_main_process() and step % args.save_interval == 0:
            rollout_engine.update_policy(model)

        del prompt_inputs, outputs, completion_ids, per_token_logps, ref_per_token_logps
        del completions, rewards, grouped_rewards, mean_r, std_r, advantages, completion_mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartShop GRPO")
    parser.add_argument("--save_dir", type=str, default="../out", help="Model save directory")
    parser.add_argument('--save_weight', default='grpo', type=str, help="Checkpoint name prefix")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--log_interval", type=int, default=1, help="Logging interval")
    parser.add_argument("--save_interval", type=int, default=10, help="Save interval")
    parser.add_argument('--hidden_size', default=1024, type=int, help="Hidden dimension")
    parser.add_argument('--num_hidden_layers', default=16, type=int, help="Number of layers")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE")
    parser.add_argument('--max_seq_len', default=1024, type=int, help="Max prompt length")
    parser.add_argument("--max_gen_len", type=int, default=1024, help="Max generation length")
    parser.add_argument("--data_path", type=str, default="../dataset/rlaif.jsonl",
                        help="RLAIF data path")
    parser.add_argument("--num_generations", type=int, default=6,
                        help="Number of generations per prompt")
    parser.add_argument("--beta", type=float, default=0.1, help="KL penalty coefficient")
    parser.add_argument("--loss_type", type=str, default="cispo",
                        choices=["grpo", "cispo"], help="Loss type")
    parser.add_argument("--epsilon", type=float, default=0.2,
                        help="PPO clip epsilon for GRPO")
    parser.add_argument("--epsilon_high", type=float, default=5.0, help="Epsilon upper bound")
    parser.add_argument('--from_weight', default='full_sft', type=str,
                        help="Weight to start from")
    parser.add_argument("--reward_model_path", type=str, default="../../internlm2-1_8b-reward",
                        help="Reward model path")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1],
                        help="Auto-resume from checkpoint")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb/swanlab logging")
    parser.add_argument("--wandb_project", type=str, default="SmartShop-GRPO",
                        help="wandb project name")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1],
                        help="Use torch.compile")
    parser.add_argument("--debug_mode", action="store_true", help="Print debug samples")
    parser.add_argument("--debug_interval", type=int, default=20, help="Debug print interval")
    parser.add_argument("--thinking_ratio", type=float, default=0.9,
                        help="Probability of enabling thinking (0.0~1.0)")
    parser.add_argument("--rollout_engine", type=str, default="sglang",
                        choices=["torch", "sglang"], help="Rollout engine type")
    parser.add_argument("--sglang_base_url", type=str, default="http://localhost:8996",
                        help="SGLang server URL")
    parser.add_argument("--sglang_model_path", type=str, default="../model",
                        help="SGLang tokenizer path")
    parser.add_argument("--sglang_shared_path", type=str, default="./sglang_ckpt_grpo",
                        help="SGLang shared checkpoint path")
    args = parser.parse_args()

    # ========== 1. Initialize environment and random seed ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. Configure directories, model params, check checkpoint ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = SmartShopConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        max_seq_len=args.max_seq_len + args.max_gen_len,
        use_moe=bool(args.use_moe)
    )
    ckp_data = (lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints')
                if args.from_resume == 1 else None)

    # ========== 3. Mixed precision ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. Wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = (f"SmartShop-GRPO-Epoch-{args.epochs}"
                          f"-BS-{args.batch_size}-LR-{args.learning_rate}")
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. Initialize models and data ==========
    base_weight = args.from_weight
    # Policy model
    model, tokenizer = init_model(lm_config, base_weight, device=args.device)
    # Reference model
    ref_model, _ = init_model(lm_config, base_weight, device=args.device)
    ref_model = ref_model.eval().requires_grad_(False)
    # Reward model
    reward_model = LMForRewardModel(args.reward_model_path, device=args.device,
                                    dtype=torch.float16)
    # Rollout engine
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )
    # Data and optimizer
    train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len,
                            thinking_ratio=args.thinking_ratio)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
    iters = len(loader_for_count)
    total_optimizer_steps = math.ceil(iters / args.accumulation_steps) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_optimizer_steps,
                                  eta_min=args.learning_rate / 10)

    # ========== 6. Resume from checkpoint ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scheduler.load_state_dict(ckp_data['scheduler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # ========== 7. Compile and DDP wrap ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
        rollout_engine.update_policy(model)
    if dist.is_initialized():
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        model = DistributedDataParallel(model, device_ids=[local_rank])
    if is_main_process():
        rollout_engine.update_policy(model)

    # ========== 8. Training loop ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler,
                            num_workers=args.num_workers, pin_memory=True)
        use_sglang = (args.rollout_engine == "sglang")
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping {start_step} steps, '
                   f'resuming from step {start_step + 1}')
            grpo_train_epoch(epoch, loader, len(loader) + skip, rollout_engine,
                             ref_model, reward_model, start_step, wandb,
                             use_sglang=use_sglang)
        else:
            grpo_train_epoch(epoch, loader, len(loader), rollout_engine,
                             ref_model, reward_model, 0, wandb,
                             use_sglang=use_sglang)

    # ========== 9. Cleanup ==========
    if dist.is_initialized():
        dist.destroy_process_group()
