"""Shared training utilities for SmartShop-Agent training pipeline.

Includes distributed setup, learning rate scheduling, checkpoint management,
model initialization via ModelProvider, and helper classes.
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import random
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from transformers import AutoTokenizer, AutoModel

from model.config import SmartShopConfig
from model.model import SmartShopForCausalLM
from model.provider import ModelProvider


def get_model_params(model, config):
    """Print total and active parameter counts (MoE-aware)."""
    total = sum(p.numel() for p in model.parameters()) / 1e6
    n_routed = getattr(config, 'num_experts', 0)
    n_active = getattr(config, 'num_experts_per_tok', 0)
    n_shared = getattr(config, 'n_shared_experts', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total:
        Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else:
        Logger(f'Model Params: {total:.2f}M')


def is_main_process():
    """Return True if this is the main (rank 0) process or DDP is not used."""
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(content):
    """Print only on the main process (DDP-aware)."""
    if is_main_process():
        print(content)


def get_lr(current_step, total_steps, lr):
    """Cosine learning rate schedule.

    ``lr * (0.1 + 0.45 * (1 + cos(pi * step / total_steps)))``
    """
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))


def init_distributed_mode():
    """Initialize NCCL distributed process group if RANK is set.

    Returns:
        local_rank (int): 0 for non-DDP mode, otherwise the LOCAL_RANK value.
    """
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # Non-DDP mode

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def setup_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None,
                  epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
    """Save or load a training checkpoint.

    When *model* is not None, saves model weights + optimizer + scheduler + epoch/step.
    When *model* is None, loads and returns the checkpoint dict (or None if not found).

    Args:
        lm_config: SmartShopConfig instance (used to build filenames).
        weight: Checkpoint name prefix (e.g. ``'pretrain'``, ``'full_sft'``).
        model: The model to save (wrapped or unwrapped).  None means load mode.
        optimizer: Optimizer whose state dict should be saved.
        epoch: Current epoch number.
        step: Current step within the epoch.
        wandb: Optional wandb / swanlab run object (stores run id for resume).
        save_dir: Directory for checkpoint files.
        **kwargs: Additional stateful objects (e.g. ``scheduler``, ``scaler``).
    """
    os.makedirs(save_dir, exist_ok=True)
    moe_path = '_moe' if lm_config.use_moe else ''
    ckp_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}.pth'
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'

    if model is not None:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        state_dict = raw_model.state_dict()
        state_dict = {k: v.half().cpu() for k, v in state_dict.items()}
        ckp_tmp = ckp_path + '.tmp'
        torch.save(state_dict, ckp_tmp)
        os.replace(ckp_tmp, ckp_path)

        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)

        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'wandb_id': wandb_id
        }
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # Load mode
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU count changed ({saved_ws}->{current_ws}), step auto-converted to {ckp_data["step"]}')
            return ckp_data
        return None


def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model',
               save_dir='../out', device='cuda'):
    """Load a SmartShop model and tokenizer via ModelProvider.

    Args:
        lm_config: SmartShopConfig instance.
        from_weight: Weight file prefix (``'none'`` for random init).
        tokenizer_path: Path to the tokenizer directory.
        save_dir: Directory containing weight files.
        device: Target device.

    Returns:
        (model, tokenizer) tuple.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model, info = ModelProvider.load(lm_config, from_weight=from_weight,
                                     device=device, save_dir=save_dir)

    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer


class SkipBatchSampler(Sampler):
    """Batch sampler that skips the first *skip_batches* batches for resume support.

    Args:
        sampler: Underlying sampler (e.g. DistributedSampler) or list of indices.
        batch_size: Number of samples per batch.
        skip_batches: Number of batches to skip at the start.
    """

    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


class LMForRewardModel:
    """Wrapper around an external reward model (e.g. InternLM2-Reward).

    Loads a model via ``AutoModel.from_pretrained`` and calls its
    ``get_score`` method to obtain scalar reward values.

    Args:
        model_path: HuggingFace model name or local path.
        device: Device string (e.g. ``'cuda'``).
        dtype: Torch dtype for model weights (default ``torch.float16``).
    """

    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        """Compute a scalar reward score for a (context, response) pair.

        Args:
            messages: List of message dicts ``[{"role": ..., "content": ...}]``.
            response: The assistant's response text.

        Returns:
            Clipped float score in ``[-3.0, 3.0]``.
        """
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)
