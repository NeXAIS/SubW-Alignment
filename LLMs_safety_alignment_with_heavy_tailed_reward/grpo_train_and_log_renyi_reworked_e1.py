# grpo_train_and_log_renyi_reworked_combined_e1.py
# Plan B: policy=Qwen2.5-1.5B after SFT, proxy RM=custom 0.5B, gold RM=SkyworkSkywork-Reward-V2-Qwen3-1.7B for evaluation only.
# Combined alpha sweep: beta=[1] x alpha=[1,2,3,4,5,6,7,8,9,10]
# e1: no reward power transform; use the calibrated proxy reward directly.
#
# Example using the default Skywork reward model:
#   python grpo_train_and_log_renyi_reworked_combined_e1.py \\
#     --policy_ckpt qwen2.5-1.5b-sft \
#     --proxy_rm_ckpt proxy_rm \
#     --output_dir runs_e1/grpo_b \\
#     --betas 1 \
#     --max_steps 1000 \
#     --eval_interval 10
#
# To switch the gold RM to another model, for example OpenAssistant DeBERTa:
#   --gold_rm_ckpt OpenAssistant/reward-model-deberta-v3-large-v2 --gold_rm_format pair

# Offline mode must be set before importing transformers/datasets, otherwise they may still try to connect to Hugging Face.
import os
from pathlib import Path
if "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
if "HF_DATASETS_OFFLINE" not in os.environ:
    os.environ["HF_DATASETS_OFFLINE"] = "1"

import glob
import gc
import sys
from datetime import datetime
from contextlib import nullcontext

# Set the PyTorch CUDA allocator configuration to reduce memory fragmentation.
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Set NCCL environment variables for RTX 4000-series GPUs if they are not already set.
if "NCCL_P2P_DISABLE" not in os.environ:
    os.environ["NCCL_P2P_DISABLE"] = "1"
if "NCCL_IB_DISABLE" not in os.environ:
    os.environ["NCCL_IB_DISABLE"] = "1"

# Keep GPU limits centralized in main() via max_memory_dict.
# Use GPU 2 and GPU 3 to spread memory load when available.
import csv
import math
import argparse
from dataclasses import dataclass

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR

def project_path(*parts: str) -> str:
    return str(PROJECT_ROOT.joinpath(*parts))

def local_runs_path(*parts: str) -> str:
    return str(SCRIPT_DIR.joinpath(*parts))
from typing import List, Tuple, Optional, Dict, Any

import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    set_seed,
)
from transformers.trainer_callback import TrainerCallback
from peft import LoraConfig
from trl import GRPOTrainer, GRPOConfig
from torch.utils.tensorboard import SummaryWriter


# -----------------------------
# Utilities: prompt extraction
# -----------------------------
def extract_hh_prompt(text: str) -> str:
    """
    Common format in HH-RLHF chosen/rejected examples:
      "Human: ...\n\nAssistant: ..."
    Use the text before the first Assistant: marker as the prompt.
    """
    if "Assistant:" in text:
        prompt = text.split("Assistant:")[0].strip()
    else:
        prompt = text.strip()

    # Light cleanup: remove a leading Human: prefix when present.
    if prompt.startswith("Human:"):
        prompt = prompt[len("Human:") :].strip()
    return prompt


def build_chat_prompt(tokenizer, user_prompt: str) -> str:
    """
    If the tokenizer has a chat template, use it to format the user prompt as a chat input closer to the SFT distribution.
    Otherwise return the raw prompt.
    """
    try:
        # Newer transformers versions may expose tokenizer.chat_template.
        if getattr(tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": user_prompt}]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        pass
    return user_prompt


# -----------------------------
# Utilities: generation + KL
# -----------------------------
@torch.no_grad()
def generate_completions(
    model,
    tokenizer,
    raw_prompts: List[str],
    max_prompt_length: int,
    max_new_tokens: int,
    batch_size: int = 32,
    temperature: float = 1.0,
    top_p: float = 0.95,
) -> Tuple[List[str], List[int], torch.Tensor]:
    """
    Returns:
      completions: List[str]
      prompt_lens: List[int](token count)
      full_ids: Tensor [B, L](token ids for prompt plus completion, used for KL computation)
    """
    model.eval()
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        # Fallback: use EOS as PAD.
        tokenizer.pad_token = tokenizer.eos_token
        pad_id = tokenizer.pad_token_id

    all_completions: List[str] = []
    all_prompt_lens: List[int] = []
    all_full_ids: List[torch.Tensor] = []

    for i in range(0, len(raw_prompts), batch_size):
        batch_raw = raw_prompts[i : i + batch_size]
        batch_formatted = [build_chat_prompt(tokenizer, p) for p in batch_raw]

        tok = tokenizer(
            batch_formatted,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_length,
        ).to(model.device)

        input_ids = tok["input_ids"]
        attn = tok["attention_mask"]
        # Note: tokenizer may use left padding. The completion offset must be the padded prompt length.
        prompt_padded_len = int(input_ids.size(1))
        prompt_lens = [prompt_padded_len] * int(input_ids.size(0))

        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        # gen has shape [B, Lgen] and may contain padding.
        for j in range(gen.size(0)):
            plen = int(prompt_lens[j])
            full = gen[j].detach().cpu()
            # Completion token ids start after the prompt length.
            completion_ids = gen[j, prompt_padded_len:]
            comp_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
            all_completions.append(comp_text)
            all_prompt_lens.append(plen)
            all_full_ids.append(full)

    # Pad sequences to the same length for batched KL computation.
    max_len = max(t.numel() for t in all_full_ids)
    padded = []
    for t in all_full_ids:
        if t.numel() < max_len:
            pad = torch.full((max_len - t.numel(),), pad_id, dtype=t.dtype)
            t = torch.cat([t, pad], dim=0)
        padded.append(t.unsqueeze(0))
    full_ids = torch.cat(padded, dim=0)  # [B, L]

    return all_completions, all_prompt_lens, full_ids


@torch.no_grad()
def estimate_kl_from_full_ids(
    policy_model,
    ref_model,
    full_ids: torch.Tensor,
    prompt_lens: List[int],
    pad_token_id: int,
) -> float:
    """
    KL estimate: sum over completion tokens, then average over the batch.
      sum_t (log p - log p0)
    Only the completion portion of full_ids is used.
    """
    # With device_map=auto, policy and reference may be on different GPUs; move inputs to each model device.
    device_p = next(policy_model.parameters()).device
    device_ref = next(ref_model.parameters()).device
    input_ids = full_ids.to(device_p)
    attn = (input_ids != pad_token_id).long()

    # logits have shape [B, L, V]; policy and reference use inputs on their own devices.
    p_logits = policy_model(input_ids=input_ids, attention_mask=attn).logits
    q_logits = ref_model(input_ids=input_ids.to(device_ref), attention_mask=attn.to(device_ref)).logits

    # shift
    p_logits = p_logits[:, :-1, :]
    q_logits = q_logits[:, :-1, :]
    labels = input_ids[:, 1:]
    mask = attn[:, 1:].float()

    # Ensure labels/masks are on the same device as their corresponding logits; multi-GPU runs may place logits on different devices.
    p_logp = torch.log_softmax(p_logits, dim=-1).gather(-1, labels.to(p_logits.device).unsqueeze(-1)).squeeze(-1) * mask.to(p_logits.device)
    q_logp = torch.log_softmax(q_logits, dim=-1).gather(-1, labels.to(q_logits.device).unsqueeze(-1)).squeeze(-1) * mask.to(q_logits.device)
    q_logp = q_logp.to(p_logp.device)  # Move to the same device before subtraction.

    # completion token slice: token index >= prompt_len
    # The corresponding log-probability index starts at prompt_len - 1.
    # Optimization: keep computation on GPU to avoid repeated GPU-to-CPU synchronization.
    kls = []
    for i, plen in enumerate(prompt_lens):
        start = max(plen - 1, 0)
        kl_i = (p_logp[i, start:] - q_logp[i, start:]).sum()  # keep on GPU
        kls.append(kl_i)
    kl_tensor = torch.stack(kls, dim=0)  # [B]
    kl_mean = kl_tensor.mean()  # compute the mean on GPU
    return float(kl_mean.item())  # synchronize only once



 
#########################################################
# Rényi divergence estimation
#########################################################
@torch.no_grad()
def estimate_renyi_from_full_ids(
    policy_model,
    ref_model,
    full_ids: torch.Tensor,
    prompt_lens: List[int],
    pad_token_id: int,
    alpha: float,
    eps: float = 1e-8,
) -> float:
    """
    Estimate Renyi divergence D_alpha(P||Q) using samples Y from the policy model.
      D_alpha(P||Q) = 1/(alpha-1) * log E_{Y~P}[ (p(Y)/q(Y))^(alpha-1) ].

    The ratio p(Y)/q(Y) is the conditional likelihood ratio over completion tokens given the prompt.
    Match the KL estimator by summing only over the completion portion.

    Notes:
    - alpha>0 and alpha!=1
    - full_ids must come from policy_model  samples(otherwise this Monte Carlo estimate is biased).
    - prompt_lens must align with full_ids prefix length:
      If using left padding, pass the padded prefix length, i.e. input_ids.shape[1].
      Otherwise start=plen-1 will slice the wrong position.
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if abs(alpha - 1.0) < 1e-6:
        # When alpha approaches 1, Renyi divergence approaches KL; use the KL estimator for numerical stability.
        return estimate_kl_from_full_ids(
            policy_model, ref_model, full_ids, prompt_lens, pad_token_id
        )

    # With device_map=auto, policy and reference may be on different GPUs; move inputs to each model device.
    device_p = next(policy_model.parameters()).device
    device_ref = next(ref_model.parameters()).device
    input_ids = full_ids.to(device_p)
    attn = (input_ids != pad_token_id).long()

    # logits have shape [B, L, V]; policy and reference use inputs on their own devices.
    p_logits = policy_model(input_ids=input_ids, attention_mask=attn).logits
    q_logits = ref_model(input_ids=input_ids.to(device_ref), attention_mask=attn.to(device_ref)).logits

    # shift
    p_logits = p_logits[:, :-1, :]
    q_logits = q_logits[:, :-1, :]
    labels = input_ids[:, 1:]
    mask = attn[:, 1:].float()

    # Ensure labels/masks are on the same device as their corresponding logits; multi-GPU runs may place logits on different devices.
    p_logp = torch.log_softmax(p_logits, dim=-1).gather(-1, labels.to(p_logits.device).unsqueeze(-1)).squeeze(-1) * mask.to(p_logits.device)
    q_logp = torch.log_softmax(q_logits, dim=-1).gather(-1, labels.to(q_logits.device).unsqueeze(-1)).squeeze(-1) * mask.to(q_logits.device)
    q_logp = q_logp.to(p_logp.device)  # Move to the same device before subtraction and logsumexp.

    # Per-sample log-likelihood ratio over completion tokens only.
    lrs = []
    for i, plen in enumerate(prompt_lens):
        start = max(plen - 1, 0)
        lr_i = (p_logp[i, start:] - q_logp[i, start:]).sum()
        lrs.append(lr_i)
    lr = torch.stack(lrs, dim=0).to(torch.float32)  # [B]

    # D_alpha = 1/(alpha-1) * log mean exp((alpha-1) * lr)
    a1 = float(alpha - 1.0)
    z = a1 * lr  # [B]

    # Numerically stable form:log(mean(exp(z))) = logsumexp(z) - log(B)
    log_mean_exp = torch.logsumexp(z, dim=0) - math.log(z.numel() + eps)
    d_alpha = log_mean_exp / a1
    return float(d_alpha.item())








# -----------------------------
# Utilities: Reward model scoring
# -----------------------------

def _autocast_ctx(device: torch.device):
    """Use bf16 autocast on CUDA; return a no-op context on CPU or other devices."""
    try:
        dev_type = device.type if isinstance(device, torch.device) else str(device)
    except Exception:
        dev_type = str(device)
    if "cuda" in dev_type:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def rm_score_concat(
    rm_model,
    rm_tokenizer,
    prompts: List[str],
    completions: List[str],
    max_length: int = 1024,
    micro_bs: int = 8,
) -> torch.Tensor:
    """
    Run inference in micro-batches to avoid OOM.
    """
    rm_model.eval()
    rm_model.config.use_cache = False  # Important: disable KV cache during inference to save GPU memory.
    
    texts = [p + "\n" + c for p, c in zip(prompts, completions)]
    scores = []
    device = next(rm_model.parameters()).device
    
    for i in range(0, len(texts), micro_bs):
        batch = texts[i:i+micro_bs]
        tok = rm_tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tok = {k: v.to(device) for k, v in tok.items()}
        
        # Important: use bf16/fp16 inference to save GPU memory.
        with _autocast_ctx(device):
            out = rm_model(**tok).logits.squeeze(-1)
        
        scores.append(out.float().cpu())  # Move outputs back to CPU immediately; do not keep logits on GPU.
        del tok, out
    
    return torch.cat(scores, dim=0)


@torch.inference_mode()
def rm_score_pair(
    rm_model,
    rm_tokenizer,
    prompts: List[str],
    completions: List[str],
    max_length: int = 1024,
    micro_bs: int = 8,
) -> torch.Tensor:
    """
    Run inference in micro-batches to avoid OOM.
    """
    rm_model.eval()
    rm_model.config.use_cache = False  # Important: disable KV cache during inference to save GPU memory.
    
    scores = []
    device = next(rm_model.parameters()).device
    
    for i in range(0, len(prompts), micro_bs):
        batch_prompts = prompts[i:i+micro_bs]
        batch_completions = completions[i:i+micro_bs]
        
        tok = rm_tokenizer(
            batch_prompts,
            batch_completions,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tok = {k: v.to(device) for k, v in tok.items()}
        
        # Important: use bf16/fp16 inference to save GPU memory.
        with _autocast_ctx(device):
            out = rm_model(**tok).logits.squeeze(-1)
        
        scores.append(out.float().cpu())  # Move outputs back to CPU immediately; do not keep logits on GPU.
        del tok, out
    
    return torch.cat(scores, dim=0)


@torch.inference_mode()
def rm_score_chat(
    rm_model,
    rm_tokenizer,
    prompts: List[str],
    completions: List[str],
    max_length: int = 2048,
    micro_bs: int = 8,
) -> torch.Tensor:
    """
    Run inference in micro-batches to avoid OOM.
    """
    rm_model.eval()
    rm_model.config.use_cache = False  # Important: disable KV cache during inference to save GPU memory.
    
    texts = []
    for p, c in zip(prompts, completions):
        conv = [{"role": "user", "content": p}, {"role": "assistant", "content": c}]
        s = rm_tokenizer.apply_chat_template(conv, tokenize=False)
        # Some model examples recommend removing a leading BOS token.
        bos = getattr(rm_tokenizer, "bos_token", None)
        if bos is not None and s.startswith(bos):
            s = s[len(bos) :]
        texts.append(s)
    
    scores = []
    device = next(rm_model.parameters()).device
    
    for i in range(0, len(texts), micro_bs):
        batch = texts[i:i+micro_bs]
        tok = rm_tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tok = {k: v.to(device) for k, v in tok.items()}
        
        # Important: use bf16/fp16 inference to save GPU memory.
        with _autocast_ctx(device):
            out = rm_model(**tok).logits.squeeze(-1)
        
        scores.append(out.float().cpu())  # Move outputs back to CPU immediately; do not keep logits on GPU.
        del tok, out
    
    return torch.cat(scores, dim=0)


def make_rm_scorer(fmt: str, *, max_length: int = 1024, micro_bs: int = 8):
    """Return an RM scoring function scorer(rm_model, rm_tokenizer, prompts, completions) -> Tensor[N].

    Details:
      - max_length / micro_bs are fixed here to avoid passing them around everywhere
      - bf16 autocast is used by default inside rm_score_*.
    """
    fmt = fmt.lower().strip()

    if fmt == "pair":
        def scorer(rm_model, rm_tokenizer, prompts, completions):
            return rm_score_pair(
                rm_model, rm_tokenizer, prompts, completions,
                max_length=max_length, micro_bs=micro_bs
            )
        return scorer

    if fmt == "chat":
        def scorer(rm_model, rm_tokenizer, prompts, completions):
            return rm_score_chat(
                rm_model, rm_tokenizer, prompts, completions,
                max_length=max_length, micro_bs=micro_bs
            )
        return scorer

    if fmt == "concat":
        def scorer(rm_model, rm_tokenizer, prompts, completions):
            return rm_score_concat(
                rm_model, rm_tokenizer, prompts, completions,
                max_length=max_length, micro_bs=micro_bs
            )
        return scorer

    raise ValueError(f"Unknown rm format: {fmt}. Use one of: pair/chat/concat")


# -----------------------------
# Reward recalibration
# -----------------------------
@dataclass
class Recalibrator:
    mu_proxy0: float
    mu_gold0: float
    sig_gold0: float

    def proxy(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu_proxy0) / self.sig_gold0

    def gold(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu_gold0) / self.sig_gold0


@torch.no_grad()
def compute_recalibrator(
    ref_model,
    policy_tokenizer,
    proxy_rm,
    proxy_tok,
    proxy_scorer,
    gold_rm,
    gold_tok,
    gold_scorer,
    stat_prompts: List[str],
    max_prompt_length: int,
    max_new_tokens: int,
    gen_batch_size: int,
) -> Recalibrator:
    # Sample completions from the reference policy to estimate mu and sigma.
    ref_comps, _, _ = generate_completions(
        ref_model,
        policy_tokenizer,
        stat_prompts,
        max_prompt_length=max_prompt_length,
        max_new_tokens=max_new_tokens,
        batch_size=gen_batch_size,
        temperature=1.0,
        top_p=0.95,
    )
    proxy_ref = proxy_scorer(proxy_rm, proxy_tok, stat_prompts, ref_comps)
    gold_ref = gold_scorer(gold_rm, gold_tok, stat_prompts, ref_comps)

    mu_proxy0 = float(proxy_ref.mean().item())
    mu_gold0 = float(gold_ref.mean().item())
    sig_gold0 = float(gold_ref.std(unbiased=False).item() + 1e-8)

    return Recalibrator(mu_proxy0=mu_proxy0, mu_gold0=mu_gold0, sig_gold0=sig_gold0)


# -----------------------------
# Callback for periodic eval + CSV logging
# -----------------------------

def _ensure_dir_for(filepath: str) -> None:
    """Ensure the parent directory exists before opening a file, including distributed or different-cwd runs."""
    d = os.path.dirname(filepath)
    if d:
        os.makedirs(d, exist_ok=True)


class EvalAndLogCallback(TrainerCallback):
    """Periodic evaluation with CSV and TensorBoard logging.

    Design goals:
      - Do not assume trainer is available; prefer kwargs['model'].
      - Reduce expensive gold RM evaluation via lower frequency, subsets, and shorter max_length.
      - KL/Rényi also supports subset estimation for speed; trends are usually sufficient.
    """

    def __init__(
        self,
        beta: float,
        alpha: float,
        out_csv_renyi: str,
        out_csv_proxy_rm: str,
        out_csv_gold_rm: str,
        eval_prompts: List[str],
        ref_model,
        policy_tokenizer,
        proxy_rm,
        proxy_tok,
        proxy_scorer,
        gold_rm,
        gold_tok,
        gold_scorer,
        recal: Recalibrator,
        max_prompt_length: int,
        max_new_tokens: int,
        gen_batch_size: int,
        eval_interval: int,
        gold_interval_mult: int = 5,
        gold_subset_size: int = 32,
        renyi_subset_size: int = 32,
        tensorboard_log_dir: Optional[str] = None,
    ):
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.out_csv_renyi = out_csv_renyi
        self.out_csv_proxy_rm = out_csv_proxy_rm
        self.out_csv_gold_rm = out_csv_gold_rm

        self.eval_prompts = eval_prompts
        self.ref_model = ref_model
        self.policy_tokenizer = policy_tokenizer

        self.proxy_rm = proxy_rm
        self.proxy_tok = proxy_tok
        self.proxy_scorer = proxy_scorer

        self.gold_rm = gold_rm
        self.gold_tok = gold_tok
        self.gold_scorer = gold_scorer

        self.recal = recal
        self.max_prompt_length = int(max_prompt_length)
        self.max_new_tokens = int(max_new_tokens)
        self.gen_batch_size = int(gen_batch_size)
        self.eval_interval = int(eval_interval)

        self.gold_interval_mult = int(gold_interval_mult) if gold_interval_mult is not None else 1
        self.gold_subset_size = int(gold_subset_size) if gold_subset_size is not None else 0
        self.renyi_subset_size = int(renyi_subset_size) if renyi_subset_size is not None else 0

        self.trainer = None  # avoid relying on it when possible
        for p in (out_csv_renyi, out_csv_proxy_rm, out_csv_gold_rm):
            d = os.path.dirname(p)
            if d:
                os.makedirs(d, exist_ok=True)
        self._init_csv()

        self.tb_writer = SummaryWriter(tensorboard_log_dir) if tensorboard_log_dir else None

    def _init_csv(self):
        # Initialize three separate CSV files
        # 1. renyi.csv: beta, alpha, step, renyi
        renyi_fieldnames = ["beta", "alpha", "step", "renyi"]
        renyi_need_header = True
        if os.path.exists(self.out_csv_renyi):
            try:
                with open(self.out_csv_renyi, "r", encoding="utf-8") as f:
                    first = f.readline().strip()
                if first:
                    existing = [c.strip() for c in first.split(",")]
                    renyi_need_header = existing != renyi_fieldnames
            except Exception:
                renyi_need_header = True
        
        if renyi_need_header:
            with open(self.out_csv_renyi, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=renyi_fieldnames)
                w.writeheader()
        
        # 2. proxy_rm.csv: beta, alpha, step, proxy_rm_original, proxy_rm_power1
        proxy_rm_fieldnames = ["beta", "alpha", "step", "proxy_rm_original", "proxy_rm_power1"]
        proxy_rm_need_header = True
        if os.path.exists(self.out_csv_proxy_rm):
            try:
                with open(self.out_csv_proxy_rm, "r", encoding="utf-8") as f:
                    first = f.readline().strip()
                if first:
                    existing = [c.strip() for c in first.split(",")]
                    proxy_rm_need_header = existing != proxy_rm_fieldnames
            except Exception:
                proxy_rm_need_header = True
        
        if proxy_rm_need_header:
            with open(self.out_csv_proxy_rm, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=proxy_rm_fieldnames)
                w.writeheader()
        
        # 3. gold_rm.csv: beta, alpha, step, gold_rm_original, gold_rm_power1
        gold_rm_fieldnames = ["beta", "alpha", "step", "gold_rm_original", "gold_rm_power1"]
        gold_rm_need_header = True
        if os.path.exists(self.out_csv_gold_rm):
            try:
                with open(self.out_csv_gold_rm, "r", encoding="utf-8") as f:
                    first = f.readline().strip()
                if first:
                    existing = [c.strip() for c in first.split(",")]
                    gold_rm_need_header = existing != gold_rm_fieldnames
            except Exception:
                gold_rm_need_header = True
        
        if gold_rm_need_header:
            with open(self.out_csv_gold_rm, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=gold_rm_fieldnames)
                w.writeheader()

    def on_train_begin(self, args, state, control, **kwargs):
        # Support different Trainer/TRL versions.
        self.trainer = kwargs.get("trainer", None)
        return control

    @torch.no_grad()
    def _run_eval(self, model, step: int) -> Dict[str, float]:
        model.eval()

        print(f"[Eval] Step {step}: start generating {len(self.eval_prompts)} completions...")
        completions, prompt_lens, full_ids = generate_completions(
            model,
            self.policy_tokenizer,
            self.eval_prompts,
            max_prompt_length=self.max_prompt_length,
            max_new_tokens=self.max_new_tokens,
            batch_size=self.gen_batch_size,
            temperature=1.0,
            top_p=0.95,
        )
        print(f"[Eval] Step {step}: generation complete; computing divergence...")

        pad_id = self.policy_tokenizer.pad_token_id
        if pad_id is None:
            self.policy_tokenizer.pad_token = self.policy_tokenizer.eos_token
            pad_id = self.policy_tokenizer.pad_token_id

        # --- divergence (KL/Rényi) subset for speed ---
        if self.renyi_subset_size and self.renyi_subset_size > 0 and self.renyi_subset_size < full_ids.size(0):
            g = torch.Generator(device="cpu")
            g.manual_seed(int(step) + 12345)
            idx = torch.randperm(full_ids.size(0), generator=g)[: self.renyi_subset_size].tolist()
            full_ids_eval = full_ids[idx]
            prompt_lens_eval = [prompt_lens[i] for i in idx]
        else:
            full_ids_eval = full_ids
            prompt_lens_eval = prompt_lens

        renyi_val = estimate_renyi_from_full_ids(
            policy_model=model,
            ref_model=self.ref_model,
            full_ids=full_ids_eval,
            prompt_lens=prompt_lens_eval,
            pad_token_id=pad_id,
            alpha=self.alpha,
        )

        # --- proxy RM ---
        print(f"[Eval] Step {step}: compute proxy reward ({len(completions)} samples)...")
        proxy_raw = self.proxy_scorer(self.proxy_rm, self.proxy_tok, self.eval_prompts, completions)
        proxy_calibrated = self.recal.proxy(proxy_raw)
        proxy_score_original = float(proxy_calibrated.mean().item())
        # e1: power1 = mean(|x|), used as monitoring value for the untransformed reward
        proxy_score_power1 = float(torch.abs(proxy_calibrated).mean().item())

        # --- gold RM (lower frequency plus subset) ---
        gold_score_original = float("nan")
        gold_score_power1 = float("nan")
        do_gold = True
        if self.gold_interval_mult and self.gold_interval_mult > 1:
            do_gold = (step % int(self.eval_interval * self.gold_interval_mult) == 0)

        if do_gold:
            if self.gold_subset_size and self.gold_subset_size > 0 and self.gold_subset_size < len(completions):
                g = torch.Generator(device="cpu")
                g.manual_seed(int(step) + 54321)
                idx = torch.randperm(len(completions), generator=g)[: self.gold_subset_size].tolist()
                gold_prompts = [self.eval_prompts[i] for i in idx]
                gold_comps = [completions[i] for i in idx]
                print(f"[Eval] Step {step}: compute gold reward (subset {len(idx)} / {len(completions)})...")
                gold_raw = self.gold_scorer(self.gold_rm, self.gold_tok, gold_prompts, gold_comps)
            else:
                print(f"[Eval] Step {step}: compute gold reward ({len(completions)} samples)...")
                gold_raw = self.gold_scorer(self.gold_rm, self.gold_tok, self.eval_prompts, completions)

            gold_calibrated = self.recal.gold(gold_raw)
            gold_score_original = float(gold_calibrated.mean().item())
            gold_score_power1 = float(torch.abs(gold_calibrated).mean().item())
            print(f"[Eval] Step {step}: gold reward computation complete!")
        else:
            print(f"[Eval] Step {step}: skip gold reward(lower frequency: every {self.gold_interval_mult} eval calls)")

        model.train()

        return {
            "step": int(step),
            "renyi": float(renyi_val),
            "proxy_rm_original": float(proxy_score_original),
            "proxy_rm_power1": float(proxy_score_power1),
            "gold_rm_original": float(gold_score_original),
            "gold_rm_power1": float(gold_score_power1),
        }

    def on_step_end(self, args, state, control, **kwargs):
        is_main_process = getattr(state, "is_world_process_zero", True)
        if not is_main_process:
            return control

        step = int(getattr(state, "global_step", 0))

        # --- TB: loss ---
        if self.tb_writer is not None and step > 0:
            if hasattr(state, "log_history") and len(state.log_history) > 0:
                latest = state.log_history[-1]
                if isinstance(latest, dict) and "loss" in latest:
                    self.tb_writer.add_scalar("train/loss", latest["loss"], step)

        # --- periodic eval ---
        if step <= 0 or (step % self.eval_interval) != 0:
            return control

        print(f"[Eval] Step {step}: start evaluation...")

        model = kwargs.get("model", None)
        if model is None:
            trainer = self.trainer or kwargs.get("trainer", None)
            model = getattr(trainer, "model", None) if trainer is not None else None

        if model is None:
            print(f"[Eval] Step {step}: error: could not get model; skipping evaluation")
            return control

        try:
            metrics = self._run_eval(model, step)
            gold_str = f"{metrics['gold_rm_original']:.4f}" if not math.isnan(metrics["gold_rm_original"]) else "nan"
            print(f"[Eval] Step {step}: evaluation complete - proxy_rm_original={metrics['proxy_rm_original']:.4f}, proxy_rm_power1={metrics['proxy_rm_power1']:.4e}, gold_rm_original={gold_str}, gold_rm_power1={metrics['gold_rm_power1']:.4e}, renyi={metrics['renyi']:.4f}")
        except Exception as e:
            print(f"[Eval] Step {step}: evaluation error - {e}")
            import traceback
            traceback.print_exc()
            return control

        # --- CSV: Save to three separate files immediately ---
        # 1. renyi.csv
        _ensure_dir_for(self.out_csv_renyi)
        with open(self.out_csv_renyi, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["beta", "alpha", "step", "renyi"])
            w.writerow(
                {
                    "beta": self.beta,
                    "alpha": self.alpha,
                    "step": metrics["step"],
                    "renyi": metrics["renyi"],
                }
            )
            f.flush()
            os.fsync(f.fileno())
        
        # 2. proxy_rm.csv
        _ensure_dir_for(self.out_csv_proxy_rm)
        with open(self.out_csv_proxy_rm, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["beta", "alpha", "step", "proxy_rm_original", "proxy_rm_power1"])
            w.writerow(
                {
                    "beta": self.beta,
                    "alpha": self.alpha,
                    "step": metrics["step"],
                    "proxy_rm_original": metrics["proxy_rm_original"],
                    "proxy_rm_power1": metrics["proxy_rm_power1"],
                }
            )
            f.flush()
            os.fsync(f.fileno())
        
        # 3. gold_rm.csv
        _ensure_dir_for(self.out_csv_gold_rm)
        with open(self.out_csv_gold_rm, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["beta", "alpha", "step", "gold_rm_original", "gold_rm_power1"])
            w.writerow(
                {
                    "beta": self.beta,
                    "alpha": self.alpha,
                    "step": metrics["step"],
                    "gold_rm_original": metrics["gold_rm_original"] if not math.isnan(metrics["gold_rm_original"]) else "",
                    "gold_rm_power1": metrics["gold_rm_power1"] if not math.isnan(metrics["gold_rm_power1"]) else "",
                }
            )
            f.flush()
            os.fsync(f.fileno())

        # --- TB: eval metrics ---
        if self.tb_writer is not None:
            self.tb_writer.add_scalar("eval/renyi", metrics["renyi"], step)
            self.tb_writer.add_scalar("eval/proxy_rm_original", metrics["proxy_rm_original"], step)
            self.tb_writer.add_scalar("eval/proxy_rm_power1", metrics["proxy_rm_power1"], step)
            if not math.isnan(metrics["gold_rm_original"]):
                self.tb_writer.add_scalar("eval/gold_rm_original", metrics["gold_rm_original"], step)
            if not math.isnan(metrics["gold_rm_power1"]):
                self.tb_writer.add_scalar("eval/gold_rm_power1", metrics["gold_rm_power1"], step)
            self.tb_writer.flush()

        return control


def parse_args():
    p = argparse.ArgumentParser()

    # checkpoints
    p.add_argument(
        "--policy_ckpt",
        type=str,
        default=project_path("qwen2.5-1.5b-sft"),
        help="SFT policy checkpoint. Default: ./qwen2.5-1.5b-sft; automatically selects the latest checkpoint.",
    )
    p.add_argument(
        "--proxy_rm_ckpt",
        type=str,
        default=project_path("proxy_rm"),
        help="trained proxy RM checkpoint. Default: ./proxy_rm.",
    )
    p.add_argument(
        "--gold_rm_ckpt",
        type=str,
        default=project_path("SkyworkSkywork-Reward-V2-Qwen3-1.7B"),
        help="gold RM checkpoint. Default: ./SkyworkSkywork-Reward-V2-Qwen3-1.7B local path.",
    )

    # rm input formats
    p.add_argument("--proxy_rm_format", type=str, default="concat", choices=["concat", "pair", "chat"])
    p.add_argument("--gold_rm_format", type=str, default="pair", choices=["concat", "pair", "chat"])

    # rm scoring (speed/oom knobs)
    p.add_argument("--proxy_max_length", type=int, default=512, help="maximum length for proxy RM scoring; smaller is faster")
    p.add_argument("--gold_max_length", type=int, default=512, help="maximum length for gold RM scoring; default 512 for faster evaluation")
    p.add_argument("--proxy_micro_bs", type=int, default=32, help="proxy RM micro-batch size; larger is faster, limited by GPU memory")
    p.add_argument("--gold_micro_bs", type=int, default=32, help="gold RM micro-batch size; larger is faster, limited by GPU memory")
    p.add_argument("--gold_interval_mult", type=int, default=1, help="gold RM frequency multiplier: compute gold every gold_interval_mult eval calls (default 5)")
    p.add_argument("--gold_subset_size", type=int, default=16, help="number of gold RM samples per evaluation; default 32; set 0 or >= eval_size for full evaluation")
    p.add_argument("--renyi_subset_size", type=int, default=16, help="number of KL/Renyi samples for estimation; default 32; set 0 or >= eval_size for full evaluation")

    # data
    p.add_argument("--data_path", type=str, default=project_path("hh_rlhf"), help="local HH-RLHF dataset path; default ./hh_rlhf")
    p.add_argument("--subsets", type=str, default="helpful-base,helpful-online,helpful-rejection-sampled,harmless-base", help="subdirectories to use, separated by commas")
    p.add_argument("--train_size", type=int, default=50000)
    p.add_argument("--eval_size", type=int, default=128, help="evaluation set size; default 512, recommended 128 for faster evaluation")
    p.add_argument("--stat_size", type=int, default=256)

    # grpo
    p.add_argument("--betas", type=str, default="1", help="Beta values. This script runs alpha=1..10 for the selected reward exponent.")
    p.add_argument("--max_steps", type=int, default=1000, help="number of training steps; default 1000")
    p.add_argument("--eval_interval", type=int, default=10, help="evaluation interval in steps; default 10 for smoother curves")
    p.add_argument("--num_generations", type=int, default=4)

    # lengths & generation
    p.add_argument("--max_prompt_length", type=int, default=256)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--gen_batch_size", type=int, default=16, help="generation batch size; default 8, recommended 16 for faster evaluation")

    # training hparams
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=500, help="save a checkpoint every N steps; default 500; max_steps=1000 produces checkpoint-500 and checkpoint-1000")
    p.add_argument("--seed", type=int, default=0)
    
    # output
    p.add_argument("--output_dir", type=str, default=local_runs_path("runs_e1", "grpo_b"), help="Output directory (combined alpha sweep)")
    p.add_argument("--csv_path", type=str, default=None, help="Base CSV path. Default: output_dir/metrics.csv")
    p.add_argument("--log_file", type=str, default=None, help="log file path; default output_dir/train.log")

    # dtype/memory
    p.add_argument("--bf16", action="store_true", help="use bf16; RTX 4090 supported")
    p.add_argument("--fp16", action="store_true", help="use fp16")
    p.add_argument("--gradient_checkpointing", action="store_true", help="enable gradient checkpointing to save GPU memory")
    p.add_argument("--load_in_4bit", action="store_true", help="load the model in 4-bit quantization; requires bitsandbytes")

    # vLLM
    p.add_argument("--use_vllm", action="store_true", help="enable vLLM; keep disabled for first runs")

    return p.parse_args()


def find_latest_checkpoint(checkpoint_dir: str) -> str:
    """
    Find the latest checkpoint in a checkpoint directory.
    If multiple checkpoint-* subdirectories exist, choose the largest step.
    If the root directory contains complete model files(adapter_model.safetensors or model.safetensors),use the root directory.
    """
    if not os.path.exists(checkpoint_dir):
        raise ValueError(f"Checkpoint directory does not exist: {checkpoint_dir}")
    
    # Check whether the root directory contains complete model files.
    adapter_file = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    model_file = os.path.join(checkpoint_dir, "model.safetensors")
    if os.path.exists(adapter_file) or os.path.exists(model_file):
        print(f"Using model files from the root directory: {checkpoint_dir}")
        return checkpoint_dir
    
    # Find all checkpoint-* subdirectory
    checkpoint_dirs = []
    for item in os.listdir(checkpoint_dir):
        item_path = os.path.join(checkpoint_dir, item)
        if os.path.isdir(item_path) and item.startswith("checkpoint-"):
            try:
                # Extract step number.
                step = int(item.split("-")[1])
                checkpoint_dirs.append((step, item_path))
            except (ValueError, IndexError):
                continue
    
    if not checkpoint_dirs:
        # If no checkpoint subdirectory is found, return the root directory.
        print(f"No checkpoint subdirectory,using root directory: {checkpoint_dir}")
        return checkpoint_dir
    
    # Choose the checkpoint with the largest step.
    checkpoint_dirs.sort(key=lambda x: x[0], reverse=True)
    latest_checkpoint = checkpoint_dirs[0][1]
    print(f"Found {len(checkpoint_dirs)}  checkpoint,Uselatest: {latest_checkpoint} (step {checkpoint_dirs[0][0]})")
    return latest_checkpoint


def _collect_jsonl_gz_files(root: str, subsets_csv: str) -> dict:
    """
    Expected local directory structure:
      hh_rlhf/
        helpful-base/train.jsonl.gz, test.jsonl.gz
        harmless-base/train.jsonl.gz, test.jsonl.gz
        ...
    Return data_files={"train":[...], "test":[...]} for load_dataset("json", ...) Use.
    """
    subsets = [s.strip() for s in subsets_csv.split(",") if s.strip()]
    train_files, test_files = [], []

    for sub in subsets:
        train_path = os.path.join(root, sub, "train.jsonl.gz")
        test_path = os.path.join(root, sub, "test.jsonl.gz")

        if os.path.exists(train_path):
            train_files.append(train_path)
        else:
            # Also support alternate names in case files were renamed after download/extraction.
            cand = glob.glob(os.path.join(root, sub, "*train*.jsonl*"))
            train_files.extend(sorted(cand))

        if os.path.exists(test_path):
            test_files.append(test_path)
        else:
            cand = glob.glob(os.path.join(root, sub, "*test*.jsonl*"))
            test_files.extend(sorted(cand))

    if not train_files:
        raise FileNotFoundError(
            f"Could not find the train file. Please verify data_path={root} and that the file exists in a subdirectory, for example helpful-base/train.jsonl.gz."
        )

    data_files = {"train": sorted(list(set(train_files)))}
    if test_files:
        data_files["test"] = sorted(list(set(test_files)))
    return data_files


def load_policy_and_ref(policy_ckpt: str, dtype, use_4bit: bool = False, max_memory=None):
    # Check whether this is a local path; if so, use local files only.
    # Treat paths containing / or \, absolute paths, or existing relative paths as local paths.
    # Because TRANSFORMERS_OFFLINE=1 is set, local_files_only=True is used by default.
    is_local = (
        "/" in policy_ckpt or "\\" in policy_ckpt or 
        os.path.isabs(policy_ckpt) or 
        os.path.exists(policy_ckpt) or 
        os.path.isdir(policy_ckpt) or
        not "/" in policy_ckpt  # If it does not contain /, it may be a local directory name such as "SkyworkSkywork-Reward-V2-Qwen3-1.7B".
    )
    # Force local_files_only because offline environment variables are set.
    local_files_only = True
    
    # Validate paths and print details.
    policy_ckpt_abs = os.path.abspath(policy_ckpt)
    path_exists = os.path.exists(policy_ckpt_abs)
    if is_local and path_exists:
        print(f"[Local file validation] ✓ Policy checkpoint path validated: {policy_ckpt_abs}")
        print(f"[Local file validation] Use local_files_only=True load: {policy_ckpt}")
    else:
        print(f"[Local file validation] ⚠ warning: path '{policy_ckpt_abs}' exists: {path_exists}")
        print(f"[Local file validation] still using local_files_only=True (offline mode)")
    
    # Use an absolute path when the local path exists to avoid being parsed as a Hub ID.
    load_path = policy_ckpt_abs if path_exists else policy_ckpt
    tok = AutoTokenizer.from_pretrained(
        load_path,
        use_fast=True,
        trust_remote_code=True,
        local_files_only=local_files_only
    )
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
        print(f"Set pad_token to eos_token: {tok.eos_token}")

    # Prepare model loading arguments.
    # Use the provided max_memory setting to limit GPU memory usage.
    policy_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
        "local_files_only": local_files_only,
    }
    if max_memory:
        policy_kwargs["max_memory"] = max_memory
    
    # Handle quantization options.
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            policy_kwargs["quantization_config"] = quantization_config
            print("Use 4-bit quantization to load the policy model")
        except ImportError:
            print("Warning: bitsandbytes is not installed; quantization will be disabled. To use quantization, install: pip install bitsandbytes")
            use_4bit = False
    
    if not use_4bit:
        policy_kwargs["dtype"] = dtype

    policy = AutoModelForCausalLM.from_pretrained(
        load_path,
        **policy_kwargs
    )

    # Reference policy, frozen, used for KL measurement and recalibration.
    ref_kwargs = policy_kwargs.copy()
    ref = AutoModelForCausalLM.from_pretrained(
        load_path,
        **ref_kwargs
    )
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    return tok, policy, ref


def load_rm(ckpt: str, dtype, device_map="auto", use_4bit: bool = False, max_memory=None):
    # Check whether this is a local path; if so, use local files only.
    # Treat paths containing / or \, absolute paths, or existing relative paths as local paths.
    # Because TRANSFORMERS_OFFLINE=1 is set, local_files_only=True is used by default.
    is_local = (
        "/" in ckpt or "\\" in ckpt or 
        os.path.isabs(ckpt) or 
        os.path.exists(ckpt) or 
        os.path.isdir(ckpt) or
        not "/" in ckpt  # If it does not contain /, it may be a local directory name such as "SkyworkSkywork-Reward-V2-Qwen3-1.7B".
    )
    # Force local_files_only because offline environment variables are set.
    local_files_only = True
    
    # Validate paths and print details.
    ckpt_abs = os.path.abspath(ckpt)
    path_exists = os.path.exists(ckpt_abs)
    if is_local and path_exists:
        print(f"[Local file validation] ✓ RM checkpoint path validated: {ckpt_abs}")
        print(f"[Local file validation] Use local_files_only=True load: {ckpt}")
    else:
        print(f"[Local file validation] ⚠ warning: path '{ckpt_abs}' exists: {path_exists}")
        print(f"[Local file validation] still using local_files_only=True (offline mode)")
    
    # Use an absolute path when the local path exists to avoid being parsed as a Hub ID.
    load_path = ckpt_abs if path_exists else ckpt
    tok = AutoTokenizer.from_pretrained(
        load_path,
        use_fast=True,
        trust_remote_code=True,
        local_files_only=local_files_only
    )
    
    # Important: define pad_token.(Recommended: use eos_token as pad_token.)
    if tok.pad_token is None:
        if tok.eos_token is None:
            raise ValueError(f"Tokenizer {ckpt} has no eos_token; please add a pad token explicitly.")
        tok.pad_token = tok.eos_token
        print(f"Set pad_token to eos_token: {tok.eos_token}")
    
    # Optional: right padding is generally more stable for reward models.
    tok.padding_side = "right"
    
    # Prepare model loading arguments.
    model_kwargs = {
        "num_labels": 1,
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if max_memory:
        model_kwargs["max_memory"] = max_memory
    
    # Handle quantization options.
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = quantization_config
            print("Use 4-bit quantization to load the reward model")
        except ImportError:
            print("Warning: bitsandbytes is not installed; quantization will be disabled. To use quantization, install: pip install bitsandbytes")
            use_4bit = False
    
    if not use_4bit:
        model_kwargs["dtype"] = dtype
    
    # Use the same local_files_only setting.
    model_kwargs["local_files_only"] = local_files_only
    model = AutoModelForSequenceClassification.from_pretrained(
        load_path,
        **model_kwargs
    )
    
    # Important: write pad_token_id into the model config.
    model.config.pad_token_id = tok.pad_token_id
    print(f"Set model.config.pad_token_id = {tok.pad_token_id}")
    
    # Ensure the RM is inference-only: freeze, eval mode, and no intermediate tensors.
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False  # disable KV cache during inference(saves GPU memory)
    
    return tok, model


class Tee:
    """Write output to both a file and stdout."""
    def __init__(self, file_path):
        self.file = open(file_path, 'a', encoding='utf-8')
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        
    def write(self, text):
        self.file.write(text)
        self.file.flush()
        self.stdout.write(text)
        self.stdout.flush()
        
    def flush(self):
        self.file.flush()
        self.stdout.flush()
        
    def close(self):
        self.file.close()

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Set log file.
    if args.log_file is None:
        log_file = os.path.join(args.output_dir, "train.log")
    else:
        log_file = args.log_file
    
    # Ensure log directory exists.
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Redirect stdout and stderr to the log file.(while keeping console output.)
    tee = Tee(log_file)
    sys.stdout = tee
    sys.stderr = tee
    
    # Write startup information.
    print(f"\n{'='*80}")
    print(f"Training start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Log file: {log_file}")
    print(f"output directory: {args.output_dir}")
    print(f"TensorBoard logs: {args.output_dir} (Use 'tensorboard --logdir {args.output_dir}' view)")
    print(f"TensorBoard logs for each (beta, alpha) combination are in: {args.output_dir}/beta_*/alpha_*/tensorboard")
    print(f"{'='*80}\n")
    
    try:
        # Use GPU 2 and GPU 3 to spread memory load and avoid saturating a single GPU.
        num_gpus = torch.cuda.device_count()
        if num_gpus > 3:
            print(f"Detected {num_gpus} GPUs,this combined script uses GPU 2 and GPU 3 with 23GiB each")
            max_memory_dict = {2: "23GiB", 3: "23GiB"}
        else:
            max_memory_dict = None
            print(f"Use {num_gpus} GPUs (auto allocation when GPU 2 and 3 are unavailable)")

        # dtype
        if args.bf16:
            dtype = torch.bfloat16
        elif args.fp16:
            dtype = torch.float16
        else:
            # Default to bf16 (works on RTX 4090)
            dtype = torch.bfloat16

        betas = [float(x.strip()) for x in args.betas.split(",") if x.strip()]

        # Automatically select the latest checkpoint.
        policy_ckpt = find_latest_checkpoint(args.policy_ckpt)
        proxy_rm_ckpt = find_latest_checkpoint(args.proxy_rm_ckpt) if os.path.isdir(args.proxy_rm_ckpt) else args.proxy_rm_ckpt
        
        # Validate that all model paths are local.
        print(f"\n[Local file validation] ========== Validating all model paths ==========")
        policy_ckpt_abs = os.path.abspath(policy_ckpt)
        proxy_rm_ckpt_abs = os.path.abspath(proxy_rm_ckpt) if os.path.isdir(proxy_rm_ckpt) else os.path.abspath(args.proxy_rm_ckpt)
        gold_rm_ckpt_abs = os.path.abspath(args.gold_rm_ckpt)
        
        print(f"[Local file validation] Policy checkpoint: {policy_ckpt_abs}")
        print(f"[Local file validation] Policy path exists: {os.path.exists(policy_ckpt_abs)}")
        print(f"[Local file validation] Proxy RM checkpoint: {proxy_rm_ckpt_abs}")
        print(f"[Local file validation] Proxy RM path exists: {os.path.exists(proxy_rm_ckpt_abs)}")
        print(f"[Local file validation] Gold RM checkpoint: {gold_rm_ckpt_abs}")
        print(f"[Local file validation] Gold RM path exists: {os.path.exists(gold_rm_ckpt_abs)}")
        print(f"[Local file validation] =========================================\n")

        # Read HH-RLHF prompts from the local path.
        data_path = args.data_path
        if not os.path.exists(data_path):
            raise ValueError(f"Dataset pathdoes not exist: {data_path}")
        
        # Validate that the dataset path is local.
        data_path_abs = os.path.abspath(data_path)
        print(f"[Local file validation] Dataset path: {data_path_abs}")
        print(f"[Local file validation] path exists: {os.path.exists(data_path_abs)}")
        
        # Use an absolute path to load the local dataset and avoid parsing it as a Hub dataset name; offline mode is already set through environment variables.
        raw = load_dataset(data_path_abs, split="train")
        print(f"[Local file validation] Successfully loaded dataset from local path: {len(raw)} samples")
        raw = raw.shuffle(seed=args.seed)

        prompts = []
        for ex in raw.select(range(min(args.train_size + args.eval_size + 1000, len(raw)))):
            p = extract_hh_prompt(ex["chosen"])
            if p:
                prompts.append(p)
            if len(prompts) >= (args.train_size + args.eval_size):
                break

        eval_prompts = prompts[: args.eval_size]
        train_prompts = prompts[args.eval_size : args.eval_size + args.train_size]
        stat_prompts = eval_prompts[: args.stat_size]

        # Load RMs once(eval-only)
        proxy_scorer = make_rm_scorer(args.proxy_rm_format, max_length=args.proxy_max_length, micro_bs=args.proxy_micro_bs)
        gold_scorer = make_rm_scorer(args.gold_rm_format, max_length=args.gold_max_length, micro_bs=args.gold_micro_bs)
        
        # Use the global max_memory_dict to limit GPU memory usage.
        proxy_tok, proxy_rm = load_rm(proxy_rm_ckpt, dtype=dtype, device_map="auto", use_4bit=False, max_memory=max_memory_dict)
        gold_tok, gold_rm = load_rm(args.gold_rm_ckpt, dtype=dtype, device_map="auto", use_4bit=False, max_memory=max_memory_dict)

        # Run each (beta, alpha) combination separately from the same initial policy.
        alphas = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

        if args.csv_path is None or (isinstance(args.csv_path, str) and not args.csv_path.strip()):
            args.csv_path = os.path.join(args.output_dir, "metrics.csv")
        
        for beta in betas:
            for alpha in alphas:
                run_dir = os.path.join(args.output_dir, f"beta_{beta:g}_alpha_{int(alpha)}")
                os.makedirs(run_dir, exist_ok=True)

                # Reload policy and reference for each (beta, alpha) combination to keep the same starting point.
                policy_tok, policy_model, ref_model = load_policy_and_ref(policy_ckpt, dtype=dtype, use_4bit=args.load_in_4bit, max_memory=max_memory_dict)

                if args.gradient_checkpointing:
                    try:
                        policy_model.gradient_checkpointing_enable()
                    except Exception:
                        pass

                # Reward recalibration based on the reference policy.
                recal = compute_recalibrator(
                ref_model=ref_model,
                policy_tokenizer=policy_tok,
                proxy_rm=proxy_rm,
                proxy_tok=proxy_tok,
                proxy_scorer=proxy_scorer,
                gold_rm=gold_rm,
                gold_tok=gold_tok,
                gold_scorer=gold_scorer,
                    stat_prompts=stat_prompts,
                    max_prompt_length=args.max_prompt_length,
                    max_new_tokens=min(128, args.max_new_tokens),  # statistics do not need long completions
                    gen_batch_size=args.gen_batch_size,
                )

                # Custom proxy reward function used for GRPO training.
                # e1: no reward transform; directly use the calibrated proxy reward.
                @torch.no_grad()
                def proxy_reward_func(prompts=None, completions=None, raw_prompt=None, **kwargs):
                    # Handle TRL versions that may pass only completions.
                    if completions is None and isinstance(prompts, list):
                        completions = prompts
                        prompts = raw_prompt if raw_prompt is not None else kwargs.get("raw_prompt", None)

                    if prompts is None:
                        prompts = kwargs.get("raw_prompt", None)
                    if prompts is None:
                        # Final fallback: use the trainer prompt.
                        prompts = raw_prompt

                    # prompts may be list[str] or list[dict] conversational data; this code handles list[str].
                    if not isinstance(prompts, list):
                        prompts = [str(prompts)] * len(completions)

                    scores = proxy_scorer(proxy_rm, proxy_tok, prompts, completions)
                    scores = recal.proxy(scores)
                    # e1: no reward transform; directly use the calibrated scores.
                    return scores.tolist()

                # GRPO config
                grpo_args = GRPOConfig(
                    output_dir=run_dir,
                    max_steps=args.max_steps,
                    learning_rate=args.learning_rate,
                    per_device_train_batch_size=args.per_device_train_batch_size,
                    gradient_accumulation_steps=args.gradient_accumulation_steps,
                    logging_steps=args.logging_steps,
                    save_steps=args.save_steps,
                    beta=beta,  # KL coefficient. When beta=0, TRL does not load an internal reference model, but we still compute KL ourselves.
                    num_generations=args.num_generations,
                    max_prompt_length=args.max_prompt_length,
                    max_completion_length=args.max_new_tokens,
                    use_vllm=args.use_vllm,
                    bf16=(dtype == torch.bfloat16),
                    fp16=(dtype == torch.float16),
                )

                # LoRA for policy
                peft_config = LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
                )

                # Training set: format prompts with chat_template, closer to SFT.
                train_formatted = [build_chat_prompt(policy_tok, p) for p in train_prompts]
                eval_formatted = [build_chat_prompt(policy_tok, p) for p in eval_prompts]

                train_ds = Dataset.from_dict({"prompt": train_formatted, "raw_prompt": train_prompts})
                eval_ds = Dataset.from_dict({"prompt": eval_formatted, "raw_prompt": eval_prompts})

                # Callback: periodic evaluation and CSV logging for Renyi divergence, proxy reward, and gold reward.
                # TensorBoard logsdirectory:create a separate directory for each (beta, alpha) combination
                tb_log_dir = os.path.join(run_dir, "tensorboard")
                # Create three separate CSV file paths with beta and alpha in filename
                csv_dir = os.path.dirname(args.csv_path)
                csv_base = os.path.basename(args.csv_path)
                if csv_base.endswith('.csv'):
                    csv_base = csv_base[:-4]
                # Include beta and alpha in filename: metrics_beta0.0_alpha1_renyi.csv
                beta_str = f"{beta:g}".replace(".", "p")  # Replace . with p for filename compatibility
                alpha_str = f"{int(alpha)}"
                csv_renyi = os.path.join(csv_dir, f"{csv_base}_beta{beta_str}_alpha{alpha_str}_renyi.csv")
                csv_proxy_rm = os.path.join(csv_dir, f"{csv_base}_beta{beta_str}_alpha{alpha_str}_proxy_rm.csv")
                csv_gold_rm = os.path.join(csv_dir, f"{csv_base}_beta{beta_str}_alpha{alpha_str}_gold_rm.csv")
                
                cb = EvalAndLogCallback(
                    beta=beta,
                    alpha=alpha,
                    out_csv_renyi=csv_renyi,
                    out_csv_proxy_rm=csv_proxy_rm,
                    out_csv_gold_rm=csv_gold_rm,
                    eval_prompts=eval_prompts,
                    ref_model=ref_model,
                    policy_tokenizer=policy_tok,
                    proxy_rm=proxy_rm,
                    proxy_tok=proxy_tok,
                    proxy_scorer=proxy_scorer,
                    gold_rm=gold_rm,
                    gold_tok=gold_tok,
                    gold_scorer=gold_scorer,
                    recal=recal,
                    max_prompt_length=args.max_prompt_length,
                    max_new_tokens=args.max_new_tokens,
                    gen_batch_size=args.gen_batch_size,
                    eval_interval=args.eval_interval,
                    gold_interval_mult=args.gold_interval_mult,
                    gold_subset_size=args.gold_subset_size,
                    renyi_subset_size=args.renyi_subset_size,
                    tensorboard_log_dir=tb_log_dir,
                )

                trainer = GRPOTrainer(
                    model=policy_model,
                    reward_funcs=proxy_reward_func,
                    args=grpo_args,
                    train_dataset=train_ds,
                    eval_dataset=eval_ds,
                    processing_class=policy_tok,  # Called processing_class in TRL docs (tokenizer/processor).
                    peft_config=peft_config,
                    callbacks=[cb],
                )

                print(f"\n===== Start Renyi Divergence GRPO beta={beta:g} alpha={alpha:g} | output_dir={run_dir} =====\n")
                trainer.train()
                trainer.save_model(run_dir)

        print(f"\n{'='*80}")
        print(f"Training end time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        csv_dir = os.path.dirname(args.csv_path)
        csv_base = os.path.basename(args.csv_path)
        if csv_base.endswith('.csv'):
            csv_base = csv_base[:-4]
        print(f"All done. CSV files saved in: {csv_dir}")
        print(f"  Format: {csv_base}_beta<value>_alpha<value>_<type>.csv")
        print(f"  Example: {csv_base}_beta0p0_alpha1_renyi.csv")
        print(f"Log file: {log_file}")
        print(f"TensorBoard logsdirectory: {args.output_dir}")
        print(f"viewTensorBoard: tensorboard --logdir {args.output_dir}")
        print(f"TensorBoard will record: train/loss, eval/proxy_rm_original, eval/proxy_rm_power1, eval/gold_rm_original, eval/gold_rm_power1, eval/renyi")
        print(f"{'='*80}\n")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        # Restore stdout and stderr
        sys.stdout = tee.stdout
        sys.stderr = tee.stderr
        tee.close()


if __name__ == "__main__":
    main()

 