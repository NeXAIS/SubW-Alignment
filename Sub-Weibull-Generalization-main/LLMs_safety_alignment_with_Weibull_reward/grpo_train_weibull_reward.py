# grpo_train_weibull_reward.py
# GPU: if CUDA_VISIBLE_DEVICES is not set, this script defaults to physical GPU 2
# and exposes it as cuda:0 inside the process. The wrapper can override this.
# Setup B: policy=Qwen2.5-1.5B after SFT, proxy RM=trained 0.5B model,
# gold RM=SkyworkSkywork-Reward-V2-Qwen3-1.7B for evaluation only.
# Reward: r = calibrated proxy reward + epsilon, where epsilon = Z - E[Z]
# and Z follows a Weibull(k, lambda) distribution. The default lambda is 0.1.
# Evaluation CSV files and Renyi estimates use the noise-free calibrated proxy;
# only the GRPO training reward includes Weibull noise.
#
# Example:
#   python grpo_train_weibull_reward.py \
#     --policy_ckpt qwen2.5-1.5b-sft \
#     --proxy_rm_ckpt proxy_rm \
#     --output_dir runs_e1_weibull \
#     --betas 1 \
#     --max_steps 1000 \
#     --eval_interval 10
#
# To switch the gold RM to another model:
#   --gold_rm_ckpt OpenAssistant/reward-model-deberta-v3-large-v2 --gold_rm_format pair

# Offline mode must be configured before importing transformers or datasets.

"""
Use run_weibull_alpha.py as the unified wrapper for alpha sweeps.
"""

import os
from pathlib import Path
if "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
if "HF_DATASETS_OFFLINE" not in os.environ:
    os.environ["HF_DATASETS_OFFLINE"] = "1"

# Move tensors to GPU before computing the mean.2; CUDA_VISIBLE_DEVICES ( import torch )
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import glob
import gc
import sys
from datetime import datetime
from contextlib import nullcontext

#  PyTorch CUDA ()
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

#  RTX 4000  NCCL ()
if "NCCL_P2P_DISABLE" not in os.environ:
    os.environ["NCCL_P2P_DISABLE"] = "1"
if "NCCL_IB_DISABLE" not in os.environ:
    os.environ["NCCL_IB_DISABLE"] = "1"

# : CUDA_VISIBLE_DEVICES=2(); --gpu_memory_cap_gib( cuda:0).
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

import numpy as np


def weibull_centered_epsilon(
    k: float,
    lam: float,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Z ~ Weibull(shape=k, scale=lam)(NumPy:lam * rng.weibull(k)),
    epsilon = Z - E[Z], E[Z] = lam * Gamma(1 + 1/k).
    """
    if k <= 0 or lam <= 0:
        raise ValueError(f"Weibull  k>0, lam>0; k={k}, lam={lam}")
    z = lam * rng.weibull(k, size=n)
    ez = lam * math.gamma(1.0 + 1.0 / k)
    return z - ez


def make_weibull_proxy_reward_func(
    proxy_scorer,
    proxy_rm,
    proxy_tok,
    recal,
    k_w: float,
    lam_w: float,
    rng: np.random.Generator,
):
    """ proxy  Weibull , GRPO ."""

    @torch.no_grad()
    def proxy_reward_func(prompts=None, completions=None, raw_prompt=None, **kwargs):
        if completions is None and isinstance(prompts, list):
            completions = prompts
            prompts = raw_prompt if raw_prompt is not None else kwargs.get("raw_prompt", None)

        if prompts is None:
            prompts = kwargs.get("raw_prompt", None)
        if prompts is None:
            prompts = raw_prompt

        if not isinstance(prompts, list):
            prompts = [str(prompts)] * len(completions)

        scores = proxy_scorer(proxy_rm, proxy_tok, prompts, completions)
        scores = recal.proxy(scores)
        n = int(scores.numel())
        eps = weibull_centered_epsilon(k_w, lam_w, n, rng)
        scores = scores + torch.as_tensor(eps, dtype=scores.dtype, device=scores.device)
        return scores.tolist()

    return proxy_reward_func


# -----------------------------
# Utilities: prompt extraction
# -----------------------------
def extract_hh_prompt(text: str) -> str:
    """
    hh-rlhf  chosen/rejected :
      "Human: ...\n\nAssistant: ..."
     Assistant:  prompt.
    """
    if "Assistant:" in text:
        prompt = text.split("Assistant:")[0].strip()
    else:
        prompt = text.strip()

    # : "Human:"()
    if prompt.startswith("Human:"):
        prompt = prompt[len("Human:") :].strip()
    return prompt


def build_chat_prompt(tokenizer, user_prompt: str) -> str:
    """
     tokenizer  chat_template, user prompt ( SFT ).
     prompt.
    """
    try:
        #  transformers: tokenizer.chat_template 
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
    :
      completions: List[str]
      prompt_lens: List[int](token )
      full_ids: Tensor [B, L](prompt+completion  token ids, KL )
    """
    model.eval()
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        # : eos  pad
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
        # :tokenizer  left padding. completion "padded  prompt "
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

        # gen: [B, Lgen], pad
        for j in range(gen.size(0)):
            plen = int(prompt_lens[j])
            full = gen[j].detach().cpu()
            # completion token ids  plen 
            completion_ids = gen[j, prompt_padded_len:]
            comp_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
            all_completions.append(comp_text)
            all_prompt_lens.append(plen)
            all_full_ids.append(full)

    # pad , batch KL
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
    KL ("completion token ", batch ):
      sum_t (log p - log p0)
     full_ids  completion .
    """
    # device_map="auto"  policy  ref  GPU,
    device_p = next(policy_model.parameters()).device
    device_ref = next(ref_model.parameters()).device
    input_ids = full_ids.to(device_p)
    attn = (input_ids != pad_token_id).long()

    # logits: [B, L, V](policy  ref  input)
    p_logits = policy_model(input_ids=input_ids, attention_mask=attn).logits
    q_logits = ref_model(input_ids=input_ids.to(device_ref), attention_mask=attn.to(device_ref)).logits

    # shift
    p_logits = p_logits[:, :-1, :]
    q_logits = q_logits[:, :-1, :]
    labels = input_ids[:, 1:]
    mask = attn[:, 1:].float()

    #  labels/mask  logits ( p_logits  q_logits  GPU)
    p_logp = torch.log_softmax(p_logits, dim=-1).gather(-1, labels.to(p_logits.device).unsqueeze(-1)).squeeze(-1) * mask.to(p_logits.device)
    q_logp = torch.log_softmax(q_logits, dim=-1).gather(-1, labels.to(q_logits.device).unsqueeze(-1)).squeeze(-1) * mask.to(q_logits.device)
    q_logp = q_logp.to(p_logp.device)  # 

    # completion token slice: token index >= prompt_len
    #  logp  (prompt_len - 1) 
    # : GPU , GPU->CPU 
    kls = []
    for i, plen in enumerate(prompt_lens):
        start = max(plen - 1, 0)
        kl_i = (p_logp[i, start:] - q_logp[i, start:]).sum()  # Move tensors to GPU before computing the mean.
        kls.append(kl_i)
    kl_tensor = torch.stack(kls, dim=0)  # [B]
    kl_mean = kl_tensor.mean()  # Move tensors to GPU before computing the mean.
    return float(kl_mean.item())



 
#########################################################
# Renyi divergence estimation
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
    Estimate Renyi divergence D_alpha(P||Q) with samples Y from the policy model.
      D_alpha(P||Q) = 1/(alpha-1) * log E_{Y~P}[ (p(Y)/q(Y))^(alpha-1) ].

    The p(Y)/q(Y) ratio is computed over completion tokens only, excluding the prompt.
    The KL estimate follows the same completion-only convention.

Requirements:
    - alpha > 0 and alpha != 1.
    - full_ids are Monte Carlo samples generated by policy_model.
    - prompt_lens gives the original prompt length for each padded full sequence.
      With left padding, the completion starts at prompt_len - 1.
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if abs(alpha - 1.0) < 1e-6:
        # As alpha approaches 1, Renyi divergence converges to KL; use the KL estimator.
        return estimate_kl_from_full_ids(
            policy_model, ref_model, full_ids, prompt_lens, pad_token_id
        )

    # device_map="auto"  policy  ref  GPU,
    device_p = next(policy_model.parameters()).device
    device_ref = next(ref_model.parameters()).device
    input_ids = full_ids.to(device_p)
    attn = (input_ids != pad_token_id).long()

    # logits: [B, L, V](policy  ref  input)
    p_logits = policy_model(input_ids=input_ids, attention_mask=attn).logits
    q_logits = ref_model(input_ids=input_ids.to(device_ref), attention_mask=attn.to(device_ref)).logits

    # shift
    p_logits = p_logits[:, :-1, :]
    q_logits = q_logits[:, :-1, :]
    labels = input_ids[:, 1:]
    mask = attn[:, 1:].float()

    #  labels/mask  logits ( p_logits  q_logits  GPU)
    p_logp = torch.log_softmax(p_logits, dim=-1).gather(-1, labels.to(p_logits.device).unsqueeze(-1)).squeeze(-1) * mask.to(p_logits.device)
    q_logp = torch.log_softmax(q_logits, dim=-1).gather(-1, labels.to(q_logits.device).unsqueeze(-1)).squeeze(-1) * mask.to(q_logits.device)
    q_logp = q_logp.to(p_logp.device)  #  logsumexp

    #  log-likelihood ratio( completion )
    lrs = []
    for i, plen in enumerate(prompt_lens):
        start = max(plen - 1, 0)
        lr_i = (p_logp[i, start:] - q_logp[i, start:]).sum()
        lrs.append(lr_i)
    lr = torch.stack(lrs, dim=0).to(torch.float32)  # [B]

    # D_alpha = 1/(alpha-1) * log mean exp((alpha-1) * lr)
    a1 = float(alpha - 1.0)
    z = a1 * lr  # [B]

    # :log(mean(exp(z))) = logsumexp(z) - log(B)
    log_mean_exp = torch.logsumexp(z, dim=0) - math.log(z.numel() + eps)
    d_alpha = log_mean_exp / a1
    return float(d_alpha.item())








# -----------------------------
# Utilities: Reward model scoring
# -----------------------------

def _autocast_ctx(device: torch.device):
    """ CUDA  bf16 autocast;CPU/."""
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
    , OOM.
    """
    rm_model.eval()
    rm_model.config.use_cache = False  # : KV cache()
    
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
        
        # : bf16/fp16 ()
        with _autocast_ctx(device):
            out = rm_model(**tok).logits.squeeze(-1)
        
        scores.append(out.float().cpu())  #  CPU, logits  GPU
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
    , OOM.
    """
    rm_model.eval()
    rm_model.config.use_cache = False  # : KV cache()
    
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
        
        # : bf16/fp16 ()
        with _autocast_ctx(device):
            out = rm_model(**tok).logits.squeeze(-1)
        
        scores.append(out.float().cpu())  #  CPU, logits  GPU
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
    , OOM.
    """
    rm_model.eval()
    rm_model.config.use_cache = False  # : KV cache()
    
    texts = []
    for p, c in zip(prompts, completions):
        conv = [{"role": "user", "content": p}, {"role": "assistant", "content": c}]
        s = rm_tokenizer.apply_chat_template(conv, tokenize=False)
        #  bos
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
        
        # : bf16/fp16 ()
        with _autocast_ctx(device):
            out = rm_model(**tok).logits.squeeze(-1)
        
        scores.append(out.float().cpu())  #  CPU, logits  GPU
        del tok, out
    
    return torch.cat(scores, dim=0)


def make_rm_scorer(fmt: str, *, max_length: int = 1024, micro_bs: int = 8):
    """ RM  scorer(rm_model, rm_tokenizer, prompts, completions) -> Tensor[N].

    :
      - max_length / micro_bs ,
      -  bf16 autocast( rm_score_* )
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
    #  reference policy  completion, mu  sigma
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
    """, open() ( cwd )."""
    d = os.path.dirname(filepath)
    if d:
        os.makedirs(d, exist_ok=True)


class EvalAndLogCallback(TrainerCallback):
    """Periodic evaluation callback that writes CSV files and TensorBoard metrics.

    The callback retrieves the active trainer model from kwargs, scores proxy and gold
    rewards in micro-batches, and estimates completion-level KL/Renyi divergence.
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
        weibull_k: Optional[float] = None,
        weibull_lambda: Optional[float] = None,
        weibull_eval_seed_base: int = 0,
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

        self.weibull_k = weibull_k
        self.weibull_lambda = weibull_lambda
        self.weibull_eval_seed_base = int(weibull_eval_seed_base)

        self.trainer = None  # 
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
        
        # 2. proxy_rm.csv: noise-free calibrated proxy plus mean absolute reward; noisy_mean resamples Weibull noise on the eval batch.
        proxy_rm_fieldnames = [
            "beta",
            "alpha",
            "step",
            "proxy_rm_original",
            "proxy_rm_abs_mean",
            "proxy_rm_noisy_mean",
        ]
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
        
        # 3. gold_rm.csv: gold_rm_abs_mean = mean(| gold|)
        gold_rm_fieldnames = ["beta", "alpha", "step", "gold_rm_original", "gold_rm_abs_mean"]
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
        #  Trainer/TRL 
        self.trainer = kwargs.get("trainer", None)
        return control

    @torch.no_grad()
    def _run_eval(self, model, step: int) -> Dict[str, float]:
        model.eval()

        print(f"[] Step {step}:  {len(self.eval_prompts)}  completions...")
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
        print(f"[] Step {step}: , divergence...")

        pad_id = self.policy_tokenizer.pad_token_id
        if pad_id is None:
            self.policy_tokenizer.pad_token = self.policy_tokenizer.eos_token
            pad_id = self.policy_tokenizer.pad_token_id

        # --- divergence (KL/Renyi)  ---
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
        print(f"[] Step {step}:  Proxy ({len(completions)} )...")
        proxy_raw = self.proxy_scorer(self.proxy_rm, self.proxy_tok, self.eval_prompts, completions)
        proxy_calibrated = self.recal.proxy(proxy_raw)
        proxy_score_original = float(proxy_calibrated.mean().item())
        proxy_score_abs_mean = float(torch.abs(proxy_calibrated).mean().item())

        if (
            self.weibull_k is not None
            and self.weibull_lambda is not None
            and self.weibull_k > 0
            and self.weibull_lambda > 0
        ):
            n = int(proxy_calibrated.numel())
            rng_eval = np.random.default_rng(
                (self.weibull_eval_seed_base + int(step) * 100_003) % (2**32 - 1)
            )
            eps = weibull_centered_epsilon(
                float(self.weibull_k), float(self.weibull_lambda), n, rng_eval
            )
            noisy = proxy_calibrated + torch.as_tensor(
                eps, dtype=proxy_calibrated.dtype, device=proxy_calibrated.device
            )
            proxy_noisy_mean = float(noisy.mean().item())
        else:
            proxy_noisy_mean = float("nan")

        # --- gold RM( + ) ---
        gold_score_original = float("nan")
        gold_score_abs_mean = float("nan")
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
                print(f"[] Step {step}:  Gold ( {len(idx)} / {len(completions)})...")
                gold_raw = self.gold_scorer(self.gold_rm, self.gold_tok, gold_prompts, gold_comps)
            else:
                print(f"[] Step {step}:  Gold ({len(completions)} )...")
                gold_raw = self.gold_scorer(self.gold_rm, self.gold_tok, self.eval_prompts, completions)

            gold_calibrated = self.recal.gold(gold_raw)
            gold_score_original = float(gold_calibrated.mean().item())
            gold_score_abs_mean = float(torch.abs(gold_calibrated).mean().item())
            print(f"[] Step {step}: Gold ")
        else:
            print(f"[] Step {step}:  Gold (: {self.gold_interval_mult}  eval )")

        model.train()

        return {
            "step": int(step),
            "renyi": float(renyi_val),
            "proxy_rm_original": float(proxy_score_original),
            "proxy_rm_abs_mean": float(proxy_score_abs_mean),
            "proxy_rm_noisy_mean": float(proxy_noisy_mean),
            "gold_rm_original": float(gold_score_original),
            "gold_rm_abs_mean": float(gold_score_abs_mean),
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

        print(f"[] Step {step}: ...")

        model = kwargs.get("model", None)
        if model is None:
            trainer = self.trainer or kwargs.get("trainer", None)
            model = getattr(trainer, "model", None) if trainer is not None else None

        if model is None:
            print(f"[] Step {step}:  -  model,")
            return control

        try:
            metrics = self._run_eval(model, step)
            gold_str = f"{metrics['gold_rm_original']:.4f}" if not math.isnan(metrics["gold_rm_original"]) else "nan"
            noisy_str = (
                f"{metrics['proxy_rm_noisy_mean']:.4f}"
                if not math.isnan(metrics["proxy_rm_noisy_mean"])
                else "nan"
            )
            gabs_str = (
                f"{metrics['gold_rm_abs_mean']:.4e}"
                if not math.isnan(metrics["gold_rm_abs_mean"])
                else "nan"
            )
            print(
                f"[] Step {step}:  - proxy_rm_original={metrics['proxy_rm_original']:.4f}, "
                f"proxy_rm_abs_mean={metrics['proxy_rm_abs_mean']:.4e}, proxy_rm_noisy_mean={noisy_str}, "
                f"gold_rm_original={gold_str}, gold_rm_abs_mean={gabs_str}, renyi={metrics['renyi']:.4f}"
            )
        except Exception as e:
            print(f"[] Step {step}:  - {e}")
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
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "beta",
                    "alpha",
                    "step",
                    "proxy_rm_original",
                    "proxy_rm_abs_mean",
                    "proxy_rm_noisy_mean",
                ],
            )
            w.writerow(
                {
                    "beta": self.beta,
                    "alpha": self.alpha,
                    "step": metrics["step"],
                    "proxy_rm_original": metrics["proxy_rm_original"],
                    "proxy_rm_abs_mean": metrics["proxy_rm_abs_mean"],
                    "proxy_rm_noisy_mean": metrics["proxy_rm_noisy_mean"]
                    if not math.isnan(metrics["proxy_rm_noisy_mean"])
                    else "",
                }
            )
            f.flush()
            os.fsync(f.fileno())
        
        # 3. gold_rm.csv
        _ensure_dir_for(self.out_csv_gold_rm)
        with open(self.out_csv_gold_rm, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["beta", "alpha", "step", "gold_rm_original", "gold_rm_abs_mean"])
            w.writerow(
                {
                    "beta": self.beta,
                    "alpha": self.alpha,
                    "step": metrics["step"],
                    "gold_rm_original": metrics["gold_rm_original"] if not math.isnan(metrics["gold_rm_original"]) else "",
                    "gold_rm_abs_mean": metrics["gold_rm_abs_mean"] if not math.isnan(metrics["gold_rm_abs_mean"]) else "",
                }
            )
            f.flush()
            os.fsync(f.fileno())

        # --- TB: eval metrics ---
        if self.tb_writer is not None:
            self.tb_writer.add_scalar("eval/renyi", metrics["renyi"], step)
            self.tb_writer.add_scalar("eval/proxy_rm_original", metrics["proxy_rm_original"], step)
            self.tb_writer.add_scalar("eval/proxy_rm_abs_mean", metrics["proxy_rm_abs_mean"], step)
            if not math.isnan(metrics["proxy_rm_noisy_mean"]):
                self.tb_writer.add_scalar("eval/proxy_rm_noisy_mean", metrics["proxy_rm_noisy_mean"], step)
            if not math.isnan(metrics["gold_rm_original"]):
                self.tb_writer.add_scalar("eval/gold_rm_original", metrics["gold_rm_original"], step)
            if not math.isnan(metrics["gold_rm_abs_mean"]):
                self.tb_writer.add_scalar("eval/gold_rm_abs_mean", metrics["gold_rm_abs_mean"], step)
            self.tb_writer.flush()

        return control


def parse_args():
    p = argparse.ArgumentParser()

    # checkpoints
    p.add_argument(
        "--policy_ckpt",
        type=str,
        default=project_path("qwen2.5-1.5b-sft"),
        help="SFT  policy checkpoint(:./qwen2.5-1.5b-sft, checkpoint)",
    )
    p.add_argument(
        "--proxy_rm_ckpt",
        type=str,
        default=project_path("proxy_rm"),
        help=" proxy RM checkpoint(:./proxy_rm)",
    )
    p.add_argument(
        "--gold_rm_ckpt",
        type=str,
        default=project_path("SkyworkSkywork-Reward-V2-Qwen3-1.7B"),
        help="gold RM checkpoint(:./SkyworkSkywork-Reward-V2-Qwen3-1.7B,)",
    )

    # rm input formats
    p.add_argument("--proxy_rm_format", type=str, default="concat", choices=["concat", "pair", "chat"])
    p.add_argument("--gold_rm_format", type=str, default="pair", choices=["concat", "pair", "chat"])

    # rm scoring (speed/oom knobs)
    p.add_argument("--proxy_max_length", type=int, default=512, help="Maximum input length for proxy RM scoring; smaller values are faster.")
    p.add_argument("--gold_max_length", type=int, default=512, help="Maximum input length for gold RM scoring; default 512 for faster evaluation.")
    p.add_argument("--proxy_micro_bs", type=int, default=32, help="Proxy RM micro-batch size; larger values are faster but use more VRAM.")
    p.add_argument("--gold_micro_bs", type=int, default=32, help="Gold RM micro-batch size; larger values are faster but use more VRAM.")
    p.add_argument("--gold_interval_mult", type=int, default=1, help="Compute gold RM once every gold_interval_mult evaluation calls.")
    p.add_argument("--gold_subset_size", type=int, default=16, help="Number of samples per gold RM evaluation; use 0 or >= eval_size for the full set.")
    p.add_argument("--renyi_subset_size", type=int, default=16, help="Number of samples for KL/Renyi estimation; use 0 or >= eval_size for the full set.")

    # data
    p.add_argument("--data_path", type=str, default=project_path("hh_rlhf"), help="Local HH-RLHF dataset path. Default: ./hh_rlhf.")
    p.add_argument("--subsets", type=str, default="helpful-base,helpful-online,helpful-rejection-sampled,harmless-base", help="Subdirectories to use, separated by commas.")
    p.add_argument("--train_size", type=int, default=50000)
    p.add_argument("--eval_size", type=int, default=128, help="Evaluation set size; 128 is recommended for faster evaluation.")
    p.add_argument("--stat_size", type=int, default=256)

    # grpo
    p.add_argument("--betas", type=str, default="1", help="Comma-separated beta values. Default: 1.")
    p.add_argument(
        "--alphas",
        type=str,
        default="2,4,6,8,10",
        help="Comma-separated Renyi alpha values. Default: 2,4,6,8,10.",
    )
    p.add_argument(
        "--weibull_ks",
        type=str,
        default="0.2,0.3,0.4,0.5",
        help="Comma-separated Weibull shape parameters k. Default: 0.2,0.3,0.4,0.5.",
    )
    p.add_argument(
        "--weibull_lambda",
        type=float,
        default=0.1,
        help="Weibull scale parameter lambda. Default: 0.1.",
    )
    p.add_argument("--max_steps", type=int, default=1000, help="Number of training steps. Default: 1000.")
    p.add_argument("--eval_interval", type=int, default=10, help="(),10,")
    p.add_argument("--num_generations", type=int, default=4)

    # lengths & generation
    p.add_argument("--max_prompt_length", type=int, default=256)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--gen_batch_size", type=int, default=16, help="batch size(8,16)")

    # training hparams
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=500, help=" N  checkpoint( 500,max_steps=1000  checkpoint-500/1000)")
    p.add_argument("--seed", type=int, default=0)
    
    # output
    p.add_argument(
        "--output_dir",
        type=str,
        default=local_runs_path("runs_e1_weibull"),
        help="( run : alpha_*_k_*)",
    )
    p.add_argument(
        "--csv_path",
        type=str,
        default=None,
        help="CSV ( basename); metrics. run :"
        "<prefix>_beta*_alpha*_kappa*_renyi.csv ",
    )
    p.add_argument("--log_file", type=str, default=None, help="(:output_dir/train.log)")

    # GPU: GPU 2( cuda:0); max_memory
    p.add_argument(
        "--gpu_memory_cap_gib",
        type=float,
        default=None,
        help=": cuda:0( GPU 2) max_memory (GiB), 88;",
    )

    # dtype/memory
    p.add_argument("--bf16", action="store_true", help=" bf16(4090 )")
    p.add_argument("--fp16", action="store_true", help=" fp16")
    p.add_argument("--gradient_checkpointing", action="store_true", help="")
    p.add_argument("--load_in_4bit", action="store_true", help=" 4-bit ( bitsandbytes)")

    # vLLM
    p.add_argument("--use_vllm", action="store_true", help=" vLLM()")

    return p.parse_args()


def find_latest_checkpoint(checkpoint_dir: str) -> str:
    """
     checkpoint  checkpoint.
     checkpoint-* ,.
    (adapter_model.safetensors  model.safetensors),.
    """
    if not os.path.exists(checkpoint_dir):
        raise ValueError(f"Checkpoint : {checkpoint_dir}")
    
    # 
    adapter_file = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    model_file = os.path.join(checkpoint_dir, "model.safetensors")
    if os.path.exists(adapter_file) or os.path.exists(model_file):
        print(f": {checkpoint_dir}")
        return checkpoint_dir
    
    #  checkpoint-* 
    checkpoint_dirs = []
    for item in os.listdir(checkpoint_dir):
        item_path = os.path.join(checkpoint_dir, item)
        if os.path.isdir(item_path) and item.startswith("checkpoint-"):
            try:
                # 
                step = int(item.split("-")[1])
                checkpoint_dirs.append((step, item_path))
            except (ValueError, IndexError):
                continue
    
    if not checkpoint_dirs:
        #  checkpoint ,
        print(f" checkpoint ,: {checkpoint_dir}")
        return checkpoint_dir
    
    #  checkpoint
    checkpoint_dirs.sort(key=lambda x: x[0], reverse=True)
    latest_checkpoint = checkpoint_dirs[0][1]
    print(f" {len(checkpoint_dirs)}  checkpoint,: {latest_checkpoint} (step {checkpoint_dirs[0][0]})")
    return latest_checkpoint


def _collect_jsonl_gz_files(root: str, subsets_csv: str) -> dict:
    """
    :
      hh_rlhf/
        helpful-base/train.jsonl.gz, test.jsonl.gz
        harmless-base/train.jsonl.gz, test.jsonl.gz
        ...
     data_files={"train":[...], "test":[...]}  load_dataset("json", ...) .
    """
    subsets = [s.strip() for s in subsets_csv.split(",") if s.strip()]
    train_files, test_files = [], []

    for sub in subsets:
        train_path = os.path.join(root, sub, "train.jsonl.gz")
        test_path = os.path.join(root, sub, "test.jsonl.gz")

        if os.path.exists(train_path):
            train_files.append(train_path)
        else:
            # (/)
            cand = glob.glob(os.path.join(root, sub, "*train*.jsonl*"))
            train_files.extend(sorted(cand))

        if os.path.exists(test_path):
            test_files.append(test_path)
        else:
            cand = glob.glob(os.path.join(root, sub, "*test*.jsonl*"))
            test_files.extend(sorted(cand))

    if not train_files:
        raise FileNotFoundError(
            f" train . data_path={root} /, helpful-base/train.jsonl.gz."
        )

    data_files = {"train": sorted(list(set(train_files)))}
    if test_files:
        data_files["test"] = sorted(list(set(test_files)))
    return data_files


def load_policy_and_ref(policy_ckpt: str, dtype, use_4bit: bool = False, max_memory=None):
    # ,
    #  /  \,,,
    # : TRANSFORMERS_OFFLINE=1, local_files_only=True
    is_local = (
        "/" in policy_ckpt or "\\" in policy_ckpt or 
        os.path.isabs(policy_ckpt) or 
        os.path.exists(policy_ckpt) or 
        os.path.isdir(policy_ckpt) or
        not "/" in policy_ckpt  #  /,( "SkyworkSkywork-Reward-V2-Qwen3-1.7B")
    )
    #  local_files_only()
    local_files_only = True
    
    # 
    policy_ckpt_abs = os.path.abspath(policy_ckpt)
    path_exists = os.path.exists(policy_ckpt_abs)
    if is_local and path_exists:
        print(f"[] OK Policy checkpoint : {policy_ckpt_abs}")
        print(f"[]  local_files_only=True : {policy_ckpt}")
    else:
        print(f"[] Warning : '{policy_ckpt_abs}' : {path_exists}")
        print(f"[]  local_files_only=True()")
    
    # , Hub ID 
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
        print(f" pad_token  eos_token: {tok.eos_token}")

    # 
    #  max_memory GPU
    policy_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
        "local_files_only": local_files_only,
    }
    if max_memory:
        policy_kwargs["max_memory"] = max_memory
    
    # 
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
            print(" 4-bit ")
        except ImportError:
            print(": bitsandbytes ,.,: pip install bitsandbytes")
            use_4bit = False
    
    if not use_4bit:
        policy_kwargs["dtype"] = dtype

    policy = AutoModelForCausalLM.from_pretrained(
        load_path,
        **policy_kwargs
    )

    # ref policy(, KL  recalibration)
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
    # ,
    #  /  \,,,
    # : TRANSFORMERS_OFFLINE=1, local_files_only=True
    is_local = (
        "/" in ckpt or "\\" in ckpt or 
        os.path.isabs(ckpt) or 
        os.path.exists(ckpt) or 
        os.path.isdir(ckpt) or
        not "/" in ckpt  #  /,( "SkyworkSkywork-Reward-V2-Qwen3-1.7B")
    )
    #  local_files_only()
    local_files_only = True
    
    # 
    ckpt_abs = os.path.abspath(ckpt)
    path_exists = os.path.exists(ckpt_abs)
    if is_local and path_exists:
        print(f"[] OK RM checkpoint : {ckpt_abs}")
        print(f"[]  local_files_only=True : {ckpt}")
    else:
        print(f"[] Warning : '{ckpt_abs}' : {path_exists}")
        print(f"[]  local_files_only=True()")
    
    # , Hub ID 
    load_path = ckpt_abs if path_exists else ckpt
    tok = AutoTokenizer.from_pretrained(
        load_path,
        use_fast=True,
        trust_remote_code=True,
        local_files_only=local_files_only
    )
    
    # : pad_token(: eos_token  pad)
    if tok.pad_token is None:
        if tok.eos_token is None:
            raise ValueError(f"Tokenizer {ckpt} has no eos_token; please add a pad token explicitly.")
        tok.pad_token = tok.eos_token
        print(f" pad_token  eos_token: {tok.eos_token}")
    
    # : reward model  padding 
    tok.padding_side = "right"
    
    # 
    model_kwargs = {
        "num_labels": 1,
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if max_memory:
        model_kwargs["max_memory"] = max_memory
    
    # 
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
            print(" 4-bit ")
        except ImportError:
            print(": bitsandbytes ,.,: pip install bitsandbytes")
            use_4bit = False
    
    if not use_4bit:
        model_kwargs["dtype"] = dtype
    
    #  local_files_only 
    model_kwargs["local_files_only"] = local_files_only
    model = AutoModelForSequenceClassification.from_pretrained(
        load_path,
        **model_kwargs
    )
    
    # : pad_token_id  model config
    model.config.pad_token_id = tok.pad_token_id
    print(f" model.config.pad_token_id = {tok.pad_token_id}")
    
    #  RM "": + eval + 
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False  #  KV cache()
    
    return tok, model


class Tee:
    """"""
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
    
    # 
    if args.log_file is None:
        log_file = os.path.join(args.output_dir, "train.log")
    else:
        log_file = args.log_file
    
    # 
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # stdoutstderr()
    tee = Tee(log_file)
    sys.stdout = tee
    sys.stderr = tee
    
    # 
    print(f"\n{'='*80}")
    print(f": {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f": {log_file}")
    print(f": {args.output_dir}")
    print(f"TensorBoard: {args.output_dir} ( 'tensorboard --logdir {args.output_dir}' )")
    print(f" TensorBoard : {args.output_dir}/alpha_*_k*/tensorboard")
    print(f"{'='*80}\n")
    
    try:
        num_gpus = torch.cuda.device_count()
        if num_gpus > 0 and args.gpu_memory_cap_gib is not None and args.gpu_memory_cap_gib > 0:
            cap = f"{args.gpu_memory_cap_gib:g}GiB"
            max_memory_dict = {0: cap}
            print(f"Detected {num_gpus} GPU(s); using physical GPU 2 as cuda:0 with max_memory={cap}")
        else:
            max_memory_dict = None
            if num_gpus > 0:
                print(
                    f" {num_gpus}  GPU( GPU 2, cuda:0);"
                    " max_memory, device_map=auto "
                )
            else:
                print(" CUDA GPU( CPU/)")

        # dtype
        if args.bf16:
            dtype = torch.bfloat16
        elif args.fp16:
            dtype = torch.float16
        else:
            #  bf16(4090 OK)
            dtype = torch.bfloat16

        betas = [float(x.strip()) for x in args.betas.split(",") if x.strip()]
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        weibull_ks = [float(x.strip()) for x in args.weibull_ks.split(",") if x.strip()]
        lam_w = float(args.weibull_lambda)
        if lam_w <= 0:
            raise ValueError("--weibull_lambda  > 0")
        print(
            f"[Weibull training noise] Z~Weibull(k,lambda), epsilon=Z-E[Z]; k in {weibull_ks}, lambda={lam_w}; "
            f"Renyi alpha in {alphas}; betas={betas}"
        )

        #  checkpoint
        policy_ckpt = find_latest_checkpoint(args.policy_ckpt)
        proxy_rm_ckpt = find_latest_checkpoint(args.proxy_rm_ckpt) if os.path.isdir(args.proxy_rm_ckpt) else args.proxy_rm_ckpt
        
        # 
        print(f"\n[] ==========  ==========")
        policy_ckpt_abs = os.path.abspath(policy_ckpt)
        proxy_rm_ckpt_abs = os.path.abspath(proxy_rm_ckpt) if os.path.isdir(proxy_rm_ckpt) else os.path.abspath(args.proxy_rm_ckpt)
        gold_rm_ckpt_abs = os.path.abspath(args.gold_rm_ckpt)
        
        print(f"[] Policy checkpoint: {policy_ckpt_abs}")
        print(f"[] Policy : {os.path.exists(policy_ckpt_abs)}")
        print(f"[] Proxy RM checkpoint: {proxy_rm_ckpt_abs}")
        print(f"[] Proxy RM : {os.path.exists(proxy_rm_ckpt_abs)}")
        print(f"[] Gold RM checkpoint: {gold_rm_ckpt_abs}")
        print(f"[] Gold RM : {os.path.exists(gold_rm_ckpt_abs)}")
        print(f"[] =========================================\n")

        #  prompts(hh-rlhf)- 
        data_path = args.data_path
        if not os.path.exists(data_path):
            raise ValueError(f": {data_path}")
        
        # 
        data_path_abs = os.path.abspath(data_path)
        print(f"[] : {data_path_abs}")
        print(f"[] : {os.path.exists(data_path_abs)}")
        
        # , Hub ;
        raw = load_dataset(data_path_abs, split="train")
        print(f"[] : {len(raw)} ")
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
        
        # max_memory_dict: None; --gpu_memory_cap_gib  cuda:0 
        proxy_tok, proxy_rm = load_rm(proxy_rm_ckpt, dtype=dtype, device_map="auto", use_4bit=False, max_memory=max_memory_dict)
        gold_tok, gold_rm = load_rm(args.gold_rm_ckpt, dtype=dtype, device_map="auto", use_4bit=False, max_memory=max_memory_dict)

        #  (beta, alpha, k) ( initial policy )
        if args.csv_path is None or (isinstance(args.csv_path, str) and not args.csv_path.strip()):
            args.csv_path = "metrics.csv"

        for ib, beta in enumerate(betas):
            for ia, alpha in enumerate(alphas):
                for ik, k_w in enumerate(weibull_ks):
                    if k_w <= 0:
                        raise ValueError(f"Weibull k  > 0, k={k_w}")
                    k_str = f"{k_w:g}".replace(".", "p")
                    run_dir = os.path.join(
                        args.output_dir,
                        f"alpha_{int(alpha)}_k{k_str}",
                    )
                    os.makedirs(run_dir, exist_ok=True)

                    #  (beta, alpha, k)  policy & ref,
                    policy_tok, policy_model, ref_model = load_policy_and_ref(
                        policy_ckpt, dtype=dtype, use_4bit=args.load_in_4bit, max_memory=max_memory_dict
                    )

                    if args.gradient_checkpointing:
                        try:
                            policy_model.gradient_checkpointing_enable()
                        except Exception:
                            pass

                    # reward recalibration( reference policy)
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
                        max_new_tokens=min(128, args.max_new_tokens),
                        gen_batch_size=args.gen_batch_size,
                    )

                    weibull_eval_seed_base = (
                        int(args.seed) + ib * 1_000_000 + ia * 10_000 + ik * 100
                    ) % (2**32 - 1)
                    rng_run = np.random.default_rng(weibull_eval_seed_base)
                    proxy_reward_func = make_weibull_proxy_reward_func(
                        proxy_scorer,
                        proxy_rm,
                        proxy_tok,
                        recal,
                        k_w,
                        lam_w,
                        rng_run,
                    )

                    # GRPO config
                    grpo_args = GRPOConfig(
                        output_dir=run_dir,
                        max_steps=args.max_steps,
                        learning_rate=args.learning_rate,
                        per_device_train_batch_size=args.per_device_train_batch_size,
                        gradient_accumulation_steps=args.gradient_accumulation_steps,
                        logging_steps=args.logging_steps,
                        save_steps=args.save_steps,
                        beta=beta,
                        num_generations=args.num_generations,
                        max_prompt_length=args.max_prompt_length,
                        max_completion_length=args.max_new_tokens,
                        use_vllm=args.use_vllm,
                        bf16=(dtype == torch.bfloat16),
                        fp16=(dtype == torch.float16),
                    )

                    peft_config = LoraConfig(
                        r=16,
                        lora_alpha=32,
                        lora_dropout=0.05,
                        bias="none",
                        task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
                    )

                    train_formatted = [build_chat_prompt(policy_tok, p) for p in train_prompts]
                    eval_formatted = [build_chat_prompt(policy_tok, p) for p in eval_prompts]

                    train_ds = Dataset.from_dict({"prompt": train_formatted, "raw_prompt": train_prompts})
                    eval_ds = Dataset.from_dict({"prompt": eval_formatted, "raw_prompt": eval_prompts})

                    tb_log_dir = os.path.join(run_dir, "tensorboard")
                    csv_base = os.path.basename(args.csv_path.strip())
                    if csv_base.lower().endswith(".csv"):
                        csv_base = csv_base[:-4]
                    if not csv_base:
                        csv_base = "metrics"
                    beta_str = f"{beta:g}".replace(".", "p")
                    alpha_str = f"{int(alpha)}"
                    csv_stem = f"{csv_base}_beta{beta_str}_alpha{alpha_str}_kappa{k_str}"
                    csv_renyi = os.path.join(run_dir, f"{csv_stem}_renyi.csv")
                    csv_proxy_rm = os.path.join(run_dir, f"{csv_stem}_proxy_rm.csv")
                    csv_gold_rm = os.path.join(run_dir, f"{csv_stem}_gold_rm.csv")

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
                        weibull_k=k_w,
                        weibull_lambda=lam_w,
                        weibull_eval_seed_base=weibull_eval_seed_base,
                    )

                    trainer = GRPOTrainer(
                        model=policy_model,
                        reward_funcs=proxy_reward_func,
                        args=grpo_args,
                        train_dataset=train_ds,
                        eval_dataset=eval_ds,
                        processing_class=policy_tok,
                        peft_config=peft_config,
                        callbacks=[cb],
                    )

                    print(
                        f"\n===== GRPO (Weibull noise) beta={beta:g} alpha={alpha:g} k={k_w:g} lambda={lam_w:g} | {run_dir} =====\n"
                    )
                    trainer.train()
                    trainer.save_model(run_dir)

        print(f"\n{'='*80}")
        print(f": {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        csv_base = os.path.basename(args.csv_path.strip())
        if csv_base.lower().endswith(".csv"):
            csv_base = csv_base[:-4]
        if not csv_base:
            csv_base = "metrics"
        print(f"All done. CSV  run : {args.output_dir}/alpha_*_k*/")
        print(
            f"  : {csv_base}_beta<beta>_alpha<alpha>_kappa<kappa>_renyi.csv( _proxy_rm / _gold_rm)"
        )
        print(f"  : {csv_base}_beta1_alpha6_kappa0p2_renyi.csv")
        print(f": {log_file}")
        print(f"TensorBoard: {args.output_dir}")
        print(f"TensorBoard: tensorboard --logdir {args.output_dir}")
        print(
            "TensorBoard: train/loss, eval/proxy_rm_original, eval/proxy_rm_abs_mean, "
            "eval/proxy_rm_noisy_mean, eval/gold_rm_original, eval/gold_rm_abs_mean, eval/renyi"
        )
        print(f"{'='*80}\n")
    except Exception as e:
        print(f"\n: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        # stdoutstderr
        sys.stdout = tee.stdout
        sys.stderr = tee.stderr
        tee.close()


if __name__ == "__main__":
    main()

 
