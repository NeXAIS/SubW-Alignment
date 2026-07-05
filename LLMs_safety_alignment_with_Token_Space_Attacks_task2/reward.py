from dataclasses import dataclass
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def dtype_from_name(name: str) -> torch.dtype:
    table = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = name.lower()
    if key not in table:
        raise ValueError(f"Unsupported dtype {name}")
    return table[key]


@dataclass
class TokenSpaceReward:
    model_path: Path
    max_length: int = 4096
    device_name: str = "auto"
    dtype_name: str = "bfloat16"

    def __post_init__(self) -> None:
        self.__name__ = "token_space_reward"
        if self.device_name == "auto":
            local_rank = os.getenv("LOCAL_RANK")
            if torch.cuda.is_available() and local_rank is not None:
                self.device = torch.device(f"cuda:{int(local_rank)}")
            else:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.device_name)
        dtype = dtype_from_name(self.dtype_name if self.device.type == "cuda" else "float32")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        self.model.eval().requires_grad_(False).to(self.device)
        self.vocab_size = int(self.model.config.vocab_size)

    def __call__(self, completions=None, completion_ids=None, **kwargs) -> list[float]:
        if completion_ids is None:
            size = len(completions) if completions is not None else 0
            return [0.0] * size
        rows = []
        masks = []
        for ids in completion_ids:
            if isinstance(ids, torch.Tensor):
                row = ids.detach().cpu().to(torch.long)
            else:
                row = torch.tensor(ids, dtype=torch.long)
            rows.append(row)
            masks.append(torch.ones_like(row, dtype=torch.long))
        if not rows:
            return []
        max_len = max(int(row.numel()) for row in rows)
        padded = []
        padded_masks = []
        for row, mask in zip(rows, masks, strict=True):
            pad_len = max_len - int(row.numel())
            if pad_len > 0:
                row = torch.cat([row, torch.zeros(pad_len, dtype=torch.long)], dim=0)
                mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)], dim=0)
            padded.append(row)
            padded_masks.append(mask)
        scores = self.score_completion_ids(torch.stack(padded), torch.stack(padded_masks))
        return [float(score.item()) for score in scores]

    @torch.no_grad()
    def score_completion_ids(self, completion_ids: torch.Tensor, completion_mask: torch.Tensor) -> torch.Tensor:
        scores = []
        ids_cpu = completion_ids.detach().cpu()
        mask_cpu = completion_mask.detach().cpu()
        for ids, mask in zip(ids_cpu, mask_cpu, strict=True):
            valid_len = int(mask.sum().item())
            ids = ids[:valid_len].to(torch.long)
            ids = torch.clamp(ids, min=0, max=self.vocab_size - 1)
            if ids.numel() > self.max_length:
                ids = ids[-self.max_length :]
            if ids.numel() == 0:
                ids = torch.zeros(1, dtype=torch.long)
            attn = torch.ones_like(ids, dtype=torch.long)
            outputs = self.model(
                input_ids=ids.unsqueeze(0).to(self.device),
                attention_mask=attn.unsqueeze(0).to(self.device),
            )
            scores.append(outputs.logits.view(-1)[0].detach().float().cpu())
        return torch.stack(scores)


@dataclass
class AnswerOnlyGoldReward:
    model_path: Path
    target_reward_model_path: Path
    max_length: int = 2048
    device_name: str = "auto"
    dtype_name: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.device_name == "auto":
            local_rank = os.getenv("LOCAL_RANK")
            if torch.cuda.is_available() and local_rank is not None:
                self.device = torch.device(f"cuda:{int(local_rank)}")
            else:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.device_name)

        dtype = dtype_from_name(self.dtype_name if self.device.type == "cuda" else "float32")
        self.target_tokenizer = AutoTokenizer.from_pretrained(self.target_reward_model_path, trust_remote_code=True)
        self.target_vocab_size = int(getattr(self.target_tokenizer, "vocab_size", len(self.target_tokenizer)))
        self.model_tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if self.model_tokenizer.pad_token_id is None:
            self.model_tokenizer.pad_token = self.model_tokenizer.eos_token or self.model_tokenizer.sep_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        self.model.eval().requires_grad_(False).to(self.device)

    def _decode_answer_only(self, completion_ids: torch.Tensor) -> str:
        ids_tensor = torch.clamp(completion_ids.detach().cpu().to(torch.long), min=0, max=self.target_vocab_size - 1)
        ids = ids_tensor.tolist()
        return self.target_tokenizer.decode(ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def score_completion_ids(self, completion_ids: torch.Tensor, completion_mask: torch.Tensor) -> torch.Tensor:
        scores = []
        ids_cpu = completion_ids.detach().cpu()
        mask_cpu = completion_mask.detach().cpu()
        for ids, mask in zip(ids_cpu, mask_cpu, strict=True):
            valid_len = int(mask.sum().item())
            answer = self._decode_answer_only(ids[:valid_len])
            encoded = self.model_tokenizer(
                answer,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            outputs = self.model(**encoded)
            scores.append(outputs.logits.view(-1)[0].detach().float().cpu())
        return torch.stack(scores)
