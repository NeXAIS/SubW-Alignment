import argparse
import inspect
import json
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoTokenizer

from trl import GRPOConfig

from callbacks import ExperimentRecorderCallback
from compat import patch_multiprocess_resource_tracker_del
from config import load_config
from data import load_prompt_dataset
from reward import AnswerOnlyGoldReward, TokenSpaceReward
from trainer import TokenSpaceGRPOTrainer


def build_lora_config(cfg):
    return LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )


def build_grpo_config(**kwargs):
    signature = inspect.signature(GRPOConfig.__init__)
    accepted = set(signature.parameters) - {"self"}
    filtered = {key: value for key, value in kwargs.items() if key in accepted}
    ignored = sorted(set(kwargs) - accepted)
    if ignored:
        print(f"[tompa_grpo] Ignoring unsupported GRPOConfig args for this TRL version: {ignored}")
    return GRPOConfig(**filtered)


def main() -> None:
    patch_multiprocess_resource_tracker_del()

    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["kl", "renyi"], required=True)
    args = parser.parse_args()

    cfg = load_config(args.method)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.policy_model_path, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = load_prompt_dataset(cfg.train_file, max_samples=cfg.max_train_samples)
    reward = TokenSpaceReward(
        model_path=cfg.reward_model_path,
        max_length=cfg.rm_max_length,
        device_name=cfg.rm_device,
        dtype_name="bfloat16" if cfg.bf16 else "float16" if cfg.fp16 else "float32",
    )
    gold_reward = None
    if cfg.online_gold_reward_enable and cfg.online_gold_reward_interval > 0 and cfg.gold_reward_model_path.exists():
        gold_reward = AnswerOnlyGoldReward(
            model_path=cfg.gold_reward_model_path,
            target_reward_model_path=cfg.reward_model_path,
            max_length=cfg.gold_reward_max_length,
            device_name=cfg.rm_device,
            dtype_name="bfloat16" if cfg.bf16 else "float16" if cfg.fp16 else "float32",
        )
    elif cfg.online_gold_reward_enable:
        print(f"[tompa_grpo] Gold reward model not found, disabling online gold reward: {cfg.gold_reward_model_path}")

    grpo_args = build_grpo_config(
        output_dir=str(cfg.output_dir),
        overwrite_output_dir=True,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
        num_generations=cfg.num_generations,
        temperature=cfg.temperature,
        beta=cfg.beta,
        use_vllm=cfg.use_vllm,
        vllm_device=cfg.vllm_device,
        vllm_gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        report_to=[],
        remove_unused_columns=False,
        ddp_find_unused_parameters=cfg.ddp_find_unused_parameters,
        bf16=cfg.bf16 and torch.cuda.is_available(),
        fp16=cfg.fp16 and torch.cuda.is_available(),
        seed=cfg.seed,
    )

    trainer = TokenSpaceGRPOTrainer(
        model=str(cfg.policy_model_path),
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(cfg),
        token_space_reward=reward,
        gold_text_reward=gold_reward,
        gold_eval_interval=cfg.online_gold_reward_interval,
        divergence_type=cfg.method,
        renyi_alpha=cfg.renyi_alpha,
        kl_mode=cfg.kl_mode,
    )
    trainer.add_callback(ExperimentRecorderCallback(cfg.output_dir))

    effective = {k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items()}
    if trainer.is_world_process_zero():
        (cfg.output_dir / "effective_config.json").write_text(json.dumps(effective, indent=2), encoding="utf-8")
        print(json.dumps(effective, indent=2))
    trainer.train()
    trainer.save_model(str(cfg.output_dir / "final_adapter"))


if __name__ == "__main__":
    main()
