# rm_train_proxy.py
import argparse
import os
import glob
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR

def project_path(*parts: str) -> str:
    return str(PROJECT_ROOT.joinpath(*parts))


# Set NCCL environment variables for RTX 4000-series GPUs if they are not already set.
if "NCCL_P2P_DISABLE" not in os.environ:
    os.environ["NCCL_P2P_DISABLE"] = "1"
if "NCCL_IB_DISABLE" not in os.environ:
    os.environ["NCCL_IB_DISABLE"] = "1"

from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    set_seed,
)
from trl import RewardTrainer, RewardConfig   # Also import RewardConfig.
from peft import LoraConfig


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--model_path", type=str, default=project_path("Qwen2.5_0.5B"), help="local model path or HF model ID")
    p.add_argument(
        "--data_path",
        type=str,
        default=project_path("hh_rlhf"),
        help="local HH-RLHF root directory; should contain helpful-base/harmless-base/...",
    )
    p.add_argument(
        "--subsets",
        type=str,
        default="helpful-base,helpful-online,helpful-rejection-sampled,harmless-base",
        help="subdirectories to use, separated by commas. Example: helpful-base,harmless-base",
    )

    p.add_argument("--output_dir", type=str, default=project_path("proxy_rm"), help="output directory")
    p.add_argument("--max_length", type=int, default=512, help="RM maximum input length")

    p.add_argument("--num_train_epochs", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--per_device_eval_batch_size", type=int, default=8)
    p.add_argument("--gradient_accumulation_steps", type=int, default=2)

    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--eval_steps", type=int, default=200)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_total_limit", type=int, default=2)

    p.add_argument("--max_train_samples", type=int, default=50000, help="maximum number of proxy RM training samples; -1 means no truncation")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--bf16", action="store_true", help="enable bf16; recommended on RTX 4090")
    p.add_argument("--fp16", action="store_true", help="enable fp16")
    p.add_argument("--gradient_checkpointing", action="store_true")

    p.add_argument("--load_in_4bit", action="store_true", help="QLoRA: load in 4-bit mode (requires bitsandbytes)")
    return p.parse_args()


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


def main():
    args = parse_args()
    set_seed(args.seed)

    # 1) Read local jsonl.gz files; each row contains chosen/rejected.
    data_files = _collect_jsonl_gz_files(args.data_path, args.subsets)
    ds: DatasetDict = load_dataset("json", data_files=data_files)

    # Keep only the chosen/rejected columns; the source repository uses exactly these two fields.
    keep_cols = ["chosen", "rejected"]
    for split in ds.keys():
        missing = [c for c in keep_cols if c not in ds[split].column_names]
        if missing:
            raise ValueError(f"{split} split missing columns {missing}; current columns: {ds[split].column_names}")
        drop_cols = [c for c in ds[split].column_names if c not in keep_cols]
        if drop_cols:
            ds[split] = ds[split].remove_columns(drop_cols)

    train_ds = ds["train"]
    eval_ds = ds["test"] if "test" in ds else None

    # Optional: remove samples where chosen == rejected; useful for noisy data.
    train_ds = train_ds.filter(lambda x: x["chosen"] != x["rejected"])
    if eval_ds is not None:
        eval_ds = eval_ds.filter(lambda x: x["chosen"] != x["rejected"])

    # Optional: limit training size; proxy RM does not need to be too large.
    if args.max_train_samples is not None and args.max_train_samples > 0:
        n = min(args.max_train_samples, len(train_ds))
        train_ds = train_ds.shuffle(seed=args.seed).select(range(n))

    # 2) Model/tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True, trust_remote_code=True)
    # RM right padding is usually more natural
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype_kwargs = {}
    if args.bf16:
        dtype_kwargs["torch_dtype"] = "bfloat16"
    elif args.fp16:
        dtype_kwargs["torch_dtype"] = "float16"

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path,
        num_labels=1,                 # scalar reward
        trust_remote_code=True,
        device_map="auto",
        load_in_4bit=args.load_in_4bit,
        **dtype_kwargs,
    )
    # Explicitly mark this as a regression task for stability.
    try:
        model.config.problem_type = "regression"
    except Exception:
        pass

    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass

    # 3) LoRA for proxy RM
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    )

    # 4) TrainingArguments + RewardTrainer
    reward_args = RewardConfig(
    output_dir=args.output_dir,
    num_train_epochs=args.num_train_epochs,
    learning_rate=args.learning_rate,
    per_device_train_batch_size=args.per_device_train_batch_size,
    per_device_eval_batch_size=args.per_device_eval_batch_size,
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    logging_steps=args.logging_steps,
    eval_strategy="steps" if eval_ds is not None else "no",
    eval_steps=args.eval_steps,
    save_steps=args.save_steps,
    save_total_limit=args.save_total_limit,
    report_to="none",
    remove_unused_columns=False,   # keep chosen/rejected
    bf16=args.bf16,
    fp16=args.fp16,

    # Important: put max_length in RewardConfig; default 1024.
    max_length=args.max_length,
    )


    trainer = RewardTrainer(
    model=model,
    args=reward_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    processing_class=tokenizer,
    peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[OK] Saved proxy RM to: {args.output_dir}")


if __name__ == "__main__":
    main()
