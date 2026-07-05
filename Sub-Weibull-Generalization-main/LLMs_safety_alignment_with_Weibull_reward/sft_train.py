# sft_train.py
import argparse
import glob
import os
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

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default=project_path("Qwen2.5_1.5B"),
        help="local model path; default ./Qwen2.5_1.5B",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=project_path("ultrachat_200k"),
        help="local dataset path; default ./ultrachat_200k",
    )
    parser.add_argument( 
        "--data_split",
        type=str,
        default="train_sft",
        help="dataset split name; default train_sft",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=project_path("qwen2.5-1.5b-sft"),
        help="output directory; default ./qwen2.5-1.5b-sft",
    )
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="load the model in 4-bit quantization; requires bitsandbytes",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="model dtype; default auto",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=1000,
        help="limit number of dataset samples for debugging; default 1000",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Uselocal model path
    base_model = args.model_path
    if not os.path.exists(base_model):
        raise ValueError(f"Model path does not exist: {base_model}")

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True, trust_remote_code=True)
    
    # Set pad_token if it does not exist.
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
            print(f"Set pad_token to eos_token: {tokenizer.eos_token}")
        else:
            # If eos_token is also missing, use unk_token.
            tokenizer.pad_token = tokenizer.unk_token if tokenizer.unk_token is not None else "<pad>"
            print(f"Set pad_token to: {tokenizer.pad_token}")
    
    # Prepare model loading arguments.
    model_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
    }
    
    # Handle quantization options.
    if args.load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype="float16",
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = quantization_config
            print("Use 4-bit quantization to load the model")
        except ImportError:
            print("Warning: bitsandbytes is not installed; quantization will be disabled. To use quantization, install: pip install bitsandbytes")
            args.load_in_4bit = False
    else:
        # Handle dtype.
        import torch
        if args.torch_dtype == "float16":
            model_kwargs["torch_dtype"] = torch.float16
        elif args.torch_dtype == "bfloat16":
            model_kwargs["torch_dtype"] = torch.bfloat16
        elif args.torch_dtype == "float32":
            model_kwargs["torch_dtype"] = torch.float32
        # In auto mode, let transformers choose automatically.
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        **model_kwargs
    )

    # Load dataset from local path.
    data_path = args.data_path
    if not os.path.exists(data_path):
        raise ValueError(f"Dataset pathdoes not exist: {data_path}")
    
    # Load dataset.
    data_dir_path = os.path.join(data_path, "data")
    
    # If the path contains a data subdirectory with parquet files, such as ultrachat_200k/data/.
    if os.path.isdir(data_path) and os.path.exists(data_dir_path):
        # Check whether the data directory contains parquet files.
        parquet_files = [f for f in os.listdir(data_dir_path) if f.endswith('.parquet')]
        if parquet_files:
            print(f"Detected {len(parquet_files)} parquet files in {data_dir_path}")
            # Load the specified split files directly in Parquet format.
            pattern = os.path.join(data_dir_path, f"{args.data_split}*.parquet")
            matching_files = glob.glob(pattern)
            if matching_files:
                print(f"Found {len(matching_files)} files matching {args.data_split}")
                ds = load_dataset("parquet", data_files=matching_files)
                # If a dictionary is returned, use the train split.
                if isinstance(ds, dict) and "train" in ds:
                    ds = ds["train"]
                print(f"Successfully loaded dataset: {len(ds)} samples")
            else:
                raise ValueError(f"No parquet files match {args.data_split}. Available splits: {set(f.split('-')[0] for f in parquet_files)}")
        else:
            raise ValueError(f"No parquet files found in {data_dir_path}")
    else:
        # Fallback: try load_from_disk with Arrow format.
        try:
            from datasets import load_from_disk
            ds = load_from_disk(data_path)
            if isinstance(ds, dict):
                if args.data_split in ds:
                    ds = ds[args.data_split]
                elif "train" in ds:
                    ds = ds["train"]
            print(f"Successfully loaded dataset(load_from_disk): {len(ds)} samples")
        except Exception:
            # Final attempt: load as a regular directory or file.
            try:
                ds = load_dataset(data_path, split=args.data_split)
                print(f"Successfully loaded dataset directly: {len(ds)} samples")
            except Exception as e:
                raise ValueError(f"Could not load dataset: {e}.Please check the dataset path and format.")

    def to_chat(example):
        # ultrachat usually uses messages/list; this is a generic implementation
        msgs = example["messages"]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    ds = ds.map(to_chat, remove_columns=ds.column_names)
    
    # Limit sample count(for debugging)
    if args.max_samples is not None and len(ds) > args.max_samples:
        print(f"Limit dataset sample count: {len(ds)} -> {args.max_samples} (debug mode)")
        ds = ds.select(range(args.max_samples))
    print(f"Final dataset size: {len(ds)} samples")

    peft_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"],
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=20,
        save_steps=500,
        max_steps=-1,
    )

    # Create SFTConfig required by newer TRL versions.
    try:
        sft_config = SFTConfig(
            max_seq_length=1024,
            dataset_text_field="text",
        )
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=ds,
            sft_config=sft_config,
            peft_config=peft_config,
            args=training_args,
        )
    except (TypeError, AttributeError):
        # If SFTConfig does not exist or its parameters are incompatible, try the older API style.
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=ds,
            peft_config=peft_config,
            args=training_args,
        )

    trainer.train()
    trainer.save_model(args.output_dir)

if __name__ == "__main__":
    main()
