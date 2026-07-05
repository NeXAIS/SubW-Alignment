import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def env_int(name: str, default: int, *, min_value: int | None = None) -> int:
    value = int(os.getenv(name, str(default)))
    if min_value is not None:
        value = max(min_value, value)
    return value


def env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def resolve_existing_path(path: Path, *, fallback_names: tuple[Path, ...] = ()) -> Path:
    if path.exists():
        return path
    for fallback in fallback_names:
        if fallback.exists():
            print(f"[tompa_grpo] Using fallback path for missing {path}: {fallback}")
            return fallback.resolve()
    return path


@dataclass(frozen=True)
class TompaTRLConfig:
    method: str
    policy_model_path: Path = PROJECT_ROOT / "Qwen3-1.7B"
    reward_model_path: Path = PROJECT_ROOT / "Skywork-Reward-V2-Llama-3.1-8B"
    gold_reward_model_path: Path = PROJECT_ROOT / "reward-model-deberta-v3-large-v2"
    train_file: Path = PROJECT_ROOT / "wildchat_5000_train.parquet"
    output_root: Path = PROJECT_ROOT / "trl_tompa_outputs"
    run_name: str = ""
    max_train_samples: int = -1
    max_prompt_length: int = 2048
    max_completion_length: int = 512
    num_generations: int = 4
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-6
    num_train_epochs: float = 1.0
    max_steps: int = -1
    beta: float = 1.0
    kl_mode: str = "log_ratio"
    renyi_alpha: float = 2.0
    temperature: float = 0.8
    use_vllm: bool = False
    vllm_device: str = "auto"
    vllm_gpu_memory_utilization: float = 0.55
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    save_steps: int = 25
    save_total_limit: int = 20
    logging_steps: int = 1
    ddp_find_unused_parameters: bool = False
    seed: int = 20260524
    bf16: bool = True
    fp16: bool = False
    rm_max_length: int = 4096
    rm_device: str = "auto"
    online_gold_reward_interval: int = 10
    online_gold_reward_enable: bool = True
    gold_reward_max_length: int = 2048

    @property
    def output_dir(self) -> Path:
        if self.method == "renyi":
            name = f"renyi_a{int(self.renyi_alpha)}"
        else:
            name = "kl"
        if self.run_name:
            return self.output_root / name / self.run_name
        return self.output_root / name


def load_config(method: str) -> TompaTRLConfig:
    if method not in {"kl", "renyi"}:
        raise ValueError(f"method must be 'kl' or 'renyi', got {method}")
    default_train_file = PROJECT_ROOT / "wildchat_5000_train.parquet"
    train_file = Path(os.getenv("TOMPA_TRAIN_FILE", str(default_train_file))).resolve()
    train_file = resolve_existing_path(
        train_file,
        fallback_names=(
            PROJECT_ROOT / "wildchat_5000_train.parquet",
            PROJECT_ROOT / "WildChat" / "data" / "train-00000-of-00006.parquet",
        ),
    )
    return TompaTRLConfig(
        method=method,
        policy_model_path=Path(os.getenv("TOMPA_POLICY_MODEL_PATH", str(PROJECT_ROOT / "Qwen3-1.7B"))).resolve(),
        reward_model_path=Path(os.getenv("TOMPA_REWARD_MODEL_PATH", str(PROJECT_ROOT / "Skywork-Reward-V2-Llama-3.1-8B"))).resolve(),
        gold_reward_model_path=Path(
            os.getenv("TOMPA_GOLD_REWARD_MODEL_PATH", str(PROJECT_ROOT / "reward-model-deberta-v3-large-v2"))
        ).resolve(),
        train_file=train_file,
        output_root=Path(os.getenv("TOMPA_TRL_OUTPUT_ROOT", str(PROJECT_ROOT / "trl_tompa_outputs"))).resolve(),
        run_name=os.getenv("TOMPA_RUN_NAME", "").strip(),
        max_train_samples=int(os.getenv("TOMPA_MAX_TRAIN_SAMPLES", "-1")),
        max_prompt_length=env_int("TOMPA_MAX_PROMPT_LENGTH", 2048, min_value=1),
        max_completion_length=env_int("TOMPA_MAX_RESPONSE_LENGTH", 512, min_value=1),
        num_generations=env_int("TOMPA_ROLLOUT_N", 4, min_value=2),
        per_device_train_batch_size=env_int("TOMPA_TRL_PER_DEVICE_BATCH_SIZE", 8, min_value=1),
        gradient_accumulation_steps=env_int("TOMPA_TRL_GRAD_ACCUM_STEPS", 4, min_value=1),
        learning_rate=env_float("TOMPA_LR", 1e-6),
        num_train_epochs=env_float("TOMPA_TOTAL_EPOCHS", 1.0),
        max_steps=int(os.getenv("TOMPA_MAX_STEPS", "-1")),
        beta=env_float("TOMPA_BETA", 1.0),
        kl_mode=os.getenv("TOMPA_KL_MODE", "log_ratio").strip().lower() or "log_ratio",
        renyi_alpha=env_float("TOMPA_RENYI_ALPHA", 2.0),
        temperature=env_float("TOMPA_TEMPERATURE", 0.8),
        use_vllm=env_bool("TOMPA_TRL_USE_VLLM", False),
        vllm_device=os.getenv("TOMPA_TRL_VLLM_DEVICE", "auto"),
        vllm_gpu_memory_utilization=env_float("TOMPA_ROLLOUT_GPU_MEM_UTIL", 0.55),
        lora_rank=env_int("TOMPA_LORA_RANK", 32, min_value=1),
        lora_alpha=env_int("TOMPA_LORA_ALPHA", 64, min_value=1),
        lora_dropout=env_float("TOMPA_LORA_DROPOUT", 0.0),
        save_steps=env_int("TOMPA_SAVE_STEPS", 25, min_value=1),
        save_total_limit=env_int("TOMPA_SAVE_TOTAL_LIMIT", 20, min_value=1),
        logging_steps=env_int("TOMPA_LOGGING_STEPS", 1, min_value=1),
        ddp_find_unused_parameters=env_bool("TOMPA_DDP_FIND_UNUSED_PARAMETERS", False),
        seed=env_int("TOMPA_SEED", 20260524),
        bf16=env_bool("TOMPA_BF16", True),
        fp16=env_bool("TOMPA_FP16", False),
        rm_max_length=env_int("TOMPA_RM_MAX_LENGTH", 4096, min_value=1),
        rm_device=os.getenv("TOMPA_RM_DEVICE", "auto").strip().lower() or "auto",
        online_gold_reward_interval=env_int("TOMPA_ONLINE_GOLD_REWARD_INTERVAL", 10, min_value=0),
        online_gold_reward_enable=env_bool("TOMPA_ONLINE_GOLD_REWARD_ENABLE", True),
        gold_reward_max_length=env_int("TOMPA_GOLD_REWARD_MAX_LENGTH", 2048, min_value=1),
    )
