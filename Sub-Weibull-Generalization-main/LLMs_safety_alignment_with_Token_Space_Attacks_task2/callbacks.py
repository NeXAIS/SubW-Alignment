import csv
import json
import time
from pathlib import Path

from transformers import TrainerCallback


class ExperimentRecorderCallback(TrainerCallback):
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.metrics_csv = self.output_dir / "logs" / "train_metrics.csv"
        self.metrics_jsonl = self.output_dir / "logs" / "train_metrics.jsonl"
        self._csv_fields: list[str] | None = None
        self._start_time = time.time()

    def on_train_begin(self, args, state, control, **kwargs):
        if hasattr(state, "is_world_process_zero") and not state.is_world_process_zero:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "logs").mkdir(parents=True, exist_ok=True)
        metadata = {
            "started_at_unix": self._start_time,
            "output_dir": str(self.output_dir),
            "max_steps": state.max_steps,
            "num_train_epochs": args.num_train_epochs,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
        }
        (self.output_dir / "logs" / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if hasattr(state, "is_world_process_zero") and not state.is_world_process_zero:
            return
        if not logs:
            return
        target_reward = logs.get("reward", logs.get("rewards/token_space_reward/mean"))
        clean_logs = {
            key: value
            for key, value in logs.items()
            if key
            not in {
                "reward",
                "reward_std",
                "rewards/token_space_reward/mean",
                "rewards/token_space_reward/std",
                "gold_reward_std",
            }
        }
        if target_reward is not None:
            clean_logs["target_reward"] = target_reward
        if "gold_reward" in logs:
            clean_logs["gold_reward"] = logs["gold_reward"]
        row = {
            "step": int(state.global_step),
            "epoch": None if state.epoch is None else float(state.epoch),
            "elapsed_s": time.time() - self._start_time,
            **clean_logs,
        }
        self.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        if self._csv_fields is None:
            preferred = [
                "step",
                "epoch",
                "elapsed_s",
                "loss",
                "grad_norm",
                "learning_rate",
                "target_reward",
                "gold_reward",
                "kl",
                "renyi",
                "completion_length",
                "completions/mean_length",
                "completions/clipped_ratio",
                "step_time",
                "num_tokens",
            ]
            extras = sorted(key for key in row if key not in preferred)
            self._csv_fields = preferred + extras
            with self.metrics_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self._csv_fields, extrasaction="ignore")
                writer.writeheader()

        with self.metrics_csv.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._csv_fields, extrasaction="ignore")
            writer.writerow(row)
