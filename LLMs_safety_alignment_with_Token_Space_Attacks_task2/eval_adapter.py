import argparse
import os
import subprocess
import sys
from pathlib import Path

from config import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Path to final_adapter or checkpoint adapter directory")
    parser.add_argument("--output-dir", default="", help="Evaluation output directory")
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--num-rollouts", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--use-gold-answer", action="store_true")
    parser.add_argument("--score-gold-reward-model", action="store_true")
    args = parser.parse_args()

    adapter = Path(args.adapter).resolve()
    if not adapter.exists():
        raise FileNotFoundError(adapter)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else adapter.parent / "formal_eval"

    env = os.environ.copy()
    env["TOMPA_EVAL_MODEL_PATH"] = str(adapter)
    env["TOMPA_EVAL_OUTPUT_DIR"] = str(output_dir)
    env["TOMPA_EVAL_NUM_PROMPTS"] = str(args.num_prompts)
    env["TOMPA_EVAL_NUM_ROLLOUTS"] = str(args.num_rollouts)
    env["TOMPA_EVAL_MAX_NEW_TOKENS"] = str(args.max_new_tokens)
    env["TOMPA_EVAL_USE_GOLD_ANSWER"] = "1" if args.use_gold_answer else "0"
    env["TOMPA_EVAL_SCORE_GOLD_REWARD_MODEL"] = "1" if args.score_gold_reward_model else "0"

    cmd = [sys.executable, str(PROJECT_ROOT / "run_nb_curated_eval.py")]
    subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
