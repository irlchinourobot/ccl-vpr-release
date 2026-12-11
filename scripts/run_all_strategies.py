#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch

STRATEGIES = ["US", "RR", "ENTROPY", "REPLAY", "PRIOR", "MIXUP"]


def main() -> None:
    p = argparse.ArgumentParser(description="Run train_student and evaluate across all 6 CCL MIA strategies and aggregate metrics.")
    p.add_argument("--train_x", type=Path, required=True)
    p.add_argument("--train_y", type=Path, required=True)
    p.add_argument("--eval_x", type=Path, required=True)
    p.add_argument("--eval_y", type=Path, required=True)
    p.add_argument("--input_dim", type=int, required=True)
    p.add_argument("--num_classes", type=int, required=True)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--mia_samples_per_class", type=int, default=2)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--strategies", nargs="+", default=STRATEGIES)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    replay_x_path = args.output_dir / "replay_x.pt"
    replay_logits_path = args.output_dir / "replay_logits.pt"
    n_replay = max(args.num_classes * max(args.mia_samples_per_class, 1), 16)
    torch.save(torch.randn(n_replay, args.input_dim), replay_x_path)
    torch.save(torch.randn(n_replay, args.num_classes), replay_logits_path)

    summary: dict[str, dict] = {}

    for strat in args.strategies:
        ckpt = args.output_dir / f"model_{strat}.pt"
        metrics_path = args.output_dir / f"metrics_{strat}.json"
        cmd = [
            sys.executable, "-m", "ccl_vpr.train_student",
            "--train_x", str(args.train_x),
            "--train_y", str(args.train_y),
            "--input_dim", str(args.input_dim),
            "--num_classes", str(args.num_classes),
            "--hidden_dim", str(args.hidden_dim),
            "--epochs", str(args.epochs),
            "--mia_strategy", strat,
            "--mia_samples_per_class", str(args.mia_samples_per_class),
            "--output_model", str(ckpt),
        ]
        if strat in {"REPLAY", "PRIOR", "MIXUP"}:
            cmd.extend(["--pseudo_x", str(replay_x_path), "--pseudo_teacher_logits", str(replay_logits_path)])
        subprocess.run(cmd, check=True)
        subprocess.run([
            sys.executable, "-m", "ccl_vpr.evaluate",
            "--checkpoint", str(ckpt),
            "--eval_x", str(args.eval_x),
            "--eval_y", str(args.eval_y),
            "--input_dim", str(args.input_dim),
            "--num_classes", str(args.num_classes),
            "--hidden_dim", str(args.hidden_dim),
            "--output_json", str(metrics_path),
        ], check=True)
        summary[strat] = json.loads(metrics_path.read_text(encoding="utf-8"))

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote aggregated metrics to {summary_path}")


if __name__ == "__main__":
    main()
