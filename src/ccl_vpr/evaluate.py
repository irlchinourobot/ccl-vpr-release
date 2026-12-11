import pathlib
import argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from .train_student import StudentMLP


def compute_recall_at_k(feats: np.ndarray, labels: np.ndarray, ks=(1, 5, 10)) -> dict:
    n = feats.shape[0]
    if n <= 1:
        return {k: 0.0 for k in ks}
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
    fn = feats / norms
    sim = fn @ fn.T
    np.fill_diagonal(sim, -np.inf)
    max_k = max(ks)
    top_idx = np.argpartition(-sim, kth=min(max_k, n - 1) - 1, axis=1)[:, :max_k]
    out = {}
    for k in ks:
        hits = 0
        for i in range(n):
            row = top_idx[i]
            row_sorted = row[np.argsort(-sim[i, row])]
            if np.any(labels[row_sorted[:k]] == labels[i]):
                hits += 1
        out[k] = 100.0 * hits / n
    return out


def main():
    p = argparse.ArgumentParser(description="Evaluate trained student MLP")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--eval_x", type=str, required=True)
    p.add_argument("--eval_y", type=str, required=True)
    p.add_argument("--input_dim", type=int, required=True)
    p.add_argument("--num_classes", type=int, default=100)
    p.add_argument("--hidden_dim", type=int, default=4096)
    p.add_argument("--output_json", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model = StudentMLP(args.input_dim, args.num_classes, args.hidden_dim).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()

    x = torch.load(args.eval_x, map_location="cpu").float()
    y = torch.load(args.eval_y, map_location="cpu").long().numpy()
    with torch.no_grad():
        logits = model(x.to(device))
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    acc = float((preds == y).mean())
    recalls = compute_recall_at_k(x.numpy(), y)
    metrics = {"top1_acc": acc, "recall_at_k": recalls, "num_samples": int(len(y))}
    print(json.dumps(metrics, indent=2))
    if args.output_json:
        pathlib.Path(args.output_json).write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
