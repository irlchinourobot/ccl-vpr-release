import argparse, json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class StudentMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def distill_step(student, teacher, x_new, y_new, x_pseudo=None, t_logits_pseudo=None, alpha=0.5, temp=2.0):
    logits_new = student(x_new)
    loss = F.cross_entropy(logits_new, y_new)
    if x_pseudo is not None and t_logits_pseudo is not None and x_pseudo.numel() > 0:
        s_logits = student(x_pseudo)
        p_t = F.softmax(t_logits_pseudo / temp, dim=1)
        p_s_log = F.log_softmax(s_logits / temp, dim=1)
        kd_loss = F.kl_div(p_s_log, p_t, reduction="batchmean") * (temp ** 2)
        loss = (1.0 - alpha) * loss + alpha * kd_loss
    return loss


def main():
    p = argparse.ArgumentParser(description="CLI-driven CCL student training/distillation")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--train_x", type=str, required=True)
    p.add_argument("--train_y", type=str, required=True)
    p.add_argument("--pseudo_x", type=str, default=None)
    p.add_argument("--pseudo_teacher_logits", type=str, default=None)
    p.add_argument("--input_dim", type=int, required=True)
    p.add_argument("--num_classes", type=int, default=100)
    p.add_argument("--hidden_dim", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--mia_strategy", type=str, default=None, choices=["US", "RR", "ENTROPY", "REPLAY", "PRIOR", "MIXUP"])
    p.add_argument("--mia_samples_per_class", type=int, default=10)
    p.add_argument("--rrf_top_k", type=int, default=10)
    p.add_argument("--entropy_threshold", type=float, default=None)
    p.add_argument("--output_model", type=str, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.load(args.train_x, map_location="cpu").float()
    y = torch.load(args.train_y, map_location="cpu").long()
    loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=True)

    from .bb_mia import generate_mia_batch
    px = torch.load(args.pseudo_x, map_location=device).float() if args.pseudo_x else None
    pt = torch.load(args.pseudo_teacher_logits, map_location=device).float() if args.pseudo_teacher_logits else None
    if (px is None or pt is None) and args.mia_strategy:
        _tmp_m = StudentMLP(args.input_dim, args.num_classes, args.hidden_dim).to(device).eval()
        px, pt = generate_mia_batch(args.mia_strategy, _tmp_m, args.input_dim, args.num_classes, args.mia_samples_per_class, device, rrf_top_k=args.rrf_top_k, entropy_threshold=args.entropy_threshold, temperature=args.temperature, replay_x=px, replay_logits=pt)

    model = StudentMLP(args.input_dim, args.num_classes, args.hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = distill_step(model, None, bx, by, px, pt, alpha=args.alpha, temp=args.temperature)
            loss.backward()
            opt.step()
            total_loss += loss.item() * bx.size(0)
        print(f"Epoch {ep}/{args.epochs} - Loss: {total_loss / len(x):.4f}")

    torch.save({"state_dict": model.state_dict(), "args": vars(args)}, args.output_model)


if __name__ == "__main__":
    main()
