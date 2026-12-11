import torch
import torch.nn.functional as F


def uniform_l1_samples(num_samples: int, dim: int, device: torch.device) -> torch.Tensor:
    u = torch.rand(num_samples, dim, device=device)
    return u / (u.norm(p=1, dim=1, keepdim=True) + 1e-12)


def reciprocal_rank_features(scores: torch.Tensor, top_k: int | None = None) -> torch.Tensor:
    # Descending rank: 1st -> 1/1, 2nd -> 1/2, ...
    order = torch.argsort(scores, dim=1, descending=True)
    ranks = torch.argsort(order, dim=1) + 1
    rrf = 1.0 / ranks.float()
    if top_k is not None and top_k > 0:
        mask = (ranks <= top_k).float()
        rrf = rrf * mask
    return rrf


def predictive_entropy(probs: torch.Tensor) -> torch.Tensor:
    p = torch.clamp(probs, min=1e-12, max=1.0)
    return -(p * torch.log(p)).sum(dim=1)


@torch.no_grad()
def select_low_entropy_samples(
    model,
    candidates: torch.Tensor,
    target_labels: torch.Tensor,
    samples_per_class: int,
    num_classes: int,
    entropy_threshold: float | None = None,
    temperature: float = 1.0,
):
    model.eval()
    logits = model(candidates)
    probs = F.softmax(logits / max(temperature, 1e-6), dim=1)
    ent = predictive_entropy(probs)
    preds = torch.argmax(probs, dim=1)

    sel_x, sel_y, sel_logits = [], [], []
    for c in range(num_classes):
        idx = (preds == c).nonzero(as_tuple=False).view(-1)
        if idx.numel() == 0:
            continue
        c_ent = ent[idx]
        if entropy_threshold is not None:
            filt = idx[c_ent < entropy_threshold]
            pool = filt if filt.numel() > 0 else idx
        else:
            pool = idx
        k = min(samples_per_class, pool.numel())
        _, top_idx = torch.topk(ent[pool], k=k, largest=False)
        chosen = pool[top_idx]
        sel_x.append(candidates[chosen])
        sel_y.append(torch.full((k,), c, dtype=torch.long, device=candidates.device))
        sel_logits.append(logits[chosen])

    if not sel_x:
        return (
            torch.empty(0, candidates.size(1), device=candidates.device),
            torch.empty(0, dtype=torch.long, device=candidates.device),
            torch.empty(0, num_classes, device=candidates.device),
        )
    return torch.cat(sel_x, 0), torch.cat(sel_y, 0), torch.cat(sel_logits, 0)

@torch.no_grad()
def generate_mia_batch(strategy: str, model, dim: int, num_classes: int, samples_per_class: int, device: torch.device, rrf_top_k: int | None = 10, entropy_threshold: float | None = None, temperature: float = 1.0, replay_x: torch.Tensor | None = None, replay_logits: torch.Tensor | None = None):
    strat = strategy.upper()
    n_cand = max(samples_per_class * num_classes * 4, 256)
    if strat == "US":
        x = uniform_l1_samples(n_cand, dim, device)[: samples_per_class * num_classes]
        return x, model(x)
    if strat == "RR":
        raw = uniform_l1_samples(n_cand, dim, device)
        rrf = reciprocal_rank_features(model(raw), top_k=rrf_top_k)[: samples_per_class * num_classes]
        x = rrf if rrf.size(1) == dim else torch.nn.functional.pad(rrf, (0, max(0, dim - rrf.size(1))))[:, :dim]
        return x, model(x)
    if strat == "ENTROPY":
        raw = uniform_l1_samples(n_cand, dim, device)
        rrf = reciprocal_rank_features(model(raw), top_k=rrf_top_k)
        x = rrf if rrf.size(1) == dim else torch.nn.functional.pad(rrf, (0, max(0, dim - rrf.size(1))))[:, :dim]
        dy = torch.zeros(x.size(0), dtype=torch.long, device=device)
        sx, _, sl = select_low_entropy_samples(model, x, dy, samples_per_class, num_classes, entropy_threshold, temperature)
        return sx, sl
    if strat in ("REPLAY", "PRIOR"):
        if replay_x is None or replay_logits is None:
            raise ValueError(f"{strat} requires replay_x and replay_logits")
        return replay_x.to(device), replay_logits.to(device)
    if strat == "MIXUP":
        gx, gl = generate_mia_batch("ENTROPY", model, dim, num_classes, samples_per_class, device, rrf_top_k, entropy_threshold, temperature)
        if replay_x is not None and replay_logits is not None and replay_x.numel() > 0:
            return torch.cat([replay_x.to(device), gx], 0), torch.cat([replay_logits.to(device), gl], 0)
        return gx, gl
    raise ValueError(f"Unsupported strategy: {strategy}")
