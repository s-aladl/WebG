"""AlphaZero training steps: combined policy cross-entropy and value regression.

loss = -sum(pi * log p) + (z - v)^2, with AdamW weight decay as the L2 term.
pi is the normalized root visit distribution, p the masked softmax over the
same proposals, z the game outcome for the acting player and v the tanh value.
"""

import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import PolicyValueNet
from .replay import ReplayBuffer


def losses(model: PolicyValueNet, batch):
    observations, actions, mask, policy, value = batch
    logits, predicted = model(observations, actions, mask)
    log_probabilities = F.log_softmax(logits, dim=-1)
    # Padded entries have policy 0; mask the log term explicitly so -1e9 logits never produce NaN.
    cross_entropy = -(policy * torch.where(mask, log_probabilities, torch.zeros_like(log_probabilities))).sum(-1)
    entropy = -(policy * torch.where(policy > 0, policy.clamp_min(1e-12).log(), torch.zeros_like(policy))).sum(-1)
    value_error = (predicted - value) ** 2
    return cross_entropy.mean(), value_error.mean(), (cross_entropy - entropy).mean(), entropy.mean(), predicted


def make_optimizer(model, learning_rate: float, weight_decay: float):
    return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


def train_steps(model, optimizer, buffer: ReplayBuffer, steps: int, batch_size: int, rng: np.random.Generator,
                device="cpu", value_weight: float = 1.0, clip_norm: float = 1.0, log_every: int = 0, value_mix: float = 0.0,
                anchor: ReplayBuffer | None = None, anchor_fraction: float = 0.0) -> dict:
    """`steps` AdamW updates on random batches of the buffer's training split.

    With an `anchor` buffer (for example the alpha-beta teacher games), round(anchor_fraction
    * batch_size) samples of every batch come from it. Their value target is always the
    game outcome: teacher shards record no search value, so `value_mix` does not apply.
    """
    source, pairs, anchor_pairs = buffer, buffer.indices("train"), None
    anchored = 0
    if anchor is not None and anchor_fraction > 0:
        source, split = buffer.merged(anchor)
        everything = source.indices("train")
        pairs, anchor_pairs = everything[everything[:, 0] < split], everything[everything[:, 0] >= split]
        anchored = min(batch_size - 1, int(round(anchor_fraction * batch_size)))
        if len(anchor_pairs) == 0:
            raise ValueError("The anchor buffer has no training samples.")
    if len(pairs) == 0:
        raise ValueError("The replay buffer has no training samples.")
    model.train()
    totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "policy_kl": 0.0, "target_entropy": 0.0, "grad_norm": 0.0}
    started = time.perf_counter()
    for step in range(1, steps + 1):
        if anchored:
            own = pairs[rng.integers(0, len(pairs), size=batch_size - anchored)]
            borrowed = anchor_pairs[rng.integers(0, len(anchor_pairs), size=anchored)]
            mixes = np.concatenate((np.full(len(own), value_mix), np.zeros(anchored)))
            batch = source.batch(np.concatenate((own, borrowed)), device, mixes)
        else:
            choice = rng.integers(0, len(pairs), size=min(batch_size, len(pairs)))
            batch = buffer.batch(pairs[choice], device, value_mix)
        policy_loss, value_loss, kl, entropy, _ = losses(model, batch)
        loss = policy_loss + value_weight * value_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm if clip_norm > 0 else math.inf)
        optimizer.step()
        for key, value in (("loss", loss), ("policy_loss", policy_loss), ("value_loss", value_loss), ("policy_kl", kl),
                           ("target_entropy", entropy), ("grad_norm", norm)):
            totals[key] += float(value.detach())
        if log_every and step % log_every == 0:
            print(f"  step {step}/{steps}: loss {totals['loss'] / step:.4f}", flush=True)
    seconds = time.perf_counter() - started
    metrics = {key: value / steps for key, value in totals.items()}
    used = batch_size if anchored else min(batch_size, len(pairs))
    metrics.update({"steps": steps, "batch_size": batch_size, "seconds": seconds, "value_mix": value_mix,
                    "samples_per_second": steps * used / seconds, "train_samples": int(len(pairs))})
    if anchored:
        metrics.update({"anchor_per_batch": anchored, "anchor_samples": int(len(anchor_pairs))})
    return metrics


@torch.no_grad()
def evaluate(model, buffer: ReplayBuffer, split: str, device="cpu", batch_size: int = 512, limit: int = 20000) -> dict | None:
    """Mean losses over (up to `limit`) samples of a split, e.g. held-out games."""
    pairs = buffer.indices(split)
    if len(pairs) == 0:
        return None
    pairs = pairs[:limit]
    model.eval()
    sums = {"policy_loss": 0.0, "value_loss": 0.0, "policy_kl": 0.0, "value_baseline": 0.0}
    for begin in range(0, len(pairs), batch_size):
        batch = buffer.batch(pairs[begin:begin + batch_size], device)
        policy_loss, value_loss, kl, _, _ = losses(model, batch)
        n = len(batch[0])
        sums["policy_loss"] += float(policy_loss) * n
        sums["value_loss"] += float(value_loss) * n
        sums["policy_kl"] += float(kl) * n
        sums["value_baseline"] += float((batch[4] ** 2).sum())  # MSE of always predicting 0
    return {key: value / len(pairs) for key, value in sums.items()} | {"samples": int(len(pairs))}


def save_learner(path, model: PolicyValueNet, optimizer, *, step: int, rng: np.random.Generator, extra: dict | None = None) -> None:
    """Atomic learner checkpoint: weights, optimizer, step counter and RNG states."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "wildcard-learner", "version": 1, "model": model.state_dict(), "config": model.config,
               "optimizer": optimizer.state_dict(), "step": int(step), "torch_rng": torch.get_rng_state(),
               "numpy_rng": rng.bit_generator.state, "extra": extra or {}}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_learner(path, learning_rate: float, weight_decay: float, device="cpu"):
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != "wildcard-learner":
        raise ValueError(f"{path} is not a learner checkpoint.")
    config = payload["config"]
    model = PolicyValueNet(config["hidden_size"], config["context_features"], config["value_activation"]).to(device)
    model.load_state_dict(payload["model"])
    optimizer = make_optimizer(model, learning_rate, weight_decay)
    optimizer.load_state_dict(payload["optimizer"])
    for group in optimizer.param_groups:
        group["lr"], group["weight_decay"] = learning_rate, weight_decay
    rng = np.random.default_rng()
    rng.bit_generator.state = payload["numpy_rng"]
    torch.set_rng_state(payload["torch_rng"])
    return model, optimizer, int(payload["step"]), rng, payload.get("extra", {})
