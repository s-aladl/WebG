"""Controlled training ablations: train an alternative candidate from a snapshot of a
run's learner checkpoint, on the same replay window, without changing the run.

    python -m alphazero.ablate --run ../training-runs/az-v1 --learner snapshot.pt --iteration 2 \
        --set value_mix=0.5 --output ../training-runs/ablations/iter-0002-qz.wcnet

Gate the result against the same champion and seeds as the run's own candidate
(scripts/training/gate.mjs) to compare the two training variants.
"""

import argparse
import json
from pathlib import Path

import torch

from .loop import DEFAULTS, Run, replay_buffer
from .netfile import save_network
from .train import evaluate, load_learner, train_steps


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--learner", required=True, help="learner checkpoint snapshot (from before the iteration's training)")
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    run = Run(Path(args.run), {})
    config = dict(run.config)
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in DEFAULTS:
            raise SystemExit(f"Unknown config key {key}.")
        config[key] = type(DEFAULTS[key])(value) if not isinstance(DEFAULTS[key], str) else value
    torch.set_num_threads(config["torch_threads"])
    model, optimizer, step, rng, extra = load_learner(args.learner, config["learning_rate"], config["weight_decay"])
    if extra.get("iteration") != args.iteration - 1:
        raise SystemExit(f"Snapshot is at iteration {extra.get('iteration')}, expected {args.iteration - 1}.")
    buffer = replay_buffer(run, args.iteration)
    metrics = train_steps(model, optimizer, buffer, config["steps"], config["batch_size"], rng, "cpu", config["value_weight"],
                          config["clip_norm"], log_every=max(1, config["steps"] // 4), value_mix=config.get("value_mix", 0.0))
    report = {"iteration": args.iteration, "overrides": args.set, "train": metrics, "validation_after": evaluate(model, buffer, "validation")}
    save_network(args.output, model, {"name": Path(args.output).stem, "iteration": args.iteration, "ablation": args.set})
    Path(args.output).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": args.output, "policy_loss": metrics["policy_loss"], "value_loss": metrics["value_loss"]}))


if __name__ == "__main__":
    main()
