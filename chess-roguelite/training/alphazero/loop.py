"""AlphaZero training loop (resumable): self-play -> train -> gate -> promote -> benchmark.

    python -m alphazero.loop --run ../training-runs/az-v1 --iterations 10
    python -m alphazero.loop --run ../training-runs/az-v1 --iterations 5     # resumes
    python -m alphazero.loop --run ../training-runs/az-v1 --status

Each iteration:
 1. The champion plays `games` self-play games with ISMCTS (scripts/training/selfplay.mjs).
 2. The learner (continuing from its last checkpoint, AlphaGo Zero style) trains
    `steps` AdamW updates on the most recent `replay_capacity` decisions.
 3. The learner's weights become this iteration's candidate.
 4. The candidate plays the champion on paired seeds (scripts/training/gate.mjs, GSPRT).
 5. A candidate that passes becomes the champion.
 6. Every `benchmark_every` iterations (and on promotion) the champion is
    benchmarked against the fixed opponent pool on fixed held-out seeds. With
    `benchmark_candidates` = 1, every candidate is benchmarked instead, whether it
    was promoted or not, and so is the first champion.
With `anchor_shards` (teacher game folders) and `anchor_fraction`, that share of every
training batch comes from the teacher games. With `stop_after_rejections` = N, the run
stops early after N promotion matches in a row are lost.
Progress is recorded in run.json after every step; artifacts are written
atomically, so an interrupted run continues where it stopped.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch

from .model import PolicyValueNet, parameter_count
from .netfile import load_network, save_network
from .replay import ReplayBuffer, read_shard, shard_paths
from .train import evaluate, load_learner, make_optimizer, save_learner, train_steps

PROJECT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "init_network": "training-runs/baselines/ppo-original.wcnet", "prior": "models/belief-prior.json", "refit_prior": True,
    "games": 500, "games_per_task": 4, "workers": 10, "seed": "az",
    "simulations": 128, "worlds": 8, "belief": "full", "c_puct": 1.5, "fpu": 0.2, "noise": 0.25, "alpha": 10.0,
    "temperature_turns": 16, "max_turns": 200, "full_search": 1.0, "fast_sims": 32, "resign_threshold": 0.0, "resign_check": 0.1,
    "replay_capacity": 250000, "holdout": 0.03, "batch_size": 256, "learning_rate": 3e-4, "weight_decay": 1e-4,
    "steps": 1000, "clip_norm": 1.0, "value_weight": 1.0, "value_mix": 0.0, "torch_threads": 4, "device": "auto",
    "gate_min_pairs": 50, "gate_pairs": 200, "gate_max_pairs": 400, "gate_batch_pairs": 50, "gate_elo0": 0.0, "gate_elo1": 35.0,
    "promote_score": 0.55, "gate_simulations": 128,
    "benchmark_every": 0, "benchmark_pairs": 20, "benchmark_opponents": "random,heuristic,alpha-beta,ppo-original",
    # Extra networks (comma-separated, relative to the project) benchmarked with the run's own
    # search, e.g. another run's champion to measure progress across runs.
    "benchmark_networks": "",
    # 1: benchmark every candidate (and the first champion); 0: only champions, as above.
    "benchmark_candidates": 0,
    # 1: the pool also holds the first and the previous champion.
    "benchmark_previous": 1,
    # Simulations for benchmark searches; 0 uses `simulations`.
    "benchmark_simulations": 0,
    # Teacher game folders (comma-separated, relative to the project) mixed into training.
    "anchor_shards": "", "anchor_fraction": 0.0,
    # Stop after this many promotion matches in a row are lost; 0 never stops early.
    "stop_after_rejections": 0,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def device_of(config) -> str:
    if config["device"] == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return config["device"]


def mcts_spec(config, simulations=None) -> str:
    return (f"mcts:sims={simulations or config['simulations']},worlds={config['worlds']},belief={config['belief']},"
            f"c={config['c_puct']},fpu={config['fpu']},cap={config['max_turns']}")


class Run:
    def __init__(self, directory: Path, overrides: dict):
        self.dir = directory.resolve()  # Node subprocesses run from the project root
        self.file = directory / "run.json"
        if self.file.exists():
            self.state = json.loads(self.file.read_text())
            self.state["config"].update(overrides)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            self.state = {"format": "wildcard-az-run", "created": now(), "config": {**DEFAULTS, **overrides},
                          "iteration": 0, "step": "selfplay", "champion": None, "champions": [], "totals": {"games": 0, "decisions": 0}}
        self.config = self.state["config"]

    def save(self) -> None:
        write_json(self.file, self.state)

    def path(self, *parts) -> Path:
        return self.dir.joinpath(*parts)

    def node(self, script: str, args: list[str], log: Path) -> str:
        """Run a Node script under scripts/ from the project root; stream stderr, keep a log, return stdout."""
        command = ["node", "--experimental-strip-types", "--no-warnings", f"scripts/{script}", *args]
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"\n$ {' '.join(command)}\n")
            process = subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
            output = []
            for line in process.stderr:
                handle.write(line); handle.flush()
                print(f"    {line.rstrip()}", flush=True)
            output = process.stdout.read()
            handle.write(output)
            if process.wait() != 0:
                raise RuntimeError(f"{script} failed (exit {process.returncode}); see {log}")
        return output.strip().splitlines()[-1] if output.strip() else ""


def initialize(run: Run) -> None:
    """Iteration 0: the initial network is the first champion and the learner's start."""
    if run.state["champion"]:
        return
    config = run.config
    model, header = load_network(PROJECT / config["init_network"])
    champion = run.path("champions", "champion-0000.wcnet")
    save_network(champion, model, {"name": "champion-0000", "iteration": 0, "source": config["init_network"], **header.get("metadata", {})})
    rng = np.random.default_rng(zlib.crc32(config["seed"].encode("utf-8")))  # reproducible (str hash() is salted)
    torch.manual_seed(int(rng.integers(0, 2 ** 31)))
    optimizer = make_optimizer(model, config["learning_rate"], config["weight_decay"])
    save_learner(run.path("learner.pt"), model, optimizer, step=0, rng=rng, extra={"iteration": 0})
    run.state["champion"] = str(champion.relative_to(run.dir))
    run.state["champions"].append({"iteration": 0, "file": run.state["champion"], "promoted": now(), "source": config["init_network"]})
    run.save()
    print(f"initialized {run.dir}: {parameter_count(model)} parameters from {config['init_network']}")


def selfplay(run: Run, iteration: int) -> dict:
    config, out = run.config, run.path("selfplay", f"iter-{iteration:04d}")
    summary = out / "summary.json"
    if not summary.exists():  # an interrupted run resumes from its finished shards
        args = ["--network", str(run.path(run.state["champion"])), "--games", str(config["games"]), "--games-per-task", str(config["games_per_task"]),
                "--workers", str(config["workers"]), "--output", str(out), "--seed", f"{config['seed']}:sp:{iteration}",
                "--sims", str(config["simulations"]), "--worlds", str(config["worlds"]), "--belief", config["belief"], "--c", str(config["c_puct"]),
                "--fpu", str(config["fpu"]), "--noise", str(config["noise"]), "--alpha", str(config["alpha"]),
                "--temperature-turns", str(config["temperature_turns"]), "--max-turns", str(config["max_turns"]),
                "--full-search", str(config["full_search"]), "--fast-sims", str(config["fast_sims"]),
                "--resign-threshold", str(config["resign_threshold"]), "--resign-check", str(config["resign_check"])]
        if config.get("prior"):
            args += ["--prior", str(PROJECT / config["prior"])]
        run.node("training/selfplay.mjs", args, run.path("logs", f"iter-{iteration:04d}-selfplay.log"))
    return json.loads(summary.read_text())


def replay_buffer(run: Run, iteration: int) -> ReplayBuffer:
    """The most recent `replay_capacity` decisions: shards read newest first, added oldest first."""
    capacity = run.config["replay_capacity"]
    shards, total = [], 0
    for past in range(iteration, 0, -1):
        for path in reversed(shard_paths(run.path("selfplay", f"iter-{past:04d}"))):
            shard = read_shard(path)
            shards.append(shard)
            total += shard.samples
            if total >= capacity:
                break
        if total >= capacity:
            break
    buffer = ReplayBuffer(capacity, run.config["holdout"])
    for shard in reversed(shards):
        buffer.add(shard)
    return buffer


def anchor_buffer(run: Run) -> ReplayBuffer | None:
    """Every teacher game in `anchor_shards`, or None when no anchor is configured."""
    folders = [item.strip() for item in run.config.get("anchor_shards", "").split(",") if item.strip()]
    if not folders or run.config.get("anchor_fraction", 0.0) <= 0:
        return None
    buffer = ReplayBuffer(10 ** 12, run.config["holdout"])
    for folder in folders:
        paths = shard_paths(PROJECT / folder)
        if not paths:
            raise RuntimeError(f"No teacher shards in {folder}.")
        for path in paths:
            buffer.add(read_shard(path))
    return buffer


def train(run: Run, iteration: int) -> dict:
    config = run.config
    candidate = run.path("candidates", f"iter-{iteration:04d}.wcnet")
    report_file = run.path("candidates", f"iter-{iteration:04d}.json")
    device = device_of(config)
    torch.set_num_threads(config["torch_threads"])
    model, optimizer, step, rng, extra = load_learner(run.path("learner.pt"), config["learning_rate"], config["weight_decay"], device)
    if extra.get("iteration") == iteration and candidate.exists() and report_file.exists():
        return json.loads(report_file.read_text())
    if extra.get("iteration") != iteration - 1:
        raise RuntimeError(f"learner.pt is at iteration {extra.get('iteration')}, expected {iteration - 1}.")
    started = time.perf_counter()
    buffer = replay_buffer(run, iteration)
    load_seconds = time.perf_counter() - started
    before = evaluate(model, buffer, "validation", device)
    # Generalization check on far more data than the held-out split: the learner has
    # never trained on this iteration's games, so their loss is an unseen-games loss.
    fresh_buffer = ReplayBuffer(10 ** 9)
    for path in shard_paths(run.path("selfplay", f"iter-{iteration:04d}")):
        fresh_buffer.add(read_shard(path))
    fresh = evaluate(model, fresh_buffer, "train", device, limit=30000)
    anchor = anchor_buffer(run)
    process = psutil.Process()
    cpu_before = process.cpu_times()
    metrics = train_steps(model, optimizer, buffer, config["steps"], config["batch_size"], rng, device,
                          config["value_weight"], config["clip_norm"], log_every=max(1, config["steps"] // 4), value_mix=config.get("value_mix", 0.0),
                          anchor=anchor, anchor_fraction=config.get("anchor_fraction", 0.0))
    cpu_after = process.cpu_times()
    after = evaluate(model, buffer, "validation", device)
    step += config["steps"]
    report = {"iteration": iteration, "learner_step": step, "buffer": {"samples": len(buffer), "shards": len(buffer.shards),
              "train": int(len(buffer.indices("train"))), "validation": int(len(buffer.indices("validation"))), "load_seconds": load_seconds},
              "train": metrics, "validation_before": before, "validation_after": after, "new_games_before": fresh,
              # How well the learner still predicts the teacher on held-out teacher games.
              "anchor_validation_after": None if anchor is None else evaluate(model, anchor, "validation", device),
              "resources": {"cpu_seconds": (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system),
                            "rss_mb": process.memory_info().rss / 2 ** 20, "device": device, "torch_threads": torch.get_num_threads(),
                            "cuda_max_memory_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None}}
    save_network(candidate, model.cpu(), {"name": f"candidate-{iteration:04d}", "iteration": iteration, "learner_step": step})
    write_json(report_file, report)
    save_learner(run.path("learner.pt"), model, optimizer, step=step, rng=rng, extra={"iteration": iteration})
    return report


def gate(run: Run, iteration: int) -> dict:
    config, out = run.config, run.path("gates", f"iter-{iteration:04d}.json")
    if not out.exists():
        spec = mcts_spec(config, config["gate_simulations"])
        args = ["--candidate", str(run.path("candidates", f"iter-{iteration:04d}.wcnet")), "--champion", str(run.path(run.state["champion"])),
                "--spec", spec, "--min-pairs", str(config["gate_min_pairs"]), "--pairs", str(config["gate_pairs"]), "--max-pairs", str(config["gate_max_pairs"]),
                "--batch-pairs", str(config["gate_batch_pairs"]), "--elo0", str(config["gate_elo0"]), "--elo1", str(config["gate_elo1"]),
                "--promote-score", str(config["promote_score"]), "--seed", f"{config['seed']}:gate:{iteration}", "--workers", str(config["workers"]),
                "--max-turns", str(config["max_turns"]), "--output", str(out)]
        if config.get("prior"):
            args += ["--prior", str(PROJECT / config["prior"])]
        run.node("training/gate.mjs", args, run.path("logs", f"iter-{iteration:04d}-gate.log"))
    return json.loads(out.read_text())


BASE_POOL = {
    "random": {"spec": "random"}, "heuristic": {"spec": "heuristic"}, "alpha-beta": {"spec": "search:nodes=600"},
    "ppo-original": {"spec": "net", "network": "training-runs/baselines/ppo-original.wcnet"},
}


def external_name(path: str) -> str:
    """A pool name for an outside network that cannot collide with this run's champions:
    training-runs/az-v1/champions/champion-0003.wcnet -> az-v1-champion-0003."""
    parts = Path(path).parts
    return f"{parts[-3]}-{Path(path).stem}" if len(parts) >= 3 else Path(path).stem


def benchmark_pool(run: Run) -> list[dict]:
    """The permanent pool, the first and previous champions, and any extra networks,
    all searched with the run's own budget."""
    config = run.config
    spec = benchmark_spec(config)
    prior = {"prior": str(PROJECT / config["prior"])} if config.get("prior") else {}
    pool = [{"name": key, **BASE_POOL[key], **({"network": str(PROJECT / BASE_POOL[key]["network"])} if "network" in BASE_POOL[key] else {})}
            for key in config["benchmark_opponents"].split(",") if key in BASE_POOL]
    if config.get("benchmark_previous", 1):
        previous = [entry for entry in run.state["champions"] if entry["file"] != run.state["champion"]]
        for entry in {e["iteration"]: e for e in (previous[:1] + previous[-1:])}.values():
            pool.append({"name": Path(entry["file"]).stem, "spec": spec, "network": str(run.path(entry["file"])), **prior})
    for path in filter(None, (item.strip() for item in config.get("benchmark_networks", "").split(","))):
        pool.append({"name": external_name(path), "spec": spec, "network": str(PROJECT / path), **prior})
    return pool


def benchmark_spec(config) -> str:
    return mcts_spec(config, config.get("benchmark_simulations") or None)


def benchmark(run: Run, iteration: int, network: str, name: str) -> dict:
    """Champion vs the benchmark pool (fixed held-out seeds, so champions are comparable)."""
    config, out = run.config, run.path("bench", f"{name}.json")
    if not out.exists():
        pool = benchmark_pool(run)
        pool_file = run.path("bench", f"{name}-pool.json")
        write_json(pool_file, pool)
        args = ["--network", network, "--name", name, "--spec", benchmark_spec(config), "--pairs", str(config["benchmark_pairs"]),
                "--pool", str(pool_file), "--seed", "bench-v1", "--workers", str(config["workers"]),
                "--max-turns", str(config["max_turns"]), "--output", str(out)]
        if config.get("prior"):
            args += ["--prior", str(PROJECT / config["prior"])]
        run.node("evaluation/evaluate.mjs", args, run.path("logs", f"{name}-bench.log"))
    return json.loads(out.read_text())


def iterate(run: Run, iteration: int) -> None:
    config = run.config
    print(f"=== iteration {iteration} ({now()}) champion {run.state['champion']}", flush=True)
    started = time.perf_counter()
    summary = selfplay(run, iteration)
    print(f"  self-play: {summary['games']} games, {summary['samples']} samples, {summary['performance']['gamesPerSecond']} games/s", flush=True)
    if config.get("refit_prior"):
        # The modelled opponent is the champion itself: use its observed card usage from
        # this iteration's games (a population statistic) for the next searches.
        fitted = run.path("selfplay", f"iter-{iteration:04d}", "belief-prior.json")
        if fitted.exists():
            config["prior"] = str(fitted.relative_to(PROJECT)) if fitted.is_relative_to(PROJECT) else str(fitted)
    run.state["step"] = "train"; run.save()
    report = train(run, iteration)
    print(f"  train: policy {report['train']['policy_loss']:.4f} value {report['train']['value_loss']:.4f} on {report['buffer']['samples']} samples", flush=True)
    run.state["step"] = "gate"; run.save()
    result = gate(run, iteration)
    promoted = result["decision"] == "promote"
    print(f"  gate: {result['decision']} ({result['reason']}), score {result['score']:.3f} over {result['games']} games", flush=True)
    if promoted and not any(entry["iteration"] == iteration for entry in run.state["champions"]):
        champion = run.path("champions", f"champion-{iteration:04d}.wcnet")
        shutil.copyfile(run.path("candidates", f"iter-{iteration:04d}.wcnet"), champion)
        run.state["champion"] = str(champion.relative_to(run.dir))
        run.state["champions"].append({"iteration": iteration, "file": run.state["champion"], "promoted": now(), "gate": {k: result[k] for k in ("score", "elo", "games", "reason")}})
    run.state["step"] = "bench"; run.save()
    bench = None
    if config.get("benchmark_candidates"):
        # A promoted candidate is benchmarked under its champion name (as the dashboard names it).
        network = run.path(run.state["champion"]) if promoted else run.path("candidates", f"iter-{iteration:04d}.wcnet")
        bench = benchmark(run, iteration, str(network), Path(run.state["champion"]).stem if promoted else f"candidate-{iteration:04d}")
    elif promoted or (config["benchmark_every"] and iteration % config["benchmark_every"] == 0):
        champion_name = Path(run.state["champion"]).stem
        bench = benchmark(run, iteration, str(run.path(run.state["champion"])), champion_name)
    record = {"iteration": iteration, "time": now(), "seconds": time.perf_counter() - started, "champion": run.state["champion"], "promoted": promoted,
              "selfplay": {k: summary[k] for k in ("games", "samples", "outcomes", "wins", "averageTurns", "resignation")} | {"performance": summary["performance"]},
              "train": report, "gate": {k: v for k, v in result.items() if k != "records"},
              "benchmark": None if bench is None else {"name": bench["name"], "results": [{k: v for k, v in entry.items() if k != "games"} for entry in bench["results"]]},
              "config": config}
    run.state["totals"]["games"] += summary["games"]
    run.state["totals"]["decisions"] += summary["samples"]
    with run.path("metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    run.state["iteration"] = iteration
    run.state["rejections"] = 0 if promoted else run.state.get("rejections", 0) + 1
    run.state["step"] = "selfplay"
    run.save()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--iterations", type=int, default=1, help="iterations to run now (resumes an interrupted one first)")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value (persisted)")
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in DEFAULTS:
            raise SystemExit(f"Unknown config key {key}.")
        overrides[key] = type(DEFAULTS[key])(value) if not isinstance(DEFAULTS[key], str) else value
    run = Run(Path(args.run), overrides)
    if args.status:
        print(json.dumps({k: run.state[k] for k in ("iteration", "step", "champion", "totals")} | {"champions": len(run.state["champions"])}, indent=2))
        return
    run.save()
    initialize(run)
    if run.config.get("benchmark_candidates"):  # the starting point, once (later runs reuse the file)
        first = run.state["champions"][0]["file"]
        benchmark(run, 0, str(run.path(first)), Path(first).stem)
    target = run.state["iteration"] + args.iterations
    limit = run.config.get("stop_after_rejections", 0)
    while run.state["iteration"] < target:
        iterate(run, run.state["iteration"] + 1)
        if limit and run.state["rejections"] >= limit and run.state["iteration"] < target:
            print(f"=== stopping early: {limit} promotion matches in a row lost", flush=True)
            break


if __name__ == "__main__":
    sys.exit(main())
