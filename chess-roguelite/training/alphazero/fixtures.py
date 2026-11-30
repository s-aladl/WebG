"""Write the cross-language network fixture used by tests/ai/network.test.mjs.

A small random network (hidden 8, context features) plus inputs and PyTorch's
outputs, so the TypeScript forward pass is checked against PyTorch without
needing Python at test time. Regenerate with:
    python -m alphazero.fixtures --output ../tests/fixtures
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import PolicyValueNet
from .netfile import save_network
from .schema import ACTION_SIZE, OBSERVATION_SIZE, expand_actions


def build(output: Path, seed: int = 7) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PolicyValueNet(hidden_size=8, context_features=True, value_activation="tanh")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.3)
    save_network(output / "network-tiny.wcnet", model, {"name": "fixture"})
    cases = []
    for index in range(6):
        observation = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        # Sparse like real observations: a few pieces on the 12 piece planes, extra features elsewhere.
        squares = rng.choice(64, size=10, replace=False)
        for square in squares:
            observation[int(rng.integers(0, 12)) * 64 + int(square)] = 1
        for feature in rng.choice(np.arange(12 * 64, OBSERVATION_SIZE), size=20, replace=False):
            observation[int(feature)] = float(np.float32(rng.random()))
        count = int(rng.integers(1, 9))
        compact = np.zeros((count, 7), dtype=np.uint8)
        compact[:, 0] = rng.integers(0, 4, size=count)
        for field in (1, 2, 3):
            compact[:, field] = np.where(rng.random(count) < 0.3, 255, rng.integers(0, 64, size=count))
        compact[:, 4] = rng.integers(0, 5, size=count)
        compact[:, 5] = rng.integers(0, 4, size=count)
        compact[:, 6] = rng.integers(0, 16, size=count)
        actions = expand_actions(compact)
        with torch.no_grad():
            logits, value = model(torch.from_numpy(observation)[None], torch.from_numpy(actions)[None],
                                  torch.ones((1, count), dtype=torch.bool))
        nonzero = np.flatnonzero(observation)
        cases.append({"indices": nonzero.tolist(), "values": observation[nonzero].tolist(),
                      "compact": compact.reshape(-1).tolist(), "logits": logits[0].tolist(), "value": float(value[0])})
    (output / "network-tiny.json").write_text(json.dumps({"actionSize": ACTION_SIZE, "cases": cases}, indent=1) + "\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    build(output)
    print(f"wrote {output / 'network-tiny.wcnet'} and {output / 'network-tiny.json'}")


if __name__ == "__main__":
    main()
