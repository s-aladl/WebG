"""Replay shards (written by scripts/lib/replay.mjs) and a bounded replay buffer.

A shard is 'WCRB', a uint32 header length, a JSON header and 8-byte-aligned
little-endian arrays. Per sample it stores the sparse observation (uint16
indices, float32 values), the proposals as 7-byte compact actions with the
float32 visit distribution, the player, phase, completed turns, the game
outcome for that player and the root search value.
"""

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .schema import COMPACT_ACTION_BYTES, OBSERVATION_SIZE, expand_actions

MAGIC = b"WCRB"
DTYPES = {"uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "float32": np.float32}


@dataclass
class Shard:
    path: str
    header: dict
    arrays: dict

    @property
    def samples(self) -> int:
        return int(self.header["samples"])


def read_shard(path) -> Shard:
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path} is not a replay shard.")
    (length,) = struct.unpack("<I", data[4:8])
    header = json.loads(data[8:8 + length].decode("utf-8"))
    if header.get("format") != "wildcard-replay" or header.get("version") != 1 or header.get("featureVersion") != 1 \
            or header.get("compactActionBytes") != COMPACT_ACTION_BYTES:
        raise ValueError(f"{path}: unsupported replay format.")
    start = 8 + length + (-(8 + length) % 8)
    arrays = {}
    for name, spec in header["arrays"].items():
        dtype = np.dtype(DTYPES[spec["dtype"]]).newbyteorder("<")
        arrays[name] = np.frombuffer(data, dtype=dtype, count=spec["length"], offset=start + spec["offset"])
    validate(arrays, header, path)
    return Shard(str(path), header, arrays)


def validate(arrays: dict, header: dict, path="shard") -> None:
    """Structural integrity: offsets, index ranges and normalized policies."""
    samples = header["samples"]
    for name in ("game", "player", "phase", "turn", "value", "rootValue"):
        if arrays[name].shape[0] != samples:
            raise ValueError(f"{path}: {name} has the wrong length.")
    obs, act = arrays["obsOffset"], arrays["actOffset"]
    if obs.shape[0] != samples + 1 or act.shape[0] != samples + 1 or obs[0] != 0 or act[0] != 0:
        raise ValueError(f"{path}: bad offsets.")
    if np.any(np.diff(obs.astype(np.int64)) < 0) or np.any(np.diff(act.astype(np.int64)) <= 0):
        raise ValueError(f"{path}: offsets must increase and every sample needs a proposal.")
    if obs[-1] != arrays["obsIndex"].shape[0] or act[-1] != arrays["policy"].shape[0] or arrays["actData"].shape[0] != act[-1] * COMPACT_ACTION_BYTES:
        raise ValueError(f"{path}: array sizes disagree with offsets.")
    if arrays["obsIndex"].size and arrays["obsIndex"].max() >= OBSERVATION_SIZE:
        raise ValueError(f"{path}: observation index out of range.")
    if not np.all(np.isfinite(arrays["obsValue"])) or not np.all(np.isfinite(arrays["policy"])):
        raise ValueError(f"{path}: non-finite values.")
    if np.any(np.abs(arrays["value"]) > 1) or np.any(arrays["policy"] < 0):
        raise ValueError(f"{path}: value outside [-1, 1] or negative policy.")
    sums = np.add.reduceat(arrays["policy"].astype(np.float64), act[:-1].astype(np.int64)) if samples else np.zeros(0)
    if np.any(np.abs(sums - 1) > 1e-4):
        raise ValueError(f"{path}: policy targets must sum to 1.")


def holdout_game(shard: Shard, game: int, fraction: float) -> bool:
    """Deterministic game-level validation split (by seed), independent of order."""
    seed = shard.header["games"][game]["seed"]
    return (zlib.crc32(seed.encode("utf-8")) % 10000) / 10000 < fraction


class ReplayBuffer:
    """The most recent `capacity` decisions over shards added in order (oldest dropped first)."""

    def __init__(self, capacity: int, holdout: float = 0.0):
        self.capacity = int(capacity)
        self.holdout = float(holdout)
        self.shards: list[Shard] = []
        self.starts: list[int] = []  # first live sample per shard (partial trimming)
        self.train_masks: list[np.ndarray] = []

    def add(self, shard: Shard) -> None:
        self.shards.append(shard)
        self.starts.append(0)
        games = shard.arrays["game"]
        held = np.array([holdout_game(shard, g, self.holdout) for g in range(len(shard.header["games"]))], dtype=bool) \
            if self.holdout > 0 else np.zeros(len(shard.header["games"]), dtype=bool)
        self.train_masks.append(~held[games] if games.size else np.zeros(0, dtype=bool))
        self._trim()

    def _trim(self) -> None:
        excess = len(self) - self.capacity
        while excess > 0 and self.shards:
            live = self.shards[0].samples - self.starts[0]
            if live <= excess:
                excess -= live
                self.shards.pop(0); self.starts.pop(0); self.train_masks.pop(0)
            else:
                self.starts[0] += excess
                excess = 0

    def __len__(self) -> int:
        return sum(shard.samples - start for shard, start in zip(self.shards, self.starts))

    def indices(self, split: str = "train") -> np.ndarray:
        """(shard, sample) pairs of live samples in the train or validation split."""
        parts = []
        for number, (shard, start, mask) in enumerate(zip(self.shards, self.starts, self.train_masks)):
            local = np.arange(start, shard.samples)
            keep = mask[start:] if split == "train" else ~mask[start:]
            local = local[keep]
            parts.append(np.stack((np.full(local.shape, number), local), axis=1))
        return np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int64)

    def merged(self, other: "ReplayBuffer") -> tuple["ReplayBuffer", int]:
        """One buffer over both sample sets (no capacity limit), this buffer's shards first.
        Returns it with the number of shards that came from this buffer, so index pairs
        with a shard number below it are this buffer's samples."""
        combined = ReplayBuffer(10 ** 12, self.holdout)
        combined.shards = self.shards + other.shards
        combined.starts = self.starts + other.starts
        combined.train_masks = self.train_masks + other.train_masks
        return combined, len(self.shards)

    def batch(self, pairs: np.ndarray, device="cpu", value_mix: float | np.ndarray = 0.0):
        """Dense tensors: observations [B, 3337], actions [B, A, 39], mask [B, A], policy [B, A], value [B].

        The value target is the game outcome z, or with `value_mix` = m the blend
        (1 - m) z + m q of the outcome and the search's root value q (q-z mixing).
        `value_mix` is one number for the whole batch or one per sample.
        """
        count = len(pairs)
        mixes = np.broadcast_to(np.asarray(value_mix, dtype=np.float64), (count,))
        rows, cols, vals, compacts, policies, sizes, values = [], [], [], [], [], [], []
        for row, (number, index) in enumerate(pairs):
            arrays = self.shards[int(number)].arrays
            o0, o1 = int(arrays["obsOffset"][index]), int(arrays["obsOffset"][index + 1])
            a0, a1 = int(arrays["actOffset"][index]), int(arrays["actOffset"][index + 1])
            rows.append(np.full(o1 - o0, row)); cols.append(arrays["obsIndex"][o0:o1]); vals.append(arrays["obsValue"][o0:o1])
            compacts.append(arrays["actData"][a0 * COMPACT_ACTION_BYTES:a1 * COMPACT_ACTION_BYTES])
            policies.append(arrays["policy"][a0:a1]); sizes.append(a1 - a0)
            values.append((1 - mixes[row]) * arrays["value"][index] + mixes[row] * float(np.clip(arrays["rootValue"][index], -1, 1)))
        observations = np.zeros((count, OBSERVATION_SIZE), dtype=np.float32)
        observations[np.concatenate(rows), np.concatenate(cols).astype(np.int64)] = np.concatenate(vals)
        width = max(sizes)
        expanded = expand_actions(np.concatenate(compacts))
        action_rows = np.repeat(np.arange(count), sizes)
        action_cols = np.concatenate([np.arange(size) for size in sizes])
        actions = np.zeros((count, width, expanded.shape[1]), dtype=np.float32)
        actions[action_rows, action_cols] = expanded
        mask = np.zeros((count, width), dtype=bool)
        mask[action_rows, action_cols] = True
        policy = np.zeros((count, width), dtype=np.float32)
        policy[action_rows, action_cols] = np.concatenate(policies)
        tensor = lambda array: torch.from_numpy(array).to(device)
        return tensor(observations), tensor(actions), tensor(mask), tensor(policy), tensor(np.asarray(values, dtype=np.float32))


def shard_paths(directory) -> list[Path]:
    return sorted(Path(directory).glob("shard-*.wcrb"))
