"""Replay shards written by scripts/lib/replay.mjs and the bounded replay buffer."""

import json
import unittest
from pathlib import Path

import numpy as np

from alphazero.replay import ReplayBuffer, Shard, read_shard, validate
from alphazero.schema import COMPACT_ACTION_BYTES, OBSERVATION_SIZE, expand_actions

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shard = read_shard(FIXTURES / "replay-small.wcrb")
        cls.expected = json.loads((FIXTURES / "replay-small.json").read_text())

    def test_shard_matches_the_writer_sample_for_sample(self):
        samples = [sample for game in self.expected for sample in game["samples"]]
        self.assertEqual(self.shard.samples, len(samples))
        arrays = self.shard.arrays
        for i, sample in enumerate(samples):
            self.assertEqual(int(arrays["player"][i]), 0 if sample["player"] == "w" else 1)
            self.assertEqual(int(arrays["phase"][i]), 0 if sample["phase"] == "artifact" else 1)
            self.assertEqual(float(arrays["value"][i]), sample["value"])
            o0, o1 = arrays["obsOffset"][i], arrays["obsOffset"][i + 1]
            self.assertEqual(arrays["obsIndex"][o0:o1].tolist(), sample["indices"])
            a0, a1 = arrays["actOffset"][i], arrays["actOffset"][i + 1]
            np.testing.assert_allclose(arrays["policy"][a0:a1], sample["policy"], rtol=0, atol=0)
            self.assertEqual(arrays["actData"][a0 * COMPACT_ACTION_BYTES:a1 * COMPACT_ACTION_BYTES].tolist(), sample["actions"])
        self.assertEqual([game["seed"] for game in self.shard.header["games"]], [game["seed"] for game in self.expected])

    def test_values_are_the_outcome_for_the_acting_player(self):
        for game in self.expected:
            for sample in game["samples"]:
                expected = 0 if game["winner"] is None else (1 if game["winner"] == sample["player"] else -1)
                self.assertEqual(sample["value"], expected)

    def test_batches_are_dense_masked_and_normalized(self):
        buffer = ReplayBuffer(10_000)
        buffer.add(self.shard)
        pairs = buffer.indices("train")
        observations, actions, mask, policy, value = buffer.batch(pairs)
        self.assertEqual(tuple(observations.shape), (len(pairs), OBSERVATION_SIZE))
        self.assertEqual(actions.shape[:2], mask.shape)
        np.testing.assert_allclose(policy.sum(-1).numpy(), 1, atol=1e-5)
        self.assertTrue(bool((policy[~mask] == 0).all()))
        self.assertTrue(bool((actions[~mask] == 0).all()))
        first = self.shard.arrays
        a1 = first["actOffset"][1]
        np.testing.assert_array_equal(actions[0, :a1].numpy(), expand_actions(first["actData"][:a1 * COMPACT_ACTION_BYTES]))

    def test_value_targets_blend_outcome_and_search_value_when_asked(self):
        buffer = ReplayBuffer(10_000)
        buffer.add(self.shard)
        pairs = buffer.indices("train")
        z = self.shard.arrays["value"][pairs[:, 1]]
        q = np.clip(self.shard.arrays["rootValue"][pairs[:, 1]], -1, 1)
        np.testing.assert_allclose(buffer.batch(pairs)[4].numpy(), z, atol=1e-6)
        np.testing.assert_allclose(buffer.batch(pairs, value_mix=0.5)[4].numpy(), 0.5 * z + 0.5 * q, atol=1e-6)

    def test_buffer_is_bounded_and_drops_oldest_first(self):
        buffer = ReplayBuffer(capacity=self.shard.samples + 5)
        buffer.add(self.shard); buffer.add(self.shard)
        self.assertEqual(len(buffer), self.shard.samples + 5)
        self.assertEqual(len(buffer.indices("train")), self.shard.samples + 5)
        self.assertEqual(buffer.starts[0], self.shard.samples - 5)  # oldest shard partially trimmed
        buffer.add(self.shard)
        self.assertEqual(len(buffer.shards), 2)

    def test_holdout_split_is_deterministic_and_by_game(self):
        a, b = ReplayBuffer(10_000, holdout=0.5), ReplayBuffer(10_000, holdout=0.5)
        a.add(self.shard); b.add(self.shard)
        np.testing.assert_array_equal(a.indices("validation"), b.indices("validation"))
        self.assertEqual(len(a.indices("train")) + len(a.indices("validation")), self.shard.samples)
        games = self.shard.arrays["game"]
        for split in ("train", "validation"):
            chosen = games[a.indices(split)[:, 1]]
            other = games[a.indices("validation" if split == "train" else "train")[:, 1]]
            self.assertFalse(set(chosen.tolist()) & set(other.tolist()), "a game never straddles the split")

    def test_corrupt_shards_are_rejected(self):
        arrays = {key: value.copy() for key, value in self.shard.arrays.items()}
        arrays["policy"][0] += 0.5
        with self.assertRaises(ValueError):
            validate(arrays, self.shard.header)
        arrays = {key: value.copy() for key, value in self.shard.arrays.items()}
        arrays["obsIndex"][0] = OBSERVATION_SIZE
        with self.assertRaises(ValueError):
            validate(arrays, self.shard.header)
        with self.assertRaises(ValueError):
            read_shard(FIXTURES / "network-tiny.wcnet")


if __name__ == "__main__":
    unittest.main()
