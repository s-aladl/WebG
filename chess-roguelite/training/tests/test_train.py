"""Model, loss, learner checkpoints and network files."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from alphazero.model import PolicyValueNet, parameter_count
from alphazero.netfile import load_network, save_network
from alphazero.replay import ReplayBuffer, read_shard
from alphazero.train import evaluate, load_learner, losses, make_optimizer, save_learner, train_steps

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def buffer():
    replay = ReplayBuffer(10_000)
    replay.add(read_shard(FIXTURES / "replay-small.wcrb"))
    return replay


class TrainTest(unittest.TestCase):
    def test_architecture_has_467714_parameters(self):
        self.assertEqual(parameter_count(PolicyValueNet(128, True)), 467_714)

    def test_masked_policy_ignores_padding_and_values_are_bounded(self):
        torch.manual_seed(0)
        model = PolicyValueNet(16)
        observations, actions, mask, policy, value = buffer().batch(buffer().indices("train")[:8])
        logits, predicted = model(observations, actions, mask)
        self.assertTrue(bool((logits[~mask] < -1e8).all()))
        self.assertTrue(bool((predicted.abs() <= 1).all()))
        probabilities = torch.softmax(logits, -1)
        np.testing.assert_allclose(probabilities.sum(-1).detach().numpy(), 1, atol=1e-6)
        self.assertTrue(bool((probabilities[~mask] == 0).all()))
        policy_loss, value_loss, kl, entropy, _ = losses(model, (observations, actions, mask, policy, value))
        self.assertTrue(torch.isfinite(policy_loss) and torch.isfinite(value_loss))
        self.assertGreaterEqual(float(kl), -1e-5)
        self.assertAlmostEqual(float(policy_loss), float(kl + entropy), places=4)

    def test_training_reduces_the_alphazero_loss(self):
        torch.manual_seed(1)
        model = PolicyValueNet(32)
        replay = buffer()
        before = evaluate(model, replay, "train")
        optimizer = make_optimizer(model, 3e-3, 1e-4)
        train_steps(model, optimizer, replay, steps=60, batch_size=64, rng=np.random.default_rng(1))
        after = evaluate(model, replay, "train")
        self.assertLess(after["policy_loss"] + after["value_loss"], before["policy_loss"] + before["value_loss"])

    def test_learner_checkpoints_resume_exactly(self):
        torch.manual_seed(2)
        replay = buffer()
        model = PolicyValueNet(16)
        optimizer = make_optimizer(model, 1e-3, 1e-4)
        rng = np.random.default_rng(5)
        train_steps(model, optimizer, replay, steps=3, batch_size=16, rng=rng)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learner.pt"
            save_learner(path, model, optimizer, step=3, rng=rng, extra={"iteration": 1})
            train_steps(model, optimizer, replay, steps=2, batch_size=16, rng=rng)
            continued = {k: v.clone() for k, v in model.state_dict().items()}
            restored, restored_optimizer, step, restored_rng, extra = load_learner(path, 1e-3, 1e-4)
            self.assertEqual((step, extra["iteration"]), (3, 1))
            train_steps(restored, restored_optimizer, replay, steps=2, batch_size=16, rng=restored_rng)
            for name, value in restored.state_dict().items():
                torch.testing.assert_close(value, continued[name], rtol=0, atol=0)

    def test_network_files_round_trip(self):
        model = PolicyValueNet(8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "net.wcnet"
            save_network(path, model, {"name": "x"})
            loaded, header = load_network(path)
            self.assertEqual(header["metadata"]["name"], "x")
            for name, value in model.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
