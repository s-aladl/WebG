"""Supervised distillation: end to end on a fixture shard, keeping the best checkpoint."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from alphazero import distill
from alphazero.model import PolicyValueNet
from alphazero.netfile import load_network, save_network
from alphazero.replay import ReplayBuffer, read_shard

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


class DistillTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        (root / "teacher").mkdir()
        shutil.copy(FIXTURES / "replay-small.wcrb", root / "teacher" / "shard-0000.wcrb")
        torch.manual_seed(0)
        save_network(root / "init.wcnet", PolicyValueNet(16), {"name": "init"})
        self.root, self.output = root, root / "distilled.wcnet"
        self.args = ["--init", str(root / "init.wcnet"), "--shards", str(root / "teacher"), "--steps", "6", "--check-every", "2",
                     "--batch-size", "16", "--holdout", "0.5", "--threads", "1", "--output", str(self.output)]

    def tearDown(self):
        self.directory.cleanup()

    def test_without_held_out_games_it_keeps_the_final_checkpoint(self):
        # The small fixture's games all fall in the training split.
        distill.main(self.args)
        report = json.loads(self.output.with_suffix(".json").read_text())
        self.assertEqual([entry["step"] for entry in report["history"]], [0, 2, 4, 6])
        self.assertEqual((report["train"], report["validation"]), (report["samples"], 0))
        self.assertEqual(report["best_step"], 6)
        self.assertTrue(all(entry["validation"] is None and entry["agreement"] is None for entry in report["history"]))
        _, header = load_network(self.output)
        self.assertEqual(header["metadata"]["name"], "distilled")
        self.assertEqual(header["metadata"]["step"], 6)

    def test_agreement_is_the_top_one_match_rate_with_the_targets(self):
        buffer = ReplayBuffer(10_000)
        buffer.add(read_shard(FIXTURES / "replay-small.wcrb"))
        model = PolicyValueNet(16)
        rate = distill.agreement(model, buffer, "train")
        self.assertTrue(0 <= rate <= 1)
        _, actions, mask, policy, _ = buffer.batch(buffer.indices("train"))
        with mock.patch.object(model, "forward", lambda *_: (policy.masked_fill(~mask, -1e9), None)):
            self.assertEqual(distill.agreement(model, buffer, "train"), 1.0, "logits equal to the targets agree everywhere")
        self.assertIsNone(distill.agreement(model, buffer, "validation"))

    def test_the_saved_network_is_the_checkpoint_with_the_lowest_validation_loss(self):
        # Scripted validation losses at steps 0, 2, 4 and 6: step 2 is best, not the last.
        scripted = iter([3.0, 1.0, 2.0, 2.5])
        snapshots, done = {}, [0]
        real_train = distill.train_steps

        def fake_evaluate(model, buffer, split):
            loss = next(scripted)
            return {"policy_loss": loss, "value_loss": 0.0, "policy_kl": loss, "value_baseline": 1.0, "samples": 1}

        def recording_train(model, optimizer, buffer, steps, batch_size, rng, **options):
            metrics = real_train(model, optimizer, buffer, steps, batch_size, rng, **options)
            done[0] += steps
            snapshots[done[0]] = {name: value.clone() for name, value in model.state_dict().items()}
            return metrics

        with mock.patch.object(distill, "evaluate", fake_evaluate), mock.patch.object(distill, "train_steps", recording_train):
            distill.main(self.args)
        model, header = load_network(self.output)
        self.assertEqual(header["metadata"]["step"], 2)
        self.assertFalse(all(torch.equal(snapshots[2][name], snapshots[6][name]) for name in snapshots[2]), "training moved the weights")
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, snapshots[2][name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
