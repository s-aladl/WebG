"""Training-loop state: replay windows across iterations and persisted configuration."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from alphazero import loop
from alphazero.loop import DEFAULTS, Run, anchor_buffer, benchmark_pool, benchmark_spec, external_name, mcts_spec, replay_buffer
from alphazero.replay import read_shard

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


class LoopTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.samples = read_shard(FIXTURES / "replay-small.wcrb").samples
        for iteration in (1, 2, 3):
            folder = self.directory / "selfplay" / f"iter-{iteration:04d}"
            folder.mkdir(parents=True)
            for shard in range(2):
                shutil.copyfile(FIXTURES / "replay-small.wcrb", folder / f"shard-{shard:04d}.wcrb")

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_replay_window_keeps_the_newest_decisions_up_to_capacity(self):
        run = Run(self.directory, {"replay_capacity": self.samples * 3, "holdout": 0.0})
        buffer = replay_buffer(run, 3)
        self.assertEqual(len(buffer), self.samples * 3)
        paths = [Path(shard.path) for shard in buffer.shards]
        self.assertTrue(all("iter-0003" in str(p) or "iter-0002" in str(p) for p in paths), "older iterations drop out first")
        self.assertIn("iter-0003", str(paths[-1]))
        everything = replay_buffer(Run(self.directory, {"replay_capacity": 10 ** 6, "holdout": 0.0}), 3)
        self.assertEqual(len(everything), self.samples * 6)

    def test_benchmark_pool_adds_champions_and_outside_networks_with_the_runs_search(self):
        run = Run(self.directory / "run", {"belief": "none", "benchmark_networks": "training-runs/az-v1/champions/champion-0003.wcnet"})
        run.state["champions"] = [{"iteration": i, "file": f"champions/champion-{i:04d}.wcnet"} for i in (0, 2, 3)]
        run.state["champion"] = "champions/champion-0003.wcnet"
        pool = {entry["name"]: entry for entry in benchmark_pool(run)}
        self.assertEqual(list(pool), ["random", "heuristic", "alpha-beta", "ppo-original", "champion-0000", "champion-0002", "az-v1-champion-0003"])
        self.assertNotIn("champion-0003", pool, "the champion does not play itself")
        for name in ("champion-0000", "champion-0002", "az-v1-champion-0003"):
            self.assertEqual(pool[name]["spec"], mcts_spec(run.config))
            self.assertIn("belief=none", pool[name]["spec"])
        self.assertTrue(pool["az-v1-champion-0003"]["network"].endswith(str(Path("az-v1", "champions", "champion-0003.wcnet"))))
        self.assertEqual(external_name("champion.wcnet"), "champion")

    def test_benchmark_pool_can_leave_out_champions_and_use_its_own_budget(self):
        run = Run(self.directory / "run", {"belief": "none", "simulations": 256, "benchmark_simulations": 128,
                                           "benchmark_opponents": "alpha-beta", "benchmark_previous": 0})
        run.state["champions"] = [{"iteration": i, "file": f"champions/champion-{i:04d}.wcnet"} for i in (0, 2)]
        run.state["champion"] = "champions/champion-0002.wcnet"
        self.assertEqual([entry["name"] for entry in benchmark_pool(run)], ["alpha-beta"])
        self.assertIn("sims=128,", benchmark_spec(run.config))
        self.assertIn("sims=256,", mcts_spec(run.config))

    def test_anchor_buffer_reads_every_teacher_shard_only_when_a_share_is_set(self):
        folder = str(self.directory / "selfplay" / "iter-0001")
        self.assertIsNone(anchor_buffer(Run(self.directory / "run", {"anchor_shards": folder})))
        anchor = anchor_buffer(Run(self.directory / "run", {"anchor_shards": folder, "anchor_fraction": 0.25}))
        self.assertEqual(len(anchor), self.samples * 2)
        with self.assertRaises(RuntimeError):
            anchor_buffer(Run(self.directory / "run", {"anchor_shards": str(self.directory / "missing"), "anchor_fraction": 0.25}))

    def test_run_stops_after_the_set_number_of_lost_promotion_matches(self):
        def lost(run, iteration):
            run.state["iteration"] = iteration
            run.state["rejections"] = run.state.get("rejections", 0) + 1
        with mock.patch.object(loop, "initialize"), mock.patch.object(loop, "iterate", side_effect=lost) as iterate:
            loop.main(["--run", str(self.directory / "run"), "--iterations", "5", "--set", "stop_after_rejections=2"])
        self.assertEqual(iterate.call_count, 2)

    def test_overrides_persist_and_defaults_fill_the_rest(self):
        run = Run(self.directory / "run", {"games": 12})
        run.save()
        reloaded = Run(self.directory / "run", {})
        self.assertEqual(reloaded.config["games"], 12)
        self.assertEqual(reloaded.config["simulations"], DEFAULTS["simulations"])
        state = json.loads((self.directory / "run" / "run.json").read_text())
        self.assertEqual(state["format"], "wildcard-az-run")
        self.assertEqual((state["iteration"], state["step"]), (0, "selfplay"))


if __name__ == "__main__":
    unittest.main()
