"""Training-loop state: replay windows across iterations and persisted configuration."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from alphazero.loop import DEFAULTS, Run, benchmark_pool, external_name, mcts_spec, replay_buffer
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
