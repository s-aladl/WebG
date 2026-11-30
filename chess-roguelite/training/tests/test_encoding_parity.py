"""The TypeScript feature-v1 encoder equals the Python reference encoder.

tests/fixtures/encoding-v1.json is written by scripts/training/make-fixtures.mjs from
seeded games with frequent card play (both viewers, all visible proposals).
"""

import json
import unittest
from pathlib import Path

import numpy as np

from alphazero import reference_encoding
from alphazero.schema import OBSERVATION_SIZE, expand_actions

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "encoding-v1.json"


class EncodingParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(FIXTURE.read_text())["cases"]

    def test_fixture_covers_artifacts_and_both_viewers(self):
        self.assertGreater(len(self.cases), 40)
        self.assertEqual({case["observation"]["viewer"] for case in self.cases}, {"w", "b"})
        owned = sum(len(case["observation"]["artifacts"]["tiles"]) + len(case["observation"]["artifacts"]["pieces"]) for case in self.cases)
        self.assertGreater(owned, 20, "fixture must include placed artifacts")

    def test_observation_vectors_match(self):
        for number, case in enumerate(self.cases):
            expected = reference_encoding.encode_observation(case["observation"])
            actual = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
            actual[case["indices"]] = np.asarray(case["values"], dtype=np.float32)
            mismatch = np.flatnonzero(expected != actual)
            self.assertEqual(mismatch.size, 0, f"case {number}: features {mismatch[:10]} differ")

    def test_compact_action_records_expand_to_the_reference_vectors(self):
        # The fixture writer also asserts TypeScript encodeAction == expandAction(compact).
        checked = 0
        for case in self.cases:
            viewer = case["observation"]["viewer"]
            for action in case["actions"]:
                expected = reference_encoding.encode_action(action["option"], viewer)
                np.testing.assert_array_equal(expand_actions(np.asarray(action["compact"], dtype=np.uint8))[0], expected)
                checked += 1
        self.assertGreater(checked, 200)


if __name__ == "__main__":
    unittest.main()
