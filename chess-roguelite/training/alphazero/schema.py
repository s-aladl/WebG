"""Feature-version-1 schema shared with src/ai/network/encoding.ts.

The TypeScript encoder is the single source of observation features; replay
files store its sparse output. Actions are stored as 7-byte compact records
(kind, from, to, target as viewer-relative squares or 255, promotion index,
slot + 1, artifact + 1), which `expand_actions` turns into the 39 features.
"""

import numpy as np

FEATURE_VERSION = 1
ARTIFACT_IDS = (
    "mine", "wall", "freeze", "phoenix-mark", "kamikaze", "reverse",
    "stasis", "gamble", "bomb", "mimic", "hunger", "rescue-flag",
    "clear", "castle-seal", "phase",
)
ACTION_KINDS = ("move", "play", "activate", "skip", "lock", "resign")
PROMOTIONS = (None, "n", "b", "r", "q")
BOARD_PLANES = 51
OBSERVATION_SIZE = BOARD_PLANES * 64 + 3 * 17 + 22
ACTION_SIZE = len(ACTION_KINDS) + 3 * 3 + len(PROMOTIONS) + 4 + len(ARTIFACT_IDS)
COMPACT_ACTION_BYTES = 7
NO_SQUARE = 255

assert OBSERVATION_SIZE == 3337 and ACTION_SIZE == 39


def expand_actions(compact: np.ndarray) -> np.ndarray:
    """[N, 7] uint8 compact records -> [N, 39] float32 action features."""
    compact = np.asarray(compact, dtype=np.uint8).reshape(-1, COMPACT_ACTION_BYTES)
    count = compact.shape[0]
    out = np.zeros((count, ACTION_SIZE), dtype=np.float32)
    rows = np.arange(count)
    if np.any(compact[:, 0] >= len(ACTION_KINDS)) or np.any(compact[:, 4] >= len(PROMOTIONS)) \
            or np.any(compact[:, 5] > 3) or np.any(compact[:, 6] > len(ARTIFACT_IDS)):
        raise ValueError("Compact action record out of range.")
    out[rows, compact[:, 0]] = 1
    offset = len(ACTION_KINDS)
    for field in (1, 2, 3):
        squares = compact[:, field].astype(np.int64)
        present = squares != NO_SQUARE
        if np.any(squares[present] > 63):
            raise ValueError("Compact action square out of range.")
        out[present, offset] = (squares[present] % 8) / 7
        out[present, offset + 1] = (squares[present] // 8) / 7
        out[present, offset + 2] = 1
        offset += 3
    out[rows, offset + compact[:, 4]] = 1
    offset += len(PROMOTIONS)
    out[rows, offset + compact[:, 5]] = 1
    offset += 4
    has_artifact = compact[:, 6] > 0
    out[has_artifact, offset + compact[has_artifact, 6].astype(np.int64) - 1] = 1
    return out
