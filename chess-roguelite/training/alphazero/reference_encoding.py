"""REFERENCE ONLY: verbatim copy of the original PPO encoder (feature version 1).

src/ai/network/encoding.ts is the live encoder; training/tests/test_encoding_parity.py
checks it against this file so the PPO-derived weights keep receiving the inputs they
were trained on. Do not edit except to fix a bug in both.

Versioned public feature encoding; this module does not implement game rules.

The TypeScript engine validates every proposal. Board ranks are flipped for
Black so either player's home rank is at the bottom; files retain their names.
Only explicitly read observation fields can affect features. Seeds, card
instance IDs, opponent hands, histories and administrative statistics are never
read, even when an untrusted caller adds them to a dictionary.
"""

from collections.abc import Iterable
import math

import numpy as np

FEATURE_VERSION = 1
ARTIFACT_IDS = (
    "mine", "wall", "freeze", "phoenix-mark", "kamikaze", "reverse",
    "stasis", "gamble", "bomb", "mimic", "hunger", "rescue-flag",
    "clear", "castle-seal", "phase",
)
PIECE_TYPES = ("p", "n", "b", "r", "q", "k")
ACTION_KINDS = ("move", "play", "activate", "skip", "lock", "resign")
PROMOTIONS = (None, "n", "b", "r", "q")
BOARD_PLANES = 51
HAND_FEATURES = 3 * 17
GLOBAL_FEATURES = 22
OBSERVATION_SIZE = BOARD_PLANES * 64 + HAND_FEATURES + GLOBAL_FEATURES
ACTION_SIZE = len(ACTION_KINDS) + 3 * 3 + len(PROMOTIONS) + 4 + len(ARTIFACT_IDS)
_SQUARES = tuple(f"{file}{rank}" for file in "abcdefgh" for rank in range(1, 9))
_ACTION_FIELDS = ("id", "kind", "from", "to", "target", "promotion", "cardSlot", "artifactId")


def _context(observation: dict) -> str:
    if observation.get("schemaVersion") != 1:
        raise ValueError("Unsupported observation schemaVersion; expected 1.")
    if observation.get("actionVisibility") != "visible-candidates":
        raise ValueError("Training requires private visible-candidates observations.")
    viewer = observation.get("viewer")
    if viewer not in ("w", "b") or observation.get("toPlay") not in ("w", "b"):
        raise ValueError("viewer and toPlay must be w or b.")
    if viewer != observation["toPlay"] and not observation.get("result", {}).get("terminal", False):
        raise ValueError("A nonterminal policy observation must belong to the active player.")
    if observation.get("phase") not in ("artifact", "move"):
        raise ValueError("Unknown game phase.")
    return viewer


def _square(square: str, viewer: str) -> tuple[int, int]:
    if not isinstance(square, str) or len(square) != 2 or square[0] not in "abcdefgh" or square[1] not in "12345678":
        raise ValueError(f"Invalid square: {square!r}")
    file, rank = ord(square[0]) - ord("a"), int(square[1]) - 1
    return file, rank if viewer == "w" else 7 - rank


def _index(square: str, viewer: str) -> int:
    file, rank = _square(square, viewer)
    return rank * 8 + file


def _coordinates(square: str | None, viewer: str) -> tuple[float, float, float]:
    if square is None:
        return 0.0, 0.0, 0.0
    file, rank = _square(square, viewer)
    return file / 7, rank / 7, 1.0


def _bounded(value: float, scale: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Feature counters must be finite.")
    return min(max(value, 0.0), scale) / scale


def _artifact_index(artifact_id: str) -> int:
    try:
        return ARTIFACT_IDS.index(artifact_id)
    except ValueError as error:
        raise ValueError(f"Unknown artifact {artifact_id!r}; update the feature version before extending the pool.") from error


def encode_observation(observation: dict) -> np.ndarray:
    """Return a fixed float32 vector without accessing privileged state.

    Planes: 12 own/enemy piece types; 15 own tile types; 15 own attachment
    types; armed flags; Freeze/Stasis duration; three partner-coordinate planes
    for Mimic; three previous-square planes. Then own hand and public counters.
    """
    viewer = _context(observation)
    enemy = "b" if viewer == "w" else "w"
    planes = np.zeros((BOARD_PLANES, 64), dtype=np.float32)
    own_squares = set()
    for piece in observation.get("board", ()):
        color, piece_type = piece["color"], piece["type"]
        if color not in ("w", "b") or piece_type not in PIECE_TYPES:
            raise ValueError("Unknown board piece.")
        square = piece["square"]
        planes[(0 if color == viewer else 6) + PIECE_TYPES.index(piece_type), _index(square, viewer)] = 1
        if color == viewer:
            own_squares.add(square)
    artifacts = observation.get("artifacts", {})
    for category, offset in (("tiles", 12), ("pieces", 27)):
        for artifact in artifacts.get(category, ()):
            if artifact.get("owner") != viewer:
                continue
            index = _index(artifact["square"], viewer)
            planes[offset + _artifact_index(artifact["artifactId"]), index] = 1
            if artifact.get("armed", False):
                planes[42, index] = 1
    current_round = observation.get("currentRound", 1)
    for effect in observation.get("frozen", ()):
        if effect.get("owner") == viewer:
            planes[43, _index(effect["square"], viewer)] = _bounded(effect["untilRound"] - current_round + 1, 6)
    for effect in observation.get("stasis", ()):
        if effect.get("owner") == viewer:
            planes[44, _index(effect["square"], viewer)] = _bounded(effect["remainingMoves"], 6)
    for link in observation.get("mimics", ()):
        if link.get("owner") == viewer:
            for source, partner in ((link["a"], link["b"]), (link["b"], link["a"])):
                planes[45:48, _index(source, viewer)] = _coordinates(partner, viewer)
    for origin in observation.get("origins", ()):
        if origin["square"] in own_squares:
            planes[48:51, _index(origin["square"], viewer)] = _coordinates(origin["from"], viewer)
    hand = np.zeros((3, 17), dtype=np.float32)
    used_slots = set()
    for card in observation.get("hand", ()):
        slot = card["slot"]
        if not isinstance(slot, int) or not 0 <= slot < 3 or slot in used_slots:
            raise ValueError("Own hand must use distinct slots 0, 1 and 2.")
        used_slots.add(slot)
        hand[slot, _artifact_index(card["artifactId"])] = 1
        hand[slot, 15] = 1
        hand[slot, 16] = float(bool(card.get("locked", False)))
    fields = observation["fen"].split()
    if len(fields) != 6:
        raise ValueError("Expected six public FEN fields.")
    rights = fields[2]
    castling = ("K", "Q", "k", "q") if viewer == "w" else ("k", "q", "K", "Q")
    remaining = observation.get("movesRemaining", {})
    globals_ = np.asarray([
        float(observation["phase"] == "artifact"), float(observation["phase"] == "move"),
        float(viewer == "w"), float(viewer == "b"),
        float(observation["toPlay"] == viewer), float(observation["toPlay"] == enemy),
        _bounded(current_round, 100), _bounded(observation.get("completedTurns", 0), 600),
        _bounded(remaining.get(viewer, 0), 3), _bounded(remaining.get(enemy, 0), 3),
        float(bool(observation.get("check", False))), _bounded(observation.get("opponentHandCount", 0), 3),
        *(float(right in rights) for right in castling),
        *_coordinates(None if fields[3] == "-" else fields[3], viewer),
        _bounded(float(fields[4]), 100), _bounded(float(fields[5]), 300),
        # An external time cap is not a terminal game state for value bootstrap.
        float(bool(observation.get("result", {}).get("terminated", False))),
    ], dtype=np.float32)
    return np.concatenate((planes.reshape(-1), hand.reshape(-1), globals_))


def encode_action(action: dict, viewer: str) -> np.ndarray:
    """Encode public action metadata, never its opaque ID or private card ID."""
    if viewer not in ("w", "b"):
        raise ValueError("viewer must be w or b.")
    vector = np.zeros(ACTION_SIZE, dtype=np.float32)
    try:
        vector[ACTION_KINDS.index(action["kind"])] = 1
    except (KeyError, ValueError) as error:
        raise ValueError("Unknown action kind.") from error
    offset = len(ACTION_KINDS)
    for field in ("from", "to", "target"):
        vector[offset:offset + 3] = _coordinates(action.get(field), viewer)
        offset += 3
    try:
        vector[offset + PROMOTIONS.index(action.get("promotion"))] = 1
    except ValueError as error:
        raise ValueError("Unknown promotion.") from error
    offset += len(PROMOTIONS)
    slot = action.get("cardSlot")
    if slot is not None and (not isinstance(slot, int) or not 0 <= slot < 3):
        raise ValueError("cardSlot must be 0, 1, 2 or absent.")
    vector[offset + (0 if slot is None else slot + 1)] = 1
    offset += 4
    if action.get("artifactId") is not None:
        vector[offset + _artifact_index(action["artifactId"])] = 1
    return vector


def _broad_proposals(observation: dict) -> list[dict]:
    """Cover the action vocabulary without guessing legality or hidden effects."""
    viewer = observation["viewer"]
    proposals = []
    if observation["phase"] == "move":
        for piece in observation.get("board", ()):
            if piece["color"] != viewer:
                continue
            for target in _SQUARES:
                promotions = ("q", "r", "b", "n") if piece["type"] == "p" and target[1] == ("8" if viewer == "w" else "1") else (None,)
                for promotion in promotions:
                    action = {"id": f"v1:move:{piece['square']}:{target}:{promotion or '-'}", "kind": "move", "from": piece["square"], "to": target}
                    if promotion:
                        action["promotion"] = promotion
                    proposals.append(action)
    else:
        proposals.append({"id": "v1:skip", "kind": "skip"})
        for card in observation.get("hand", ()):
            slot, artifact = card["slot"], card["artifactId"]
            if artifact == "castle-seal":
                proposals.append({"id": f"v1:play:{slot}:-", "kind": "play", "cardSlot": slot, "artifactId": artifact})
            else:
                for target in _SQUARES:
                    proposals.append({"id": f"v1:play:{slot}:{target}", "kind": "play", "cardSlot": slot, "artifactId": artifact, "target": target})
        for artifact in observation.get("artifacts", {}).get("pieces", ()):
            if artifact.get("owner") == viewer and artifact.get("artifactId") == "reverse":
                target = artifact["square"]
                proposals.append({"id": f"v1:activate:reverse:{target}", "kind": "activate", "artifactId": "reverse", "target": target})
    return proposals


def prepare_actions(observation: dict, rejected_ids: Iterable[str] = ()) -> list[dict]:
    """Copy visible proposals; exhaust them before trying broad public proposals.

    A hidden Phoenix, for example, can make a move legal that the visible-only
    projection omitted. Falling back to the complete proposal vocabulary avoids
    falsely declaring a match over. Rejections remain local to this observation;
    the caller clears them after any successful state transition.
    """
    _context(observation)
    if observation.get("result", {}).get("terminal", False):
        return []
    rejected = set(rejected_ids)

    def filtered(actions):
        unique = {}
        for action in actions:
            if action.get("kind") in ("lock", "resign") or action["id"] in rejected:
                continue
            if action.get("kind") not in ACTION_KINDS:
                raise ValueError("Unknown candidate action kind.")
            unique[action["id"]] = {field: action[field] for field in _ACTION_FIELDS if field in action}
        return [unique[key] for key in sorted(unique)]

    candidates = filtered(observation.get("actionCandidates", ()))
    return candidates if candidates else filtered(_broad_proposals(observation))

