"""Policy/value network: the original PPO architecture (467,714 parameters at width 128).

Identical layers and parameter names to the original PPO network, whose weights are
the starting point (training-runs/baselines/ppo-original.wcnet). For AlphaZero the
value output is squashed with tanh to the outcome range [-1, 1]; the PPO value head
was linear (trained on shaped returns).
src/ai/network/inference.ts evaluates the same function.
"""

import math

import torch
from torch import nn

from .schema import ACTION_SIZE, FEATURE_VERSION, OBSERVATION_SIZE

ACTION_CONTEXT_SIZE = 16


def action_context(observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Public source/target lookups (mover type, target type, own/enemy occupancy,
    enemy material, promotion gain) from the encoded board and action vectors."""
    board = observations[:, :12 * 64].reshape(-1, 12, 64)
    target = actions[..., 12:15]
    source = torch.where(actions[..., 8:9] > 0, actions[..., 6:9], target)
    destination = torch.where(actions[..., 11:12] > 0, actions[..., 9:12], target)

    def pieces_at(coordinates):
        squares = (coordinates[..., :2] * 7).round().long().clamp(0, 7)
        indexes = squares[..., 1] * 8 + squares[..., 0]
        pieces = board.gather(2, indexes.unsqueeze(1).expand(-1, 12, -1)).transpose(1, 2)
        return pieces * coordinates[..., 2:3]

    source_pieces = pieces_at(source)
    target_pieces = pieces_at(destination)
    mover_types = source_pieces[..., :6] + source_pieces[..., 6:]
    target_types = target_pieces[..., :6] + target_pieces[..., 6:]
    own = target_pieces[..., :6].sum(dim=-1, keepdim=True)
    enemy = target_pieces[..., 6:].sum(dim=-1, keepdim=True)
    material = actions.new_tensor([1, 3, 3.25, 5, 9, 0])
    enemy_material = (target_pieces[..., 6:] * material).sum(dim=-1, keepdim=True) / 9
    promotion_gain = (actions[..., 15:20] * actions.new_tensor([0, 2, 2.25, 4, 8])).sum(dim=-1, keepdim=True) / 9
    return torch.cat((mover_types, target_types, own, enemy, enemy_material, promotion_gain), dim=-1)


class PolicyValueNet(nn.Module):
    """Scores a variable set of candidate actions; order-independent; padded entries masked."""

    def __init__(self, hidden_size: int = 128, context_features: bool = True, value_activation: str = "tanh"):
        super().__init__()
        if not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer.")
        if value_activation not in ("tanh", "linear"):
            raise ValueError("value_activation must be tanh or linear.")
        self.hidden_size = hidden_size
        self.context_features = bool(context_features)
        self.value_activation = value_activation
        self.state_encoder = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(ACTION_SIZE + (ACTION_CONTEXT_SIZE if self.context_features else 0), hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.action_bias = nn.Linear(hidden_size, 1)
        self.value_head = nn.Linear(hidden_size, 1)

    @property
    def config(self) -> dict:
        return {"hidden_size": self.hidden_size, "context_features": self.context_features,
                "value_activation": self.value_activation, "feature_version": FEATURE_VERSION}

    def forward(self, observations: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor):
        """observations [B, 3337], actions [B, A, 39], mask [B, A] bool -> (logits [B, A], value [B])."""
        if observations.ndim != 2 or observations.shape[1] != OBSERVATION_SIZE:
            raise ValueError(f"observations must have shape [B, {OBSERVATION_SIZE}].")
        if actions.ndim != 3 or actions.shape[0] != observations.shape[0] or actions.shape[2] != ACTION_SIZE:
            raise ValueError(f"actions must have shape [B, A, {ACTION_SIZE}].")
        if mask.dtype != torch.bool or mask.shape != actions.shape[:2]:
            raise ValueError("mask must be bool with shape [B, A].")
        state = self.state_encoder(observations)
        inputs = torch.cat((actions, action_context(observations, actions)), dim=-1) if self.context_features else actions
        encoded = self.action_encoder(inputs)
        logits = (state.unsqueeze(1) * encoded).sum(dim=-1) / math.sqrt(self.hidden_size)
        logits = logits + self.action_bias(encoded).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        value = self.value_head(state).squeeze(-1)
        return logits, torch.tanh(value) if self.value_activation == "tanh" else value


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
