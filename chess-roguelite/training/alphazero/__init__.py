"""AlphaZero-style training for the chess-roguelite policy/value network.

Self-play, search and inference run in TypeScript (src/ai/); this package trains
the network on replay files written by scripts/training/selfplay.mjs and exports
weights back as `.wcnet` files. See docs/ai.md.
"""
