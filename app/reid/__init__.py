"""Player re-identification when a player re-enters the synthetic camera view.

The app gives a player a new display ID (``app_player_id``) on every camera
re-entry. This package predicts the player's *real ID* (1-22, one per on-pitch
position) and compares a Kalman/Hungarian algorithm with a trained pair
classifier. It only reads the existing exports; it never changes them.

Every random step in this package uses ``SEED`` so results are reproducible.
"""

from __future__ import annotations

SEED = 42


def make_rng(seed: int = SEED):
    """A numpy random generator with the package's fixed seed."""
    import numpy as np

    return np.random.default_rng(seed)
