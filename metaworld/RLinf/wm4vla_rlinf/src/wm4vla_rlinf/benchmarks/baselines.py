"""Dependency-light reference models for diagnostic sanity checks."""

from __future__ import annotations

import numpy as np


class PersistenceWorldModel:
    """Predict that the stale conditioning image does not change."""

    def predict_for_eval(
        self,
        image: np.ndarray,
        action: np.ndarray,
        inference_delay: int,
        task_description: str = "",
        seed: int = 0,
    ) -> np.ndarray:
        del action, inference_delay, task_description, seed
        return np.asarray(image).copy()


__all__ = ["PersistenceWorldModel"]
