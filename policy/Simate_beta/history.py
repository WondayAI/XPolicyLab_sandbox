"""Exact action-step history, isolated by evaluation and environment."""

from collections import deque

import numpy as np


class CameraHistory:
    def __init__(self, frames=20, action_interval=25):
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (frames, action_interval)):
            raise ValueError("History frame count and interval must be positive integers")
        self.frames = frames
        self.action_interval = action_interval
        self._states = {}

    def update(self, image, env_idx):
        # Called exactly once per control step, including the initial observation.
        if env_idx not in self._states:
            self._states[env_idx] = deque(maxlen=self.frames * self.action_interval + 1)
        self._states[env_idx].append(np.asarray(image).copy())

    def frames_for(self, env_idx):
        images = self._states.get(env_idx, ())
        return [
            images[-offset - 1] if len(images) > offset else None
            for offset in range(self.frames * self.action_interval, 0, -self.action_interval)
        ]

    def reset(self):
        self._states.clear()
