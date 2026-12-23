import numpy as np
import pytest

from XPolicyLab.policy.ME_Brain_1._source import configure_source


def test_head_history_uses_each_control_step_and_resets():
    configure_source()
    from focus_vlwa.data.head_history import HeadHistoryBuffer

    history = HeadHistoryBuffer()
    for step in range(54):
        history.observe(step, np.full((224, 224, 3), step, np.uint8))
    obs = history.pack(53)
    assert obs["hist_mask"].sum() == 2
    np.testing.assert_array_equal(obs["hist_images"][-2:, 0, 0, 0], [0, 25])
    history.reset()
    history.observe(0, np.zeros((224, 224, 3), np.uint8))
    assert history.pack(0)["hist_mask"].sum() == 0
    with pytest.raises(ValueError, match="consecutive control step"):
        history.observe(2, np.zeros((224, 224, 3), np.uint8))
