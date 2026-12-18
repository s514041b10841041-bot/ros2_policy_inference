"""pi05 checkpoints trained in AIRoA-0's action/state layout (delta_robot_friday baselines/airoa0, 2026-12-17).

The checkpoint predicts, per row, the gripper tip's TARGET pose relative to the tip at the observation (translation +
6D rotation = first two columns of the rotation matrix) and an absolute gripper opening [rad], in AIRoA-0's 32-D
indices 0..18 (left arm; the right-arm dims 9-17 are ignored). This wrapper turns that chunk back into what the node
and delta_extension expect, exactly as the le008 world-delta policies do: world-frame per-step deltas
[dx, dy, dz, euler_xyz(R[k] R[k-1]^-1), gripper 1/0] (ros2_data_collector recorder.py's definition), with the
tip pose at the observation from FK of obs["joint_pos"] (URDF gripper_center, mounted with W = euler xyz(-90, 0, 60)
deg; verified against le_008's recorded actions to 0.001 mm / 0.0000 deg). The math is airoa_layout.py, a verbatim
copy of delta_robot_friday/baselines/airoa0/airoa_layout.py, which the training transform and round-trip check use.

State (config.yaml state_keys: [airoa_state]): the 11-D AIRoA-0 state, only index 9 = left gripper opening, from
obs["gripper_state"] (1 = open -> 0.785 rad).

Everything else (checkpoint loading incl. LoRA, cameras, warmup, lm_head dropping) is policies/pi's PIPolicyModel.
"""
import os

import numpy as np

from ..pi.pi_policy import _STATE_SEGMENTS, PIPolicyModel
from . import airoa_layout as L

_HERE = os.path.dirname(__file__)
_SRC = "/workspace/src/ros2_policy_inference/ros2_policy_inference/policies"   # mounted source tree in the container


def _find(*rel):
    """colcon installs only .py files: fall back to the mounted source tree for yaml/urdf."""
    for base in (os.path.join(_HERE, ".."), _SRC):
        p = os.path.join(base, *rel)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(os.path.join(*rel))


class AiroaPIPolicyModel(PIPolicyModel):
    checkpoint_action_dim = L.A_GRIP + 1                     # 19: AIRoA-0 dims 0..18
    state_segments = {**_STATE_SEGMENTS, "airoa_state": L.STATE_DIM_AIROA}

    def __init__(self, config_dir: str):
        self._urdf = _find("pi_airoa", "RS_M90E7A_MCHD_20.urdf")
        super().__init__(config_path=_find(config_dir, "config.yaml"))
        self._log.info(f"AIRoA-0 layout: 19-D tool-frame chunks -> world deltas via FK ({self._urdf})")

    def _build_state(self, obs):
        parts = []
        for k in self._state_keys:
            if k == "airoa_state":
                parts.append(L.airoa_state(float(obs["gripper_state"]))[0].astype(np.float32))
            else:
                parts.append(np.asarray(obs[k], dtype=np.float32).ravel())
        return np.concatenate(parts)

    def tip_pose(self, joint_pos) -> np.ndarray:
        return L.fk_world(np.asarray(joint_pos, np.float64)[None, :6], urdf=self._urdf)[0]

    def _chunk_to_actions(self, chunk, obs):
        """(n, 19) unnormalized model output -> (n, 7) world-frame per-step deltas for delta_extension."""
        chunk = np.asarray(chunk, np.float64)
        assert chunk.shape[1] == self.checkpoint_action_dim, f"expected 19-D rows, got {chunk.shape}"
        full = np.zeros((len(chunk), L.ACTION_DIM))
        full[:, : chunk.shape[1]] = chunk
        full[:, 9:18] = 0.0                                  # right arm: masked in training, never used
        actions = L.airoa_chunk_to_world_deltas(self.tip_pose(obs["joint_pos"]), full)
        self._log.info(
            f"tool-frame chunk: first target {np.array2string(chunk[0, :3], precision=4)} m, "
            f"opening {chunk[0, L.A_GRIP]:.3f} rad -> first world delta {np.array2string(actions[0, :3], precision=4)}"
        )
        return actions
