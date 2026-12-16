"""
Pluggable IL/VLA policy interface for PolicyInferenceNode.

To deploy a trained model: add a new PolicyModel subclass alongside this
file (e.g. policies/il_policy.py) whose predict() loads/wraps your
checkpoint, then import it in inference_node.main() in place of
DummyPolicyModel. Nothing else in this package needs to change.
"""
from abc import ABC, abstractmethod

import numpy as np

# [dx, dy, dz, drx, dry, drz, gripper] — matches the action definition
# ros2_data_collector records training data in (position delta in metres,
# rotation delta as XYZ-Euler radians, gripper in [0, 1]).
ACTION_DIM = 7


class PolicyModel(ABC):
    """Interface every IL/VLA policy backend must implement."""

    # Override the sync_chunk_size/request_topic/chunk_topic params when set
    # (see inference_node.py); each policy sets these from its own config.yaml.
    sync_chunk_size = None
    request_topic = None
    chunk_topic = None
    # Head RGB camera topic this policy needs (obs "head_rgb"); None = no head camera.
    head_rgb_topic = None
    # Observation history: a policy with n_obs_steps > 1 implements predict_chunk(history) and gets
    # n_obs_steps frames obs_frame_period seconds apart (None = the node's obs_frame_period_sec).
    n_obs_steps = 1
    obs_frame_period = None

    def reset(self):
        """Called once when the node starts. Override to reset any internal
        state (e.g. an action-chunking buffer or recurrent hidden state)
        between episodes. No-op by default."""

    @abstractmethod
    def predict(self, obs: dict) -> np.ndarray:
        """obs -> action, a float array of shape (ACTION_DIM,).

        obs keys:
          rgb          (image_size, image_size, 3) uint8
          head_rgb     (image_size, image_size, 3) uint8, only when head_rgb_topic is set
          depth        (image_size, image_size) uint16/float32
          joint_pos    (6,) float32
          gripper_state  scalar float32, 1.0=open / 0.0=closed — the
                         policy's own previous gripper output (or the
                         initial "open" state before the first prediction)
          ft_wrench    (6,) float32 [fx,fy,fz,tx,ty,tz]
        """
