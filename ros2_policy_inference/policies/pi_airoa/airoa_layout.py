"""le_008 <-> AIRoA-0 action/state layout (2026-12-17). Shared by the dataset converter, the round-trip check, the
training-time chunk transform and the deployment wrapper, so all of them use exactly the same math.

Facts this rests on (verified by baselines/airoa0/check_le008_airoa0_roundtrip.py):
- AIRoA-0 conventions, from AIRoA's own deployment code (github.com/airoa-org/openarm-pipeline, runner.py pose9 /
  from_pose9 and doc/policy.md): 6D rotation = the rotation matrix's first two COLUMNS [R[:,0], R[:,1]], decoded by
  Gram-Schmidt; each action row is the tip's target pose relative to the tip at the observation (T_obs^-1 T_target),
  rows for t+1..t+H; gripper = ABSOLUTE finger opening in rad, 0 closed .. ~0.785 open; tip frame x = approach.
  32-D layout (AIRoA-0 README): left translation 0-2, left rot6d 3-8, right 9-11 / 12-17, left/right opening 18/19.
  State (11): 0-2 right tip in left tip frame, 3-8 its rot6d, 9/10 left/right opening.
- le_008's state joints + this URDF reproduce the recorded actions exactly: FK of `gripper_center`
  (delta/demo-extension/.../RS_M90E7A_MCHD_20.urdf, 0.2204 m along link6 z; x = approach), mapped to the recorder's
  world frame by a fixed mounting rotation W = euler xyz(-90, 0, 60) deg. Rotation deltas match to 0.0000 deg,
  translation deltas to 0.001 mm median (recorder: dp = p[t+1]-p[t], D = R[t+1] R[t]^-1 as euler "xyz", world frame).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

PROJECT = Path(__file__).resolve().parents[2]
# The same file is copied verbatim into delta_02's ros2_policy_inference (policies/pi_airoa/) together with the URDF,
# so look next to this file first; in delta_robot_friday it is the demo-extension copy (gripper_center at 0.0955).
_URDF_NAME = "RS_M90E7A_MCHD_20.urdf"
URDF = next((p for p in (Path(__file__).resolve().parent / _URDF_NAME,
                         PROJECT / "delta/demo-extension/assets/motion_policy_configs" / _URDF_NAME) if p.is_file()),
            PROJECT / "delta/demo-extension/assets/motion_policy_configs" / _URDF_NAME)
TIP_LINK = "gripper_center"
W_WORLD_FROM_BASE = Rot.from_euler("xyz", [-90.0, 0.0, 60.0], degrees=True).as_matrix()

GRIP_OPEN_RAD = 0.785      # AIRoA-0 opening for "open" (its q99); le_008 only has the binary command (1 = open)
GRIP_CLOSED_RAD = 0.0      # closed command; the real closed-on-handle opening is not measured

# AIRoA-0 32-D action indices (left arm = ours; right arm stays zero and masked)
A_POS, A_ROT, A_GRIP = slice(0, 3), slice(3, 9), 18
S_GRIP = 9                 # AIRoA-0 state: left gripper opening
ACTION_DIM, STATE_DIM_AIROA = 32, 11
ACTION_VALID = np.zeros(ACTION_DIM, bool)
ACTION_VALID[0:9] = True
ACTION_VALID[A_GRIP] = True


# ----------------------------------------------------------------------------------------------- kinematics
@lru_cache(maxsize=None)
def _chain(urdf: str, tip: str):
    root = ET.parse(urdf).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    out, link = [], tip
    while link in by_child:
        out.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    steps = []
    for j in reversed(out):
        o = j.find("origin")
        T = np.eye(4)
        T[:3, :3] = Rot.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix()
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        axis = np.array([float(v) for v in j.find("axis").get("xyz").split()]) if j.get("type") == "revolute" else None
        steps.append((T, axis))
    assert sum(a is not None for _, a in steps) == 6, "expected 6 revolute joints to the tip"
    return steps


def fk_world(q6: np.ndarray, urdf: Path = URDF, tip: str = TIP_LINK) -> np.ndarray:
    """(N, 6) joint angles -> (N, 4, 4) tip poses in the recorder's world frame."""
    q6 = np.atleast_2d(np.asarray(q6, np.float64))
    T = np.repeat(np.eye(4)[None], len(q6), 0)
    i = 0
    for To, axis in _chain(str(urdf), tip):
        T = T @ To
        if axis is not None:
            R = np.repeat(np.eye(4)[None], len(q6), 0)
            R[:, :3, :3] = Rot.from_rotvec(axis[None] * q6[:, i:i + 1]).as_matrix()
            T = T @ R
            i += 1
    T[:, :3, :3] = W_WORLD_FROM_BASE @ T[:, :3, :3]
    T[:, :3, 3] = T[:, :3, 3] @ W_WORLD_FROM_BASE.T
    return T


# ----------------------------------------------------------------------------------------------- 6D rotation
def rot6d(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6): first two columns, [R[:,0], R[:,1]] (AIRoA-0 / openarm-pipeline pose9)."""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def from_rot6d(d6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3), Gram-Schmidt like openarm-pipeline from_pose9."""
    a = d6[..., 0:3] / np.linalg.norm(d6[..., 0:3], axis=-1, keepdims=True)
    b = d6[..., 3:6] - np.sum(a * d6[..., 3:6], -1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)


def pose9(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[..., :3, 3], rot6d(T[..., :3, :3])], -1)


def from_pose9(v: np.ndarray) -> np.ndarray:
    T = np.zeros(v.shape[:-1] + (4, 4))
    T[..., :3, :3] = from_rot6d(v[..., 3:9])
    T[..., :3, 3] = v[..., :3]
    T[..., 3, 3] = 1
    return T


def grip_cmd_to_rad(cmd) -> np.ndarray:
    cmd = np.asarray(cmd, np.float64)
    return GRIP_CLOSED_RAD + (GRIP_OPEN_RAD - GRIP_CLOSED_RAD) * cmd


def grip_rad_to_cmd(rad) -> np.ndarray:
    """Back to the controller's 1 = open / 0 = close, thresholded halfway."""
    return (np.asarray(rad) > 0.5 * (GRIP_OPEN_RAD + GRIP_CLOSED_RAD)).astype(np.float32)


# ----------------------------------------------------------------------------------------------- chunks
def chunk_to_airoa(ee_pose_t: np.ndarray, target_chunk: np.ndarray) -> np.ndarray:
    """Training transform. ee_pose_t (..., 9) absolute pose at t; target_chunk (..., H, 10) absolute target poses at
    t+1..t+H (pose9) + opening [rad]. Returns (..., H, 32) in AIRoA-0's layout, relative to the pose at t."""
    Tt = from_pose9(ee_pose_t)[..., None, :, :]
    Tk = from_pose9(target_chunk[..., :9])
    Rt_T = np.swapaxes(Tt[..., :3, :3], -1, -2)
    out = np.zeros(target_chunk.shape[:-1] + (ACTION_DIM,))
    out[..., A_POS] = (Rt_T @ (Tk[..., :3, 3] - Tt[..., :3, 3])[..., None])[..., 0]
    out[..., A_ROT] = rot6d(Rt_T @ Tk[..., :3, :3])
    out[..., A_GRIP] = target_chunk[..., 9]
    return out


def airoa_to_world_poses(T_t: np.ndarray, chunk32: np.ndarray) -> np.ndarray:
    """Deployment transform. Current tip pose (4, 4) + predicted (H, 32) -> (H, 4, 4) absolute world targets."""
    Trel = np.repeat(np.eye(4)[None], len(chunk32), 0)
    Trel[:, :3, :3] = from_rot6d(chunk32[:, A_ROT])
    Trel[:, :3, 3] = chunk32[:, A_POS]
    return T_t[None] @ Trel


def world_poses_to_deltas(T_t: np.ndarray, T_chunk: np.ndarray, grip_rad: np.ndarray) -> np.ndarray:
    """(H, 4, 4) absolute targets after the current pose -> (H, 7) world-frame per-step deltas exactly as the recorder
    defines them and delta_extension executes them: dp = p[k]-p[k-1], euler_xyz(R[k] R[k-1]^-1), gripper 1/0."""
    seq = np.concatenate([T_t[None], T_chunk], 0)
    out = np.zeros((len(T_chunk), 7), np.float32)
    out[:, :3] = seq[1:, :3, 3] - seq[:-1, :3, 3]
    out[:, 3:6] = (Rot.from_matrix(seq[1:, :3, :3]) * Rot.from_matrix(seq[:-1, :3, :3]).inv()).as_euler("xyz")
    out[:, 6] = grip_rad_to_cmd(grip_rad)
    return out


def airoa_chunk_to_world_deltas(T_t: np.ndarray, chunk32: np.ndarray) -> np.ndarray:
    """What the deployment wrapper sends to delta_extension: (H, 32) model output -> (H, 7) world per-step deltas."""
    return world_poses_to_deltas(T_t, airoa_to_world_poses(T_t, chunk32), chunk32[:, A_GRIP])


def airoa_state(grip_cmd) -> np.ndarray:
    """State variant (a): only the left gripper opening (index 9) set; everything else zero."""
    g = np.atleast_1d(np.asarray(grip_cmd, np.float64))
    s = np.zeros(g.shape + (STATE_DIM_AIROA,))
    s[..., S_GRIP] = grip_cmd_to_rad(g)
    return s
