"""MDP terms, command, reset/curriculum, and rewards for XgoDuck Handstand.

Follows the proven StandUp / SitStand organic-discovery paradigm:
  - No prescribed mid-transition trajectory or roll-over waypoints.
  - Head & legs are completely free to push, twist, and pivot during
    transitions (pose/stillness/symmetry rewards are tilt-gated to near-goal).
  - Path-agnostic upright/inversion gradients + upward-velocity rise bootstrap
    (gated off above target height) guide discovery from any lying pose.
  - Zero attempt-tax during discovery (smoothness/damping curricula ramp late).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply, quat_mul

from mjlab_microduck.robot.xgoduck_constants import XGODUCK_STAND_Z
from .kick_ground_contact import non_foot_ground_contact
from .mdp import (
    _servo_default_joint_pos,
    _servo_joint_ids,
    joint_pos_rel_backlash,
    joint_vel_rel_backlash,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


# ── Verified kinematics & keyframes (XgoDuck HLS1910 + ±1.5° backlash) ────────
# World-up axis in jaw_soft's local frame at HOME; equals (0, 0, -1) when the
# flat 77.4 mm × 37.5 mm top of the head rests squarely on the floor.
HEAD_TOP_AXIS = (0.0, 1.0, 0.0)

HANDSTAND_TRUNK_Z = 0.138  # measured 0.139 m with vertical neck (neck_vert = 1.000)
HANDSTAND_FEET_Z = 0.241   # measured 0.241 m with naturally slightly bent legs

# Canonical 14-servo indices (matching _servo_joint_ids order):
#   0-4 : left  leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
#   5-8 : neck/head (neck_pitch, head_pitch, head_yaw, head_roll)
#   9-13: right leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
_LEG_JOINTS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
_NECK_JOINTS = (5, 6, 7, 8)
_SAGITTAL_LEFT = (2, 3, 4)
_SAGITTAL_RIGHT = (11, 12, 13)

# Vertical-neck (0°/0°) slightly bent-leg headstand target to minimize lever arm and servo load.
HANDSTAND_TARGET_OVERRIDES: dict[int, float] = {
    0: 0.0,                   # left_hip_yaw
    1: -0.05,                 # left_hip_roll
    2: -math.radians(35.0),   # left_hip_pitch
    3: math.radians(40.0),    # left_knee
    4: math.radians(20.0),    # left_ankle
    5: 0.0,                   # neck_pitch (vertical)
    6: 0.0,                   # head_pitch (vertical)
    7: 0.0,                   # head_yaw
    8: 0.0,                   # head_roll
    9: 0.0,                   # right_hip_yaw
    10: 0.05,                 # right_hip_roll
    11: math.radians(35.0),   # right_hip_pitch
    12: -math.radians(40.0),  # right_knee
    13: -math.radians(20.0),  # right_ankle
}

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    span = max(hi - lo, 1e-6)
    t = torch.clamp((x - lo) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _servo_asset_cfg(env: ManagerBasedRlEnv, asset_name: str = "robot") -> SceneEntityCfg:
    cache = env.__dict__.setdefault("_handstand_servo_cfg_cache", {})
    cfg = cache.get(asset_name)
    if cfg is None:
        cfg = SceneEntityCfg(asset_name, joint_names=(r"^(?!passive_).*",))
        cfg.resolve(env.scene)
        cache[asset_name] = cfg
    return cfg


def _head_body_id(env: ManagerBasedRlEnv, asset_name: str = "robot") -> int:
    cache = env.__dict__.setdefault("_handstand_head_bid_cache", {})
    bid = cache.get(asset_name)
    if bid is None:
        cfg = SceneEntityCfg(asset_name, body_names=("jaw_soft",))
        cfg.resolve(env.scene)
        bid = int(cfg.body_ids[0])
        cache[asset_name] = bid
    return bid


def _neck_body_id(env: ManagerBasedRlEnv, asset_name: str = "robot") -> int:
    cache = env.__dict__.setdefault("_handstand_neck_bid_cache", {})
    bid = cache.get(asset_name)
    if bid is None:
        cfg = SceneEntityCfg(asset_name, body_names=("neck",))
        cfg.resolve(env.scene)
        bid = int(cfg.body_ids[0])
        cache[asset_name] = bid
    return bid


def _feet_site_ids(env: ManagerBasedRlEnv, asset_name: str = "robot") -> tuple[int, int]:
    cache = env.__dict__.setdefault("_handstand_feet_sid_cache", {})
    sids = cache.get(asset_name)
    if sids is None:
        cfg = SceneEntityCfg(asset_name, site_names=("left_foot", "right_foot"))
        cfg.resolve(env.scene)
        sids = (int(cfg.site_ids[0]), int(cfg.site_ids[1]))
        cache[asset_name] = sids
    return sids


def _cached_vec(env: ManagerBasedRlEnv, key: str, values: tuple[float, ...]) -> torch.Tensor:
    cache = env.__dict__.setdefault("_handstand_vec_cache", {})
    vec = cache.get(key)
    if vec is None or vec.shape[0] != env.num_envs or vec.device != env.device:
        vec = (
            torch.tensor(values, dtype=torch.float32, device=env.device)
            .unsqueeze(0)
            .expand(env.num_envs, -1)
        )
        cache[key] = vec
    return vec


def _handstand_target_tensor(env: ManagerBasedRlEnv) -> torch.Tensor:
    cache = env.__dict__.setdefault("_handstand_target_cache", {})
    tensor = cache.get("pose")
    if tensor is None or tensor.device != env.device:
        vals = [HANDSTAND_TARGET_OVERRIDES[i] for i in range(14)]
        tensor = torch.tensor(vals, dtype=torch.float32, device=env.device).unsqueeze(0)
        cache["pose"] = tensor
    return tensor


def _servo_output_pos(env: ManagerBasedRlEnv, asset: Entity, asset_name: str = "robot") -> torch.Tensor:
    cfg = _servo_asset_cfg(env, asset_name)
    q_rel = joint_pos_rel_backlash(env, biased=False, asset_cfg=cfg)
    return torch.nan_to_num(q_rel + _servo_default_joint_pos(env, asset), nan=0.0)


def _servo_output_vel(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
    cfg = _servo_asset_cfg(env, asset_name)
    return torch.nan_to_num(joint_vel_rel_backlash(env, asset_cfg=cfg), nan=0.0)


# ── Command term: twist[0] ∈ {0.0 = STAND, 1.0 = HANDSTAND} ───────────────────
class HandstandCommand(UniformVelocityCommand):
    """Bidirectional posture command: cmd = [handstand_flag, 0, 0]."""

    def __init__(self, cfg: "HandstandCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._handstand_prob = float(getattr(cfg, "handstand_prob", 0.5))
        self._fixed_flag = getattr(cfg, "fixed_flag", None)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.vel_command_b[env_ids] = 0.0
        if self._fixed_flag is not None:
            self.vel_command_b[env_ids, 0] = float(self._fixed_flag)
        else:
            flag = (
                torch.rand(len(env_ids), device=self.device) < self._handstand_prob
            ).float()
            self.vel_command_b[env_ids, 0] = flag
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = False


@dataclass(kw_only=True)
class HandstandCommandCfg(UniformVelocityCommandCfg):
    class_type: type = HandstandCommand
    handstand_prob: float = 0.5
    fixed_flag: float | None = None

    def build(self, env: ManagerBasedRlEnv) -> HandstandCommand:
        return HandstandCommand(self, env)


# ── Per-env cached kinematics ─────────────────────────────────────────────────
def _get_state(env: ManagerBasedRlEnv) -> dict:
    state = getattr(env, "_handstand_state", None)
    if state is None:
        n = env.num_envs
        dev = env.device
        state = {
            "head_top_z": torch.ones(n, dtype=torch.float32, device=dev),
            "min_foot_z": torch.zeros(n, dtype=torch.float32, device=dev),
            "min_foot_vz": torch.zeros(n, dtype=torch.float32, device=dev),
            "prev_min_foot_z": torch.zeros(n, dtype=torch.float32, device=dev),
            "head_on_ground": torch.zeros(n, dtype=torch.bool, device=dev),
            "non_head_on_ground": torch.zeros(n, dtype=torch.bool, device=dev),
            "both_feet_on_ground": torch.ones(n, dtype=torch.bool, device=dev),
            "non_foot_on_ground": torch.zeros(n, dtype=torch.bool, device=dev),
            "just_reset": torch.ones(n, dtype=torch.bool, device=dev),
            "last_step": -1,
        }
        env._handstand_state = state
    return state


def _sync_state(
    env: ManagerBasedRlEnv,
    asset: Entity,
    asset_name: str = "robot",
) -> dict:
    state = _get_state(env)
    step = int(env.common_step_counter)
    if step == state["last_step"]:
        return state

    head_bid = _head_body_id(env, asset_name)
    head_quat = torch.nan_to_num(asset.data.body_link_quat_w[:, head_bid, :], nan=0.0)
    head_top_local = _cached_vec(env, "head_top_axis", HEAD_TOP_AXIS)
    head_top_w = quat_apply(head_quat, head_top_local)
    head_top_z = head_top_w[:, 2]

    lf_sid, rf_sid = _feet_site_ids(env, asset_name)
    lf_z = torch.nan_to_num(asset.data.site_pos_w[:, lf_sid, 2], nan=0.0)
    rf_z = torch.nan_to_num(asset.data.site_pos_w[:, rf_sid, 2], nan=0.0)
    min_foot_z = torch.minimum(lf_z, rf_z)

    dt = max(float(env.step_dt), 1e-6)
    min_foot_vz = torch.where(
        state["just_reset"],
        torch.zeros_like(min_foot_z),
        (min_foot_z - state["prev_min_foot_z"]) / dt,
    )
    state["prev_min_foot_z"] = min_foot_z.clone()
    state["just_reset"].fill_(False)

    if "head_ground_contact" in env.scene.sensors:
        head_on_ground = (env.scene.sensors["head_ground_contact"].data.found.view(env.num_envs, -1) > 0).any(dim=-1)
    else:
        head_on_ground = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    if "non_head_ground_contact" in env.scene.sensors:
        non_head_on_ground = non_foot_ground_contact(env, sensor_name="non_head_ground_contact")
    else:
        non_head_on_ground = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    if "feet_ground_contact" in env.scene.sensors:
        found = env.scene.sensors["feet_ground_contact"].data.found
        both_feet_on_ground = (found.view(env.num_envs, 2, -1) > 0).any(dim=-1).all(dim=-1)
    else:
        both_feet_on_ground = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    if "non_foot_ground_contact" in env.scene.sensors:
        non_foot_on_ground = non_foot_ground_contact(env, sensor_name="non_foot_ground_contact")
    else:
        non_foot_on_ground = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    state["head_top_z"] = head_top_z
    state["min_foot_z"] = min_foot_z
    state["min_foot_vz"] = min_foot_vz
    state["head_on_ground"] = head_on_ground
    state["non_head_on_ground"] = non_head_on_ground
    state["both_feet_on_ground"] = both_feet_on_ground
    state["non_foot_on_ground"] = non_foot_on_ground
    state["last_step"] = step
    return state


# ── Reset & curriculum events (4-bucket Easy->Hard mix) ───────────────────────
def reset_handstand_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    standing_prob: float = 0.20,
    face_up_prob: float = 0.15,
    face_down_prob: float = 0.15,
    handstand_prob: float = 0.50,
    joint_noise: float = 0.05,
    tilt_noise_rad: float = math.radians(5.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Spawn envs across standing, face-up (supine), face-down (prone), and handstand."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]
    state = _get_state(env)
    n = len(env_ids)
    dev = env.device

    p_sum = max(standing_prob + face_up_prob + face_down_prob + handstand_prob, 1e-6)
    t1 = standing_prob / p_sum
    t2 = t1 + face_up_prob / p_sum
    t3 = t2 + face_down_prob / p_sum
    u = torch.rand(n, device=dev)

    is_stand = u < t1
    is_fu = (u >= t1) & (u < t2)
    is_fd = (u >= t2) & (u < t3)
    is_hs = u >= t3

    sids = _servo_joint_ids(env, asset)
    q_home = asset.data.default_joint_pos[env_ids][:, sids].clone()
    q_servo = q_home.clone()
    hs_pose = _handstand_target_tensor(env).expand(n, -1)
    q_servo[is_hs] = hs_pose[is_hs]

    if joint_noise > 0.0:
        q_servo = q_servo + (torch.rand_like(q_servo) * 2.0 - 1.0) * joint_noise

    j_lim = asset.data.soft_joint_pos_limits[env_ids][:, sids]
    q_servo = torch.clamp(q_servo, j_lim[..., 0], j_lim[..., 1])

    j_adr = asset.data.indexing.joint_q_adr
    v_adr = asset.data.indexing.joint_v_adr
    env.sim.data.qpos[env_ids[:, None], j_adr[sids]] = q_servo
    env.sim.data.qvel[env_ids[:, None], v_adr[sids]] = 0.0

    passive_ids = [i for i, name in enumerate(asset.joint_names) if name.startswith("passive_")]
    if passive_ids:
        p_idx = torch.tensor(passive_ids, dtype=torch.long, device=dev)
        env.sim.data.qpos[env_ids[:, None], j_adr[p_idx]] = 0.0
        env.sim.data.qvel[env_ids[:, None], v_adr[p_idx]] = 0.0

    pitch = torch.zeros(n, device=dev)
    roll = (torch.rand(n, device=dev) * 2.0 - 1.0) * tilt_noise_rad
    if is_stand.any():
        pitch[is_stand] = (torch.rand(int(is_stand.sum()), device=dev) * 2.0 - 1.0) * tilt_noise_rad
    if is_fu.any():
        pitch[is_fu] = -math.pi / 2.0 + (torch.rand(int(is_fu.sum()), device=dev) * 2.0 - 1.0) * tilt_noise_rad
    if is_fd.any():
        pitch[is_fd] = math.pi / 2.0 + (torch.rand(int(is_fd.sum()), device=dev) * 2.0 - 1.0) * tilt_noise_rad
    if is_hs.any():
        pitch[is_hs] = -math.pi + (torch.rand(int(is_hs.sum()), device=dev) * 2.0 - 1.0) * tilt_noise_rad

    q_adr_root = asset.data.indexing.free_joint_q_adr
    v_adr_root = asset.data.indexing.free_joint_v_adr
    cur_quat = env.sim.data.qpos[env_ids[:, None], q_adr_root[3:7]]
    unit_x = torch.tensor((1.0, 0.0, 0.0), dtype=torch.float32, device=dev).unsqueeze(0).expand(n, -1)
    fwd_w = quat_apply(cur_quat, unit_x)
    yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])

    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    q_yaw = torch.stack([cy, torch.zeros_like(cy), torch.zeros_like(cy), sy], dim=-1)
    q_pitch = torch.stack([cp, torch.zeros_like(cp), sp, torch.zeros_like(cp)], dim=-1)
    q_roll = torch.stack([cr, sr, torch.zeros_like(cr), torch.zeros_like(cr)], dim=-1)
    q_root = quat_mul(quat_mul(q_yaw, q_pitch), q_roll)

    env.sim.data.qpos[env_ids[:, None], q_adr_root[3:7]] = q_root
    env.sim.data.qpos[env_ids, q_adr_root[2]] = torch.where(
        is_stand, torch.full((n,), XGODUCK_STAND_Z, device=dev), torch.full((n,), 0.22, device=dev)
    )
    env.sim.data.qvel[env_ids[:, None], v_adr_root] = 0.0
    state["just_reset"][env_ids] = True

    if len(env_ids) == env.num_envs:
        state["last_step"] = -1


def handstand_spawn_mix_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    mix_stages: list[dict],
) -> torch.Tensor:
    """Curriculum updating (standing, face_up, face_down, handstand) spawn mix."""
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    chosen = mix_stages[0]
    for stage in mix_stages:
        if env.common_step_counter >= stage["step"]:
            chosen = stage
    for k in ("standing_prob", "face_up_prob", "face_down_prob", "handstand_prob"):
        event_cfg.params[k] = float(chosen[k])
    return torch.tensor(float(chosen["standing_prob"]), device=env.device)


# ── Asymmetric critic observation (8D) ────────────────────────────────────────
def handstand_critic_state(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Privileged 8D handstand state for the asymmetric critic."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    invert_frac = (0.5 * (pg[:, 2] + 1.0)).clamp(0.0, 1.0)
    return torch.stack(
        [
            cmd_flag,
            invert_frac,
            state["head_top_z"],
            state["head_on_ground"].float(),
            state["non_head_on_ground"].float(),
            state["min_foot_z"],
            state["both_feet_on_ground"].float(),
            state["non_foot_on_ground"].float(),
        ],
        dim=-1,
    )


# ── StandUp-style organic-discovery reward terms ──────────────────────────────
def handstand_upright_linear(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Path-agnostic linear inversion gradient 0.5*(pg_z+1) in [0, 1] (cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    return is_hs * (0.5 * (pg[:, 2] + 1.0)).clamp(0.0, 1.0)


def handstand_rise_velocity(
    env: ManagerBasedRlEnv,
    max_height: float = HANDSTAND_TRUNK_Z + 0.01,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Upward trunk velocity bootstrap out of lying-flat into headstand (cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    lying_or_inv = _smoothstep(pg[:, 2], -0.35, -0.05)
    trunk_z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    below_top = (trunk_z < max_height).float()
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return is_hs * lying_or_inv * below_top * torch.relu(vz).clamp(max=0.6)


def handstand_feet_lift_velocity(
    env: ManagerBasedRlEnv,
    max_foot_z: float = 0.22,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Upward foot velocity bootstrap from lying-flat into inverted stance (cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    lying_or_inv = _smoothstep(pg[:, 2], -0.35, -0.05)
    below_top = (state["min_foot_z"] < max_foot_z).float()
    return is_hs * lying_or_inv * below_top * torch.relu(state["min_foot_vz"]).clamp(max=0.8)


def handstand_head_flat_shaping(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Guide flat head top onto floor once feet lift off ground (blocks tripod hack)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    lying_or_inv = _smoothstep(pg[:, 2], -0.35, -0.05)
    feet_off_floor = _smoothstep(state["min_foot_z"], 0.05, 0.14)
    head_flat = torch.exp(-((state["head_top_z"] + 1.0) / 0.35) ** 2)
    return is_hs * lying_or_inv * feet_off_floor * head_flat


def handstand_balance_composite(
    env: ManagerBasedRlEnv,
    target_height: float = HANDSTAND_TRUNK_Z,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Continuous steady-state annuity ONLY when inverted on head top with feet high (cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    inverted_upright = torch.exp(-((pg[:, 2] - 1.0) / 0.25) ** 2) * torch.exp(
        -(pg[:, 0] ** 2 + pg[:, 1] ** 2) / (0.30 ** 2)
    )
    head_flat = torch.exp(-((state["head_top_z"] + 1.0) / 0.20) ** 2)
    trunk_z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    height_ok = torch.exp(-((trunk_z - target_height) / 0.025) ** 2)
    feet_high = _smoothstep(state["min_foot_z"], 0.16, 0.21)
    head_only = state["head_on_ground"].float() * (1.0 - state["non_head_on_ground"].float())

    return is_hs * inverted_upright * head_flat * height_ok * feet_high * head_only


def handstand_pose_hold(
    env: ManagerBasedRlEnv,
    std: float = 0.45,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Tilt-gated pose tracking (zero during flip so head/legs move freely; cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    inverted_gate = (
        torch.exp(-((pg[:, 2] - 1.0) / 0.35) ** 2)
        * torch.exp(-((state["head_top_z"] + 1.0) / 0.30) ** 2)
        * _smoothstep(state["min_foot_z"], 0.14, 0.20)
    )
    q_out = _servo_output_pos(env, asset, asset_cfg.name)
    target = _handstand_target_tensor(env)
    err_sq = ((q_out - target) ** 2).mean(dim=-1)
    return is_hs * inverted_gate * torch.exp(-err_sq / (std ** 2))


def handstand_stillness(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward calm balance once settled in headstand (cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    inverted_gate = (
        torch.exp(-((pg[:, 2] - 1.0) / 0.28) ** 2)
        * torch.exp(-((state["head_top_z"] + 1.0) / 0.25) ** 2)
        * _smoothstep(state["min_foot_z"], 0.16, 0.21)
        * state["head_on_ground"].float()
        * (1.0 - state["non_head_on_ground"].float())
    )
    lin_v = torch.linalg.vector_norm(torch.nan_to_num(asset.data.root_link_lin_vel_b, nan=0.0), dim=-1)
    ang_v = torch.linalg.vector_norm(torch.nan_to_num(asset.data.root_link_ang_vel_b, nan=0.0), dim=-1)
    j_vel_rms = torch.sqrt((_servo_output_vel(env, asset_cfg.name) ** 2).mean(dim=-1) + 1e-8)
    still = torch.exp(-(lin_v / 0.25) ** 2 - (ang_v / 0.80) ** 2 - (j_vel_rms / 1.5) ** 2)
    return is_hs * inverted_gate * still


def handstand_height_shaping(
    env: ManagerBasedRlEnv,
    target_height: float = HANDSTAND_TRUNK_Z,
    std: float = 0.05,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Smooth trunk height gradient once inverting with feet off floor (cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    gate = _smoothstep(pg[:, 2], 0.3, 0.7) * _smoothstep(state["min_foot_z"], 0.06, 0.16)
    trunk_z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    return is_hs * gate * torch.exp(-((trunk_z - target_height) / std) ** 2)


def handstand_feet_height_shaping(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Strong smooth feet-lift gradient from 2 cm upward (cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    gate = _smoothstep(pg[:, 2], -0.2, 0.3)
    return is_hs * gate * _smoothstep(state["min_foot_z"], 0.02, 0.23)


def handstand_tripod_contact_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize head+feet/trunk tripod camping when cmd == 1 and pg_z > 0."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    past_vert = (pg[:, 2] > 0.0).float()
    tripod = (state["head_on_ground"] & state["non_head_on_ground"]).float()
    return is_hs * past_vert * tripod


def handstand_symmetry(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize left/right leg asymmetry once settled in headstand (cmd == 1)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    inverted_gate = torch.exp(-((pg[:, 2] - 1.0) / 0.35) ** 2) * _smoothstep(state["min_foot_z"], 0.14, 0.20)
    q_out = _servo_output_pos(env, asset, asset_cfg.name)
    diff = q_out[:, _SAGITTAL_LEFT] + q_out[:, _SAGITTAL_RIGHT]
    return is_hs * inverted_gate * (diff ** 2).mean(dim=-1)


def handstand_neck_vertical(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward keeping neck vertical (0°/0°) during inverted hold to minimize lever arm."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    inverted_gate = (
        torch.exp(-((pg[:, 2] - 1.0) / 0.35) ** 2)
        * _smoothstep(state["min_foot_z"], 0.14, 0.20)
    )
    neck_bid = _neck_body_id(env, asset_cfg.name)
    neck_quat = torch.nan_to_num(asset.data.body_link_quat_w[:, neck_bid, :], nan=0.0)
    unit_x = _cached_vec(env, "unit_x", (1.0, 0.0, 0.0))
    neck_vert = quat_apply(neck_quat, unit_x)[:, 2].abs()

    q_out = _servo_output_pos(env, asset, asset_cfg.name)
    neck_err_sq = q_out[:, 5] ** 2 + q_out[:, 6] ** 2
    return is_hs * inverted_gate * (neck_vert ** 2) * torch.exp(-neck_err_sq / (0.28 ** 2))


def handstand_neck_torque_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize neck_pitch/head_pitch/head_roll servo torque during inverted hold."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_hs = (cmd_flag > 0.5).float()

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    inverted_gate = (
        torch.exp(-((pg[:, 2] - 1.0) / 0.35) ** 2)
        * _smoothstep(state["min_foot_z"], 0.14, 0.20)
    )
    tau = torch.nan_to_num(asset.data.actuator_force[:, [5, 6, 8]], nan=0.0)
    return is_hs * inverted_gate * (tau ** 2).sum(dim=-1)


def stand_upright_linear(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Path-agnostic linear upright gradient 0.5*(-pg_z+1) in [0, 1] (cmd == 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_stand = (cmd_flag <= 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    return is_stand * (0.5 * (-pg[:, 2] + 1.0)).clamp(0.0, 1.0)


def stand_rise_velocity(
    env: ManagerBasedRlEnv,
    max_height: float = XGODUCK_STAND_Z + 0.01,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Upward trunk velocity bootstrap from lying/inverted back to stand (cmd == 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_stand = (cmd_flag <= 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    not_inv_or_rising = _smoothstep(-pg[:, 2], -0.35, -0.05)
    trunk_z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    below_top = (trunk_z < max_height).float()
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return is_stand * not_inv_or_rising * below_top * torch.relu(vz).clamp(max=0.6)


def stand_balance_composite(
    env: ManagerBasedRlEnv,
    target_height: float = XGODUCK_STAND_Z,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Continuous steady-state annuity for upright standing on both feet (cmd == 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_stand = (cmd_flag <= 0.5).float()

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    upright = torch.exp(-((pg[:, 2] + 1.0) / 0.25) ** 2) * torch.exp(
        -(pg[:, 0] ** 2 + pg[:, 1] ** 2) / (0.30 ** 2)
    )
    trunk_z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    height_ok = torch.exp(-((trunk_z - target_height) / 0.025) ** 2)

    q_out = _servo_output_pos(env, asset, asset_cfg.name)
    q_home = _servo_default_joint_pos(env, asset)
    leg_err = ((q_out[:, _LEG_JOINTS] - q_home[:, _LEG_JOINTS]) ** 2).mean(dim=-1)
    neck_err = ((q_out[:, _NECK_JOINTS] - q_home[:, _NECK_JOINTS]) ** 2).mean(dim=-1)
    leg_ok = torch.exp(-leg_err / (0.35 ** 2))
    neck_ok = torch.exp(-neck_err / (0.35 ** 2))

    feet_only = state["both_feet_on_ground"].float() * (1.0 - state["non_foot_on_ground"].float())
    return is_stand * upright * height_ok * leg_ok * neck_ok * feet_only


def stand_stillness(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward calm stillness when standing upright (cmd == 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_stand = (cmd_flag <= 0.5).float()

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    upright_gate = (
        torch.exp(-((pg[:, 2] + 1.0) / 0.30) ** 2)
        * state["both_feet_on_ground"].float()
        * (1.0 - state["non_foot_on_ground"].float())
    )
    lin_v = torch.linalg.vector_norm(torch.nan_to_num(asset.data.root_link_lin_vel_b, nan=0.0), dim=-1)
    ang_v = torch.linalg.vector_norm(torch.nan_to_num(asset.data.root_link_ang_vel_b, nan=0.0), dim=-1)
    j_vel_rms = torch.sqrt((_servo_output_vel(env, asset_cfg.name) ** 2).mean(dim=-1) + 1e-8)
    still = torch.exp(-(lin_v / 0.25) ** 2 - (ang_v / 0.80) ** 2 - (j_vel_rms / 1.5) ** 2)
    return is_stand * upright_gate * still


def stand_height_shaping(
    env: ManagerBasedRlEnv,
    target_height: float = XGODUCK_STAND_Z,
    std: float = 0.05,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Smooth trunk height gradient from crouch/sit toward full standing (cmd == 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_stand = (cmd_flag <= 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    gate = _smoothstep(-pg[:, 2], 0.2, 0.6)
    trunk_z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    return is_stand * gate * torch.exp(-((trunk_z - target_height) / std) ** 2)


def stand_pose_shaping(
    env: ManagerBasedRlEnv,
    std: float = 0.50,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Smooth joint-pose gradient toward HOME once upright (cmd == 0)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_stand = (cmd_flag <= 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    gate = _smoothstep(-pg[:, 2], 0.3, 0.7)
    q_out = _servo_output_pos(env, asset, asset_cfg.name)
    q_home = _servo_default_joint_pos(env, asset)
    err_sq = ((q_out - q_home) ** 2).mean(dim=-1)
    return is_stand * gate * torch.exp(-err_sq / (std ** 2))


def stand_head_up_shaping(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward lifting head back up to upright HOME (head_top_z -> +1) when cmd == 0."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _sync_state(env, asset, asset_cfg.name)
    cmd_flag = env.command_manager.get_command(command_name)[:, 0]
    is_stand = (cmd_flag <= 0.5).float()
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    gate = _smoothstep(-pg[:, 2], 0.3, 0.7)
    return is_stand * gate * torch.exp(-((state["head_top_z"] - 1.0) / 0.45) ** 2)


def ang_vel_overspeed_penalty(
    env: ManagerBasedRlEnv,
    limit: float = 4.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Soft quadratic penalty on angular speed above ``limit`` rad/s (introduced late)."""
    asset: Entity = env.scene[asset_cfg.name]
    ang_v = torch.linalg.vector_norm(torch.nan_to_num(asset.data.root_link_ang_vel_b, nan=0.0), dim=-1)
    excess = torch.relu(ang_v - limit)
    return excess * excess
