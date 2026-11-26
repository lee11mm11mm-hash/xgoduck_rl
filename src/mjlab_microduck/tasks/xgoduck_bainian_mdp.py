"""MDP terms and episodic state machine for XgoDuck Bainian (standing deep bow)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, wrap_to_pi

from mjlab_microduck.robot.xgoduck_constants import XGODUCK_STAND_Z
from .kick_ground_contact import non_foot_ground_contact
from .mdp import (
    _servo_default_joint_pos,
    joint_pos_rel_backlash,
    joint_vel_rel_backlash,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


# ── Timing & bow-depth parameters (verified on XgoDuck HLS1910 + backlash) ──
HOLD_DURATION_S = 0.70
RISE_RAMP_S = 1.25
MAX_DESCENT_RATE = 0.78  # 1 / 0.78 ≈ 1.28 s optimal descent
HOLD_DEPTH_LO = 0.75
HOLD_DEPTH_HI = 0.85

TRUNK_PITCH_START_RAD = math.radians(5.0)
TRUNK_PITCH_TARGET_RAD = math.radians(35.0)
TRUNK_PITCH_OVER_LO = math.radians(45.0)
TRUNK_PITCH_OVER_HI = math.radians(55.0)

NECK_PITCH_START_RAD = math.radians(15.0)
NECK_PITCH_TARGET_RAD = math.radians(-35.0)

BEAK_DOWN_START_RAD = math.radians(10.0)
BEAK_DOWN_TARGET_RAD = math.radians(70.0)
BEAK_OVER_LO = math.radians(85.0)
BEAK_OVER_HI = math.radians(100.0)

# Verified unit gravity vector in both left_foot and right_foot site frames
# when XgoDuck stands with soles flat on level ground (5° hip-roll stance).
XGODUCK_FOOT_FLAT_GRAV = (0.9962, 0.0, 0.0872)

# Canonical 14-servo indices (matching _servo_joint_ids order).
_LEG_JOINTS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
_NECK_JOINTS = (5, 6, 7, 8)
_SAGITTAL_LEFT = (2, 3, 4)
_SAGITTAL_RIGHT = (11, 12, 13)

# Soft pose guidance at full bow (used with wide std so CoM balance stays free).
BOW_GUIDE_POSE: dict[int, float] = {
    0: 0.0,                 # left_hip_yaw
    1: -0.0873,             # left_hip_roll
    2: -math.radians(72.0), # left_hip_pitch
    3: math.radians(10.0),  # left_knee
    4: math.radians(64.0),  # left_ankle
    5: math.radians(-38.0), # neck_pitch
    6: math.radians(-12.0), # head_pitch
    7: 0.0,                 # head_yaw
    8: 0.0,                 # head_roll
    9: 0.0,                 # right_hip_yaw
    10: 0.0873,             # right_hip_roll
    11: math.radians(72.0), # right_hip_pitch
    12: -math.radians(10.0),# right_knee
    13: -math.radians(64.0),# right_ankle
}

# Post-bow proud standing head target: +10° taller than HOME on neck/head
# pitch so the stateless MLP cleanly separates post-bow stand from t=0 HOME.
POST_STAND_HEAD_RAD = (
    math.radians(30.0),
    math.radians(30.0),
    0.0,
    0.0,
)

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_DEFAULT_FEET_SITE_CFG = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))


def _smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    span = max(hi - lo, 1e-6)
    t = torch.clamp((x - lo) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _servo_asset_cfg(env: ManagerBasedRlEnv, asset_name: str = "robot") -> SceneEntityCfg:
    cache = env.__dict__.setdefault("_bainian_servo_cfg_cache", {})
    cfg = cache.get(asset_name)
    if cfg is None:
        cfg = SceneEntityCfg(asset_name, joint_names=(r"^(?!passive_).*",))
        cfg.resolve(env.scene)
        cache[asset_name] = cfg
    return cfg


def _mouth_site_id(env: ManagerBasedRlEnv, asset_name: str = "robot") -> int:
    cache = env.__dict__.setdefault("_bainian_mouth_sid_cache", {})
    sid = cache.get(asset_name)
    if sid is None:
        cfg = SceneEntityCfg(asset_name, site_names=("mouth_tip",))
        cfg.resolve(env.scene)
        sid = int(cfg.site_ids[0])
        cache[asset_name] = sid
    return sid


def _cached_vec(env: ManagerBasedRlEnv, key: str, values: tuple[float, ...]) -> torch.Tensor:
    cache = env.__dict__.setdefault("_bainian_vec_cache", {})
    vec = cache.get(key)
    if vec is None or vec.shape[0] != env.num_envs or vec.device != env.device:
        vec = torch.tensor(values, dtype=torch.float32, device=env.device).unsqueeze(0).expand(env.num_envs, -1)
        cache[key] = vec
    return vec


def _servo_output_pos(env: ManagerBasedRlEnv, asset: Entity, asset_name: str = "robot") -> torch.Tensor:
    cfg = _servo_asset_cfg(env, asset_name)
    q_rel = joint_pos_rel_backlash(env, biased=False, asset_cfg=cfg)
    return torch.nan_to_num(q_rel + _servo_default_joint_pos(env, asset), nan=0.0)


def _servo_output_vel(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
    cfg = _servo_asset_cfg(env, asset_name)
    return torch.nan_to_num(joint_vel_rel_backlash(env, asset_cfg=cfg), nan=0.0)


def _bow_guide_tensor(env: ManagerBasedRlEnv) -> torch.Tensor:
    cache = env.__dict__.setdefault("_bainian_guide_cache", {})
    tensor = cache.get("guide")
    if tensor is None or tensor.device != env.device:
        vals = [BOW_GUIDE_POSE[i] for i in range(14)]
        tensor = torch.tensor(vals, dtype=torch.float32, device=env.device).unsqueeze(0)
        cache["guide"] = tensor
    return tensor


def _post_head_tensor(env: ManagerBasedRlEnv) -> torch.Tensor:
    cache = env.__dict__.setdefault("_bainian_guide_cache", {})
    tensor = cache.get("post_head")
    if tensor is None or tensor.device != env.device:
        tensor = torch.tensor(POST_STAND_HEAD_RAD, dtype=torch.float32, device=env.device).unsqueeze(0)
        cache["post_head"] = tensor
    return tensor


def _bainian_state(env: ManagerBasedRlEnv) -> dict:
    state = getattr(env, "_bainian_state", None)
    if state is None:
        n = env.num_envs
        dev = env.device
        zeros = torch.zeros(n, dtype=torch.float32, device=dev)
        state = {
            "elapsed_s": zeros.clone(),
            "depth": zeros.clone(),
            "d_raw": zeros.clone(),
            "max_depth": zeros.clone(),
            "paid_depth": zeros.clone(),
            "hold_s": zeros.clone(),
            "paid_hold_s": zeros.clone(),
            "hold_done": torch.zeros(n, dtype=torch.bool, device=dev),
            "return_elapsed_s": zeros.clone(),
            "bow_exit_pitch": torch.full((n,), TRUNK_PITCH_TARGET_RAD, dtype=torch.float32, device=dev),
            "bow_exit_neck": torch.full((n,), NECK_PITCH_TARGET_RAD, dtype=torch.float32, device=dev),
            "bow_exit_head": torch.full((n,), math.radians(-12.0), dtype=torch.float32, device=dev),
            "trunk_pitch": zeros.clone(),
            "beak_down": zeros.clone(),
            "neck_pitch": torch.full((n,), math.radians(20.0), dtype=torch.float32, device=dev),
            "head_pitch": torch.full((n,), math.radians(20.0), dtype=torch.float32, device=dev),
            "both_feet": torch.ones(n, dtype=torch.bool, device=dev),
            "spawn_xy": torch.zeros((n, 2), dtype=torch.float32, device=dev),
            "spawn_yaw": zeros.clone(),
            "last_step": -1,
        }
        env._bainian_state = state
    return state


def _compute_bow_kinematics(
    env: ManagerBasedRlEnv, asset: Entity, asset_name: str = "robot",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    trunk_pitch = torch.atan2(pg[:, 0], -pg[:, 2])

    unit_x = _cached_vec(env, "unit_x", (1.0, 0.0, 0.0))
    mouth_sid = _mouth_site_id(env, asset_name)
    mouth_quat = torch.nan_to_num(asset.data.site_quat_w[:, mouth_sid, :], nan=0.0)
    m_dir_w = quat_apply(mouth_quat, unit_x)

    root_quat = torch.nan_to_num(asset.data.root_link_quat_w, nan=0.0)
    t_fwd_w = quat_apply(root_quat, unit_x)
    t_fwd_xy = t_fwd_w[:, :2]
    t_fwd_norm = torch.linalg.vector_norm(t_fwd_xy, dim=-1, keepdim=True).clamp_min(1e-6)
    t_fwd_xy = t_fwd_xy / t_fwd_norm

    down = -m_dir_w[:, 2]
    fwd = (m_dir_w[:, :2] * t_fwd_xy).sum(dim=-1)
    beak_down = torch.atan2(down, fwd)

    q_out = _servo_output_pos(env, asset, asset_name)
    neck_pitch = q_out[:, 5]
    head_pitch = q_out[:, 6]

    d_trunk = ((trunk_pitch - TRUNK_PITCH_START_RAD) / (TRUNK_PITCH_TARGET_RAD - TRUNK_PITCH_START_RAD)).clamp(0.0, 1.0)
    d_neck = ((NECK_PITCH_START_RAD - neck_pitch) / (NECK_PITCH_START_RAD - NECK_PITCH_TARGET_RAD)).clamp(0.0, 1.0)
    d_beak_raw = ((beak_down - BEAK_DOWN_START_RAD) / (BEAK_DOWN_TARGET_RAD - BEAK_DOWN_START_RAD)).clamp(0.0, 1.0)
    beak_not_over = _smoothstep(BEAK_OVER_HI - beak_down, 0.0, BEAK_OVER_HI - BEAK_OVER_LO)
    d_beak = d_beak_raw * beak_not_over
    d_head = 0.5 * d_neck + 0.5 * d_beak

    d_raw = (
        0.4 * 0.5 * (d_trunk + d_head)
        + 0.6 * (torch.sqrt((d_trunk * d_head).clamp_min(0.0) + 1e-8) - 1e-4)
    ).clamp(0.0, 1.0)

    over_pitch_ok = _smoothstep(TRUNK_PITCH_OVER_HI - trunk_pitch, 0.0, TRUNK_PITCH_OVER_HI - TRUNK_PITCH_OVER_LO)
    sagittal_ok = _smoothstep(0.25 - pg[:, 1].abs(), 0.0, 0.15)

    if "feet_ground_contact" in env.scene.sensors:
        found = env.scene.sensors["feet_ground_contact"].data.found
        both_feet = (found.view(env.num_envs, 2, -1) > 0).any(dim=-1).all(dim=-1)
    else:
        both_feet = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    if "non_foot_ground_contact" in env.scene.sensors:
        no_nonfoot = ~non_foot_ground_contact(env, sensor_name="non_foot_ground_contact")
    else:
        no_nonfoot = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    d_valid = d_raw * over_pitch_ok * sagittal_ok * both_feet.float() * no_nonfoot.float()
    return d_valid, d_raw, trunk_pitch, beak_down, neck_pitch, head_pitch, both_feet


def reset_bainian_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Reset the Bainian episode state machine and record spawn XY / yaw."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]
    state = _bainian_state(env)

    state["elapsed_s"][env_ids] = 0.0
    state["depth"][env_ids] = 0.0
    state["d_raw"][env_ids] = 0.0
    state["max_depth"][env_ids] = 0.0
    state["paid_depth"][env_ids] = 0.0
    state["hold_s"][env_ids] = 0.0
    state["paid_hold_s"][env_ids] = 0.0
    state["hold_done"][env_ids] = False
    state["return_elapsed_s"][env_ids] = 0.0
    state["bow_exit_pitch"][env_ids] = TRUNK_PITCH_TARGET_RAD
    state["bow_exit_neck"][env_ids] = NECK_PITCH_TARGET_RAD
    state["bow_exit_head"][env_ids] = math.radians(-12.0)
    state["trunk_pitch"][env_ids] = 0.0
    state["beak_down"][env_ids] = 0.0
    state["neck_pitch"][env_ids] = math.radians(20.0)
    state["head_pitch"][env_ids] = math.radians(20.0)
    state["both_feet"][env_ids] = True

    # Read post-set_ground_state root pose directly from qpos because
    # sim.forward() runs only after all reset events finish.
    q_adr = asset.data.indexing.free_joint_q_adr
    q_xy = env.sim.data.qpos[env_ids][:, q_adr[:2]]
    q_quat = env.sim.data.qpos[env_ids][:, q_adr[3:7]]
    unit_x = torch.tensor((1.0, 0.0, 0.0), dtype=torch.float32, device=env.device).unsqueeze(0).expand(len(env_ids), -1)
    fwd_w = quat_apply(q_quat, unit_x)
    spawn_yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])

    state["spawn_xy"][env_ids] = q_xy
    state["spawn_yaw"][env_ids] = spawn_yaw

    if len(env_ids) == env.num_envs:
        state["last_step"] = -1


def _update_bainian_state(env: ManagerBasedRlEnv, asset: Entity, asset_name: str = "robot") -> dict:
    """Step-guarded update of the Bainian state machine (called by reward terms)."""
    state = _bainian_state(env)
    step = int(env.common_step_counter)
    if step == state["last_step"]:
        return state

    dt = float(env.step_dt)
    state["elapsed_s"] = state["elapsed_s"] + dt

    d_valid, d_raw, trunk_pitch, beak_down, neck_pitch, head_pitch, both_feet = _compute_bow_kinematics(
        env, asset, asset_name=asset_name,
    )
    state["depth"] = d_valid
    state["d_raw"] = d_raw
    state["trunk_pitch"] = trunk_pitch
    state["beak_down"] = beak_down
    state["neck_pitch"] = neck_pitch
    state["head_pitch"] = head_pitch
    state["both_feet"] = both_feet

    hold_done = state["hold_done"]
    not_done = ~hold_done

    state["max_depth"] = torch.where(not_done, torch.maximum(state["max_depth"], d_valid), state["max_depth"])

    in_hold = _smoothstep(d_valid, HOLD_DEPTH_LO, HOLD_DEPTH_HI)
    omega_sq = torch.nan_to_num(asset.data.root_link_ang_vel_b, nan=0.0).square().sum(dim=-1)
    dq_sq = _servo_output_vel(env, asset_name).square().mean(dim=-1)
    stillness = torch.exp(-omega_sq / (0.6 ** 2)) * torch.exp(-dq_sq / (1.0 ** 2))

    new_hold_s = (state["hold_s"] + in_hold * stillness * dt).clamp(max=HOLD_DURATION_S)
    state["hold_s"] = torch.where(not_done, new_hold_s, state["hold_s"])

    newly_done = not_done & (state["hold_s"] >= HOLD_DURATION_S - 1e-6)
    if newly_done.any():
        exit_pitch = trunk_pitch.clamp(math.radians(26.0), math.radians(44.0))
        exit_neck = neck_pitch.clamp(math.radians(-48.0), math.radians(-22.0))
        exit_head = head_pitch.clamp(math.radians(-35.0), math.radians(25.0))
        state["bow_exit_pitch"] = torch.where(newly_done, exit_pitch, state["bow_exit_pitch"])
        state["bow_exit_neck"] = torch.where(newly_done, exit_neck, state["bow_exit_neck"])
        state["bow_exit_head"] = torch.where(newly_done, exit_head, state["bow_exit_head"])

    hold_done = hold_done | newly_done
    state["hold_done"] = hold_done
    state["return_elapsed_s"] = torch.where(
        hold_done & ~newly_done,
        state["return_elapsed_s"] + dt,
        state["return_elapsed_s"],
    )

    return_ramp = (state["return_elapsed_s"] / RISE_RAMP_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.85, 1.0)

    log = env.extras.setdefault("log", {})
    log["Metrics/bainian_max_depth"] = state["max_depth"].mean()
    log["Metrics/bainian_hold_s"] = state["hold_s"].mean()
    log["Metrics/bainian_hold_done_rate"] = hold_done.float().mean()
    log["Metrics/bainian_settled_rate"] = (settled_gate > 0.99).float().mean()
    log["Metrics/bainian_trunk_pitch_deg"] = torch.rad2deg(trunk_pitch).mean()
    log["Metrics/bainian_beak_down_deg"] = torch.rad2deg(beak_down).mean()

    state["last_step"] = step
    return state


def bainian_privileged_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Strictly read-only 6D critic observation of Bainian state-machine progress."""
    state = _bainian_state(env)
    return_ramp = (state["return_elapsed_s"] / RISE_RAMP_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.85, 1.0)
    obs = torch.stack(
        (
            state["depth"],
            state["max_depth"],
            (state["hold_s"] / HOLD_DURATION_S).clamp(0.0, 1.0),
            state["hold_done"].float(),
            return_ramp,
            settled_gate,
        ),
        dim=-1,
    )
    return torch.nan_to_num(obs, nan=0.0)


def bainian_descent_progress(
    env: ManagerBasedRlEnv,
    max_rate: float = MAX_DESCENT_RATE,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Rate-capped monotonic bow-depth progress reward."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _update_bainian_state(env, asset, asset_cfg.name)
    dt = float(env.step_dt)
    max_depth = state["max_depth"]
    paid = state["paid_depth"]
    delta = (max_depth - paid).clamp(min=0.0, max=max_rate * dt)
    state["paid_depth"] = torch.maximum(paid, max_depth)
    return torch.nan_to_num(delta / max(dt, 1e-6), nan=0.0)


def bainian_hold_progress(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Monotonic hold-duration progress reward at the bottom of the bow."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _update_bainian_state(env, asset, asset_cfg.name)
    dt = float(env.step_dt)
    hold_s = state["hold_s"]
    paid = state["paid_hold_s"]
    delta = (hold_s - paid).clamp(min=0.0)
    state["paid_hold_s"] = torch.maximum(paid, hold_s)
    return torch.nan_to_num(delta / max(dt, 1e-6), nan=0.0)


def bainian_bow_guidance(
    env: ManagerBasedRlEnv,
    std: float = 0.45,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Wide Gaussian guidance toward the balanced full-bow pose before hold_done."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _update_bainian_state(env, asset, asset_cfg.name)
    q_out = _servo_output_pos(env, asset, asset_cfg.name)
    guide = _bow_guide_tensor(env)
    err_sq = (q_out - guide).square().mean(dim=-1)
    pose_score = torch.exp(-err_sq / (std ** 2))
    gate = (~state["hold_done"]).float() * (0.25 + 0.75 * state["d_raw"])
    return torch.nan_to_num(gate * pose_score, nan=0.0)


def bainian_return_track(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Smooth time-slewed return trajectory tracking after hold_done latches."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _update_bainian_state(env, asset, asset_cfg.name)

    return_ramp = (state["return_elapsed_s"] / RISE_RAMP_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.85, 1.0)
    s = 0.5 - 0.5 * torch.cos(math.pi * return_ramp)

    tp_tgt = (1.0 - s) * state["bow_exit_pitch"]
    pitch_score = torch.exp(-((state["trunk_pitch"] - tp_tgt) / 0.14).square())

    post_head = _post_head_tensor(env)
    neck_tgt = state["bow_exit_neck"] + s * (post_head[:, 0] - state["bow_exit_neck"])
    head_tgt = state["bow_exit_head"] + s * (post_head[:, 1] - state["bow_exit_head"])
    head_err_sq = 0.5 * (
        (state["neck_pitch"] - neck_tgt).square()
        + (state["head_pitch"] - head_tgt).square()
    )
    head_score = torch.exp(-head_err_sq / (0.25 ** 2))

    q_out = _servo_output_pos(env, asset, asset_cfg.name)
    q_def = _servo_default_joint_pos(env, asset)
    leg_err_sq = (q_out[:, _LEG_JOINTS] - q_def[:, _LEG_JOINTS]).square().mean(dim=-1)
    leg_score = (0.3 + 0.7 * s) * torch.exp(-leg_err_sq / (0.40 ** 2))

    gate = state["hold_done"].float() * (1.0 - settled_gate) * state["both_feet"].float()
    score = 0.45 * pitch_score + 0.35 * head_score + 0.20 * leg_score
    return torch.nan_to_num(gate * score, nan=0.0)


def bainian_stand_composite(
    env: ManagerBasedRlEnv,
    target_height: float = XGODUCK_STAND_Z,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Multiplicative post-bow standing annuity unlocked after return ramp completes."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _update_bainian_state(env, asset, asset_cfg.name)

    return_ramp = (state["return_elapsed_s"] / RISE_RAMP_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.85, 1.0)

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    upright = torch.exp(-(pg[:, 0].square() + pg[:, 1].square()) / (0.18 ** 2))

    trunk_z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2], nan=0.0)
    height = torch.exp(-((trunk_z - target_height) / 0.020).square())

    q_out = _servo_output_pos(env, asset, asset_cfg.name)
    q_def = _servo_default_joint_pos(env, asset)
    legs_home = torch.exp(-(q_out[:, _LEG_JOINTS] - q_def[:, _LEG_JOINTS]).square().mean(dim=-1) / (0.22 ** 2))
    head_post = torch.exp(-(q_out[:, _NECK_JOINTS] - _post_head_tensor(env)).square().mean(dim=-1) / (0.18 ** 2))

    val = settled_gate * upright * height * legs_home * head_post * state["both_feet"].float()
    return torch.nan_to_num(val, nan=0.0)


def bainian_stand_stillness(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Post-bow stillness reward once settled in the upright post-bow stance."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _update_bainian_state(env, asset, asset_cfg.name)

    return_ramp = (state["return_elapsed_s"] / RISE_RAMP_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.85, 1.0)

    pg = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    upright = torch.exp(-(pg[:, 0].square() + pg[:, 1].square()) / (0.18 ** 2))
    omega_sq = torch.nan_to_num(asset.data.root_link_ang_vel_b, nan=0.0).square().sum(dim=-1)
    dq_sq = _servo_output_vel(env, asset_cfg.name).square().mean(dim=-1)
    still = torch.exp(-omega_sq / (0.35 ** 2)) * torch.exp(-dq_sq / (0.50 ** 2))

    return torch.nan_to_num(settled_gate * upright * still, nan=0.0)


def xgoduck_feet_flat_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_FEET_SITE_CFG,
) -> torch.Tensor:
    """Penalize foot-sole tilt relative to XgoDuck's level-sole site gravity."""
    asset: Entity = env.scene[asset_cfg.name]
    gravity_w_n = F.normalize(torch.nan_to_num(asset.data.gravity_vec_w, nan=0.0), dim=-1)
    target = _cached_vec(env, "foot_flat_grav", XGODUCK_FOOT_FLAT_GRAV)
    foot_quats = torch.nan_to_num(asset.data.site_quat_w[:, asset_cfg.site_ids, :], nan=0.0)
    penalty = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    for i in range(foot_quats.shape[1]):
        proj = quat_apply_inverse(foot_quats[:, i, :], gravity_w_n)
        penalty = penalty + (proj - target).square().sum(dim=-1)
    return torch.nan_to_num(penalty, nan=0.0)


def lateral_gravity_abs(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Absolute lateral gravity component |gy| (use with negative weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    gy = torch.nan_to_num(asset.data.projected_gravity_b[:, 1], nan=0.0)
    return gy.abs()


def bilateral_leg_symmetry_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize left-right asymmetry in sagittal leg pitch angles (hip/knee/ankle)."""
    q_rel = torch.nan_to_num(
        joint_pos_rel_backlash(env, biased=False, asset_cfg=_servo_asset_cfg(env, asset_cfg.name)),
        nan=0.0,
    )
    asym = q_rel[:, _SAGITTAL_LEFT] + q_rel[:, _SAGITTAL_RIGHT]
    return asym.square().sum(dim=-1)


def bow_overspeed_penalty(
    env: ManagerBasedRlEnv,
    max_pitch_rate: float = 1.2,
    max_neck_vel: float = 1.8,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize jerky trunk pitch or neck angular velocities above gentle caps."""
    asset: Entity = env.scene[asset_cfg.name]
    omega_y = torch.nan_to_num(asset.data.root_link_ang_vel_b[:, 1], nan=0.0)
    pitch_excess = (omega_y.abs() - max_pitch_rate).clamp_min(0.0).square()
    dq_neck = _servo_output_vel(env, asset_cfg.name)[:, _NECK_JOINTS]
    neck_excess = (dq_neck.abs() - max_neck_vel).clamp_min(0.0).square().sum(dim=-1)
    return torch.nan_to_num(pitch_excess + neck_excess, nan=0.0)


def base_xy_yaw_drift_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize horizontal XY displacement and yaw drift from the reset pose."""
    asset: Entity = env.scene[asset_cfg.name]
    state = _bainian_state(env)
    pos_xy = torch.nan_to_num(asset.data.root_link_pos_w[:, :2], nan=0.0)
    xy_err = torch.linalg.vector_norm(pos_xy - state["spawn_xy"], dim=-1)
    yaw_err = wrap_to_pi(torch.nan_to_num(asset.data.heading_w, nan=0.0) - state["spawn_yaw"]).abs()
    return torch.nan_to_num(xy_err + 0.1 * yaw_err, nan=0.0)


def servo_deviation_l1_backlash(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 deviation from default pose using physical output angles (servo + backlash)."""
    q_rel = joint_pos_rel_backlash(env, biased=False, asset_cfg=asset_cfg)
    return torch.nan_to_num(q_rel.abs().sum(dim=-1), nan=0.0)
