"""MDP terms and episodic state machine for XgoDuck HeadFlick (前拱 / 上挑).

Episodic workflow on a single fluid trajectory (一气呵成):
  1. Dip behind ball: bend hips/knees/neck so ``mouth_tip`` drops to ~3–5 cm
     above the floor cleanly behind the 70 mm / 15 g ball without bumping it
     early or touching the floor with non-foot geoms.
  2. Leg micro-push + rapid ``neck_pitch`` / ``head_pitch`` forward-upward
     flick: strike the ball along ``+X`` and slightly loft it upward.
  3. Seamless follow-through rise: flow immediately from the flick straight
     into upright standing (``POST_STAND_HEAD_RAD = (+30°, +30°)`` chin-up
     separation for the stateless 61D MLP) and settle calmly on both feet.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, wrap_to_pi

from mjlab_microduck.robot.xgoduck_constants import XGODUCK_STAND_Z
from . import mdp as microduck_mdp
from .kick_ground_contact import non_foot_ground_contact
from .xgoduck_bainian_mdp import (
    POST_STAND_HEAD_RAD,
    _LEG_JOINTS,
    _NECK_JOINTS,
    _smoothstep,
    bilateral_leg_symmetry_l2,
    lateral_gravity_abs,
    servo_deviation_l1_backlash,
    xgoduck_feet_flat_penalty,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


# ── Ball geometry & verified XgoDuck HeadFlick kinematic targets ──────────────
BALL_OFFSET_X = 0.192
BALL_OFFSET_Y = 0.0
BALL_RADIUS = 0.035

# Target dip: mouth_tip at ~3–5 cm off the floor cleanly behind the ball.
DIP_MOUTH_Z_TARGET = 0.036
DIP_READY_Z_MAX = 0.048
DIP_READY_BEHIND_MIN = 0.025
MAX_DIP_RATE = 1.5

TARGET_BALL_SPEED = 1.25
MAX_BALL_SPEED = 2.0

# Immediate seamless rise upon head-ball impact (zero post-hit pause).
RISE_DURATION_S = 0.65

# Soft pose guidance for the balanced deep dip (canonical 14-servo indices).
DIP_GUIDE_POSE: dict[int, float] = {
    0: 0.0,                  # left_hip_yaw
    1: -math.radians(5.0),   # left_hip_roll
    2: -math.radians(70.0),  # left_hip_pitch
    3: math.radians(12.0),   # left_knee
    4: math.radians(65.0),   # left_ankle
    5: math.radians(-60.0),  # neck_pitch
    6: math.radians(-5.0),   # head_pitch (keeps forehead/brow clear above floor)
    7: 0.0,                  # head_yaw
    8: 0.0,                  # head_roll
    9: 0.0,                  # right_hip_yaw
    10: math.radians(5.0),   # right_hip_roll
    11: math.radians(70.0),  # right_hip_pitch
    12: -math.radians(12.0), # right_knee
    13: -math.radians(65.0), # right_ankle
}

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_DEFAULT_BALL_CFG = SceneEntityCfg("ball")


def _find_site_id(env: ManagerBasedRlEnv, short_name: str) -> int:
    mj_model = env.sim.mj_model
    for i in range(mj_model.nsite):
        name = mj_model.site(i).name or ""
        if name == short_name or name.endswith(f"/{short_name}"):
            return i
    raise KeyError(f"Site '{short_name}' not found in MuJoCo model")


def _ensure_hf_cache(env: ManagerBasedRlEnv) -> dict:
    cache = getattr(env, "_hf_cache", None)
    if cache is not None:
        return cache

    robot: Entity = env.scene["robot"]
    dev = env.device
    servo_cfg = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    servo_cfg.resolve(env.scene)

    mouth_site_id = _find_site_id(env, "mouth_tip")
    dip_guide = torch.tensor(
        [DIP_GUIDE_POSE[i] for i in range(14)], dtype=torch.float32, device=dev
    ).unsqueeze(0)
    post_head = torch.tensor(
        POST_STAND_HEAD_RAD, dtype=torch.float32, device=dev
    ).unsqueeze(0)
    grav_target = torch.tensor((0.0, 0.0, -1.0), dtype=torch.float32, device=dev).unsqueeze(0)

    cache = {
        "servo_cfg": servo_cfg,
        "mouth_site_id": mouth_site_id,
        "dip_guide": dip_guide,
        "post_head": post_head,
        "grav_target": grav_target,
        "prev_mouth_w": env.sim.data.site_xpos[:, mouth_site_id, :].clone(),
        "mouth_vel_w": torch.zeros((env.num_envs, 3), dtype=torch.float32, device=dev),
        "prev_mouth_step": -1,
    }
    env._hf_cache = cache
    return cache


def _ensure_hf_state(env: ManagerBasedRlEnv) -> dict:
    state = getattr(env, "_hf_state", None)
    if state is not None:
        return state

    n = env.num_envs
    dev = env.device
    zeros = torch.zeros(n, dtype=torch.float32, device=dev)
    fwd = torch.zeros((n, 2), dtype=torch.float32, device=dev)
    fwd[:, 0] = 1.0
    left = torch.zeros((n, 2), dtype=torch.float32, device=dev)
    left[:, 1] = 1.0

    state = {
        "elapsed_s": zeros.clone(),
        "spawn_xy": torch.zeros((n, 2), dtype=torch.float32, device=dev),
        "spawn_yaw": zeros.clone(),
        "spawn_fwd_xy": fwd,
        "spawn_left_xy": left,
        "mouth_z": torch.full((n,), 0.22, dtype=torch.float32, device=dev),
        "min_mouth_z": torch.full((n,), 0.30, dtype=torch.float32, device=dev),
        "dip_depth": zeros.clone(),
        "max_dip_depth": zeros.clone(),
        "paid_dip_depth": zeros.clone(),
        "dip_ready": torch.zeros(n, dtype=torch.bool, device=dev),
        "head_hit": torch.zeros(n, dtype=torch.bool, device=dev),
        "foot_hit_first": torch.zeros(n, dtype=torch.bool, device=dev),
        "hit_dip_quality": zeros.clone(),
        "time_since_hit": zeros.clone(),
        "hit_trunk_pitch": torch.full((n,), math.radians(35.0), dtype=torch.float32, device=dev),
        "hit_trunk_z": torch.full((n,), XGODUCK_STAND_Z, dtype=torch.float32, device=dev),
        "hit_neck_pitch": torch.full((n,), math.radians(-25.0), dtype=torch.float32, device=dev),
        "hit_head_pitch": torch.full((n,), math.radians(-70.0), dtype=torch.float32, device=dev),
        "peak_launch_score": zeros.clone(),
        "paid_launch_score": zeros.clone(),
        "peak_loft_score": zeros.clone(),
        "paid_loft_score": zeros.clone(),
        "max_ball_loft_m": zeros.clone(),
        "both_feet": torch.ones(n, dtype=torch.bool, device=dev),
        "last_step": -1,
    }
    env._hf_state = state
    return state


def _servo_output_pos(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
    cache = _ensure_hf_cache(env)
    q_rel = microduck_mdp.joint_pos_rel_backlash(env, biased=False, asset_cfg=cache["servo_cfg"])
    return torch.nan_to_num(q_rel + microduck_mdp._servo_default_joint_pos(env, asset), nan=0.0)


def _servo_output_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    cache = _ensure_hf_cache(env)
    return torch.nan_to_num(
        microduck_mdp.joint_vel_rel_backlash(env, asset_cfg=cache["servo_cfg"]),
        nan=0.0,
    )


def _sensor_touched(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    data = env.scene.sensors[sensor_name].data
    touched = data.found > 0
    if hasattr(data, "current_contact_time") and data.current_contact_time is not None:
        touched = touched | (data.current_contact_time > 0)
    if hasattr(data, "last_contact_time") and data.last_contact_time is not None:
        touched = touched | (data.last_contact_time > 0)
    return touched.flatten(start_dim=1).any(dim=-1)


def _mouth_world_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    cache = _ensure_hf_cache(env)
    step = int(env.common_step_counter)
    if cache["prev_mouth_step"] != step:
        mouth_w = env.sim.data.site_xpos[:, cache["mouth_site_id"], :]
        vel = (mouth_w - cache["prev_mouth_w"]) / max(float(env.step_dt), 1e-6)
        fresh = env.episode_length_buf <= 1
        vel = torch.where(fresh.unsqueeze(-1), torch.zeros_like(vel), vel)
        cache["mouth_vel_w"] = torch.nan_to_num(vel, nan=0.0)
        cache["prev_mouth_w"] = mouth_w.clone()
        cache["prev_mouth_step"] = step
    return cache["mouth_vel_w"]


def reset_head_flick_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Reset the HeadFlick episode state machine and record spawn pose / heading."""
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        ids = env_ids.to(env.device, dtype=torch.long)
    if len(ids) == 0:
        return

    state = _ensure_hf_state(env)
    cache = _ensure_hf_cache(env)
    robot: Entity = env.scene[asset_cfg.name]

    state["elapsed_s"][ids] = 0.0
    state["mouth_z"][ids] = 0.22
    state["min_mouth_z"][ids] = 0.30
    state["dip_depth"][ids] = 0.0
    state["max_dip_depth"][ids] = 0.0
    state["paid_dip_depth"][ids] = 0.0
    state["dip_ready"][ids] = False
    state["head_hit"][ids] = False
    state["foot_hit_first"][ids] = False
    state["hit_dip_quality"][ids] = 0.0
    state["time_since_hit"][ids] = 0.0
    state["hit_trunk_pitch"][ids] = math.radians(35.0)
    state["hit_trunk_z"][ids] = XGODUCK_STAND_Z
    state["hit_neck_pitch"][ids] = math.radians(-25.0)
    state["hit_head_pitch"][ids] = math.radians(-70.0)
    state["peak_launch_score"][ids] = 0.0
    state["paid_launch_score"][ids] = 0.0
    state["peak_loft_score"][ids] = 0.0
    state["paid_loft_score"][ids] = 0.0
    state["max_ball_loft_m"][ids] = 0.0
    state["both_feet"][ids] = True

    # Read post-set_ground_state root pose directly from qpos because
    # sim.forward() runs only after all reset events complete.
    q_adr = robot.indexing.free_joint_q_adr
    q_xy = env.sim.data.qpos[ids][:, q_adr[:2]]
    q_quat = env.sim.data.qpos[ids][:, q_adr[3:7]]
    unit_x = torch.tensor((1.0, 0.0, 0.0), dtype=torch.float32, device=env.device).unsqueeze(0).expand(len(ids), -1)
    fwd_w = quat_apply(q_quat, unit_x)
    spawn_yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
    cos_y, sin_y = torch.cos(spawn_yaw), torch.sin(spawn_yaw)

    state["spawn_xy"][ids] = q_xy
    state["spawn_yaw"][ids] = spawn_yaw
    state["spawn_fwd_xy"][ids, 0] = cos_y
    state["spawn_fwd_xy"][ids, 1] = sin_y
    state["spawn_left_xy"][ids, 0] = -sin_y
    state["spawn_left_xy"][ids, 1] = cos_y

    cache["prev_mouth_w"][ids] = env.sim.data.site_xpos[ids, cache["mouth_site_id"], :]

    if len(ids) == env.num_envs:
        state["last_step"] = -1
        cache["prev_mouth_step"] = -1


def _update_hf_state(env: ManagerBasedRlEnv) -> dict:
    """Step-guarded update of the HeadFlick state machine."""
    state = _ensure_hf_state(env)
    step = int(env.common_step_counter)
    if state["last_step"] == step:
        return state

    cache = _ensure_hf_cache(env)
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene["ball"]
    dt = float(env.step_dt)

    fresh = env.episode_length_buf <= 0
    state["elapsed_s"] = state["elapsed_s"] + dt

    # Refresh mouth velocity once for this step.
    _mouth_world_vel(env)

    env_origin_z = env.scene.terrain.env_origins[:, 2]
    mouth_w = env.sim.data.site_xpos[:, cache["mouth_site_id"], :]
    mouth_z = torch.nan_to_num(mouth_w[:, 2] - env_origin_z, nan=0.22)
    ball_w = torch.nan_to_num(ball.data.root_link_pos_w, nan=0.0)
    ball_vel_w = torch.nan_to_num(ball.data.root_link_lin_vel_w, nan=0.0)

    if "feet_ground_contact" in env.scene.sensors:
        found = env.scene.sensors["feet_ground_contact"].data.found
        both_feet = (found.view(env.num_envs, 2, -1) > 0).any(dim=-1).all(dim=-1)
    else:
        both_feet = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    if "non_foot_ground_contact" in env.scene.sensors:
        no_nonfoot = ~non_foot_ground_contact(env, sensor_name="non_foot_ground_contact")
    else:
        no_nonfoot = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    foot_now = _sensor_touched(env, "foot_ball_contact") & ~fresh
    head_now = _sensor_touched(env, "head_ball_contact") & ~fresh

    delta_xy = ball_w[:, :2] - mouth_w[:, :2]
    mouth_behind_ball = (delta_xy * state["spawn_fwd_xy"]).sum(dim=-1)
    mouth_lat_err = (delta_xy * state["spawn_left_xy"]).sum(dim=-1).abs()

    z_excess = (mouth_z - DIP_MOUTH_Z_TARGET).clamp_min(0.0)
    z_score = torch.exp(-((z_excess / 0.024) ** 2)) * _smoothstep(mouth_z, 0.014, 0.025)
    behind_score = _smoothstep(mouth_behind_ball, 0.020, 0.055) * torch.exp(-((mouth_lat_err / 0.06) ** 2))
    dip_depth = (z_score * behind_score * both_feet.float() * no_nonfoot.float()).clamp(0.0, 1.0)

    state["mouth_z"] = mouth_z
    state["dip_depth"] = dip_depth
    state["both_feet"] = both_feet

    not_hit = ~state["head_hit"]
    state["min_mouth_z"] = torch.where(not_hit, torch.minimum(state["min_mouth_z"], mouth_z), state["min_mouth_z"])
    state["max_dip_depth"] = torch.where(
        not_hit, torch.maximum(state["max_dip_depth"], dip_depth), state["max_dip_depth"]
    )
    ready_now = (
        (mouth_z <= DIP_READY_Z_MAX)
        & (mouth_behind_ball >= DIP_READY_BEHIND_MIN)
        & both_feet
        & no_nonfoot
    )
    state["dip_ready"] |= ready_now & not_hit

    # Advance timer on already-hit envs before latching new impacts this step.
    already_hit = state["head_hit"] & ~fresh
    state["time_since_hit"] = torch.where(
        already_hit, state["time_since_hit"] + dt, state["time_since_hit"]
    )

    state["foot_hit_first"] |= foot_now & ~state["head_hit"]
    newly_hit = head_now & ~state["head_hit"] & ~state["foot_hit_first"]

    if newly_hit.any():
        pg = torch.nan_to_num(robot.data.projected_gravity_b, nan=0.0)
        trunk_pitch = torch.atan2(pg[:, 0], -pg[:, 2])
        trunk_z = torch.nan_to_num(robot.data.root_link_pos_w[:, 2] - env_origin_z, nan=XGODUCK_STAND_Z)
        q_out = _servo_output_pos(env, robot)
        neck_pitch = q_out[:, 5]
        head_pitch = q_out[:, 6]

        state["hit_dip_quality"] = torch.where(newly_hit, state["max_dip_depth"], state["hit_dip_quality"])
        state["hit_trunk_pitch"] = torch.where(
            newly_hit, trunk_pitch.clamp(math.radians(10.0), math.radians(55.0)), state["hit_trunk_pitch"]
        )
        state["hit_trunk_z"] = torch.where(
            newly_hit, trunk_z.clamp(0.08, XGODUCK_STAND_Z), state["hit_trunk_z"]
        )
        state["hit_neck_pitch"] = torch.where(
            newly_hit, neck_pitch.clamp(math.radians(-90.0), math.radians(30.0)), state["hit_neck_pitch"]
        )
        state["hit_head_pitch"] = torch.where(
            newly_hit, head_pitch.clamp(math.radians(-105.0), math.radians(30.0)), state["hit_head_pitch"]
        )

    state["head_hit"] |= newly_hit

    valid_hit = state["head_hit"] & ~state["foot_hit_first"]
    ball_loft_m = (ball_w[:, 2] - env_origin_z - BALL_RADIUS).clamp_min(0.0)
    loft_h = ((ball_loft_m - 0.001) / 0.020).clamp(0.0, 1.0)
    loft_v = (ball_vel_w[:, 2] / 0.35).clamp(0.0, 1.0)
    loft_score = (0.45 * loft_h + 0.55 * loft_v) * valid_hit.float()
    state["peak_loft_score"] = torch.maximum(state["peak_loft_score"], loft_score)
    state["max_ball_loft_m"] = torch.where(
        valid_hit, torch.maximum(state["max_ball_loft_m"], ball_loft_m), state["max_ball_loft_m"]
    )

    ball_fwd_vel = (ball_vel_w[:, :2] * state["spawn_fwd_xy"]).sum(dim=-1)
    return_ramp = (state["time_since_hit"] / RISE_DURATION_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.75, 1.0) * valid_hit.float()

    log = env.extras.setdefault("log", {})
    log["Metrics/head_flick_min_mouth_z"] = state["min_mouth_z"].mean()
    log["Metrics/head_flick_max_dip_depth"] = state["max_dip_depth"].mean()
    log["Metrics/head_flick_dip_ready_rate"] = state["dip_ready"].float().mean()
    log["Metrics/head_flick_hit_rate"] = valid_hit.float().mean()
    log["Metrics/head_flick_foot_foul_rate"] = state["foot_hit_first"].float().mean()
    log["Metrics/head_flick_ball_fwd_vel"] = ball_fwd_vel.mean()
    log["Metrics/head_flick_peak_ball_loft_m"] = state["max_ball_loft_m"].mean()
    log["Metrics/head_flick_settled_rate"] = (settled_gate > 0.99).float().mean()

    state["last_step"] = step
    return state


def head_flick_dip_progress(
    env: ManagerBasedRlEnv,
    max_rate: float = MAX_DIP_RATE,
) -> torch.Tensor:
    """Rate-capped monotonic dip-depth progress reward (mouth to ~3–5 cm behind ball)."""
    state = _update_hf_state(env)
    dt = float(env.step_dt)
    max_d = state["max_dip_depth"]
    paid = state["paid_dip_depth"]
    delta = (max_d - paid).clamp(min=0.0, max=max_rate * dt)
    state["paid_dip_depth"] = torch.maximum(paid, max_d)
    gate = (~state["foot_hit_first"]).float()
    return torch.nan_to_num(gate * delta / max(dt, 1e-6), nan=0.0)


def head_flick_dip_guidance(
    env: ManagerBasedRlEnv,
    std: float = 0.45,
) -> torch.Tensor:
    """Wide Gaussian pose guidance toward balanced deep dip before dip_ready / hit."""
    state = _update_hf_state(env)
    cache = _ensure_hf_cache(env)
    robot: Entity = env.scene["robot"]
    q_out = _servo_output_pos(env, robot)
    err_sq = (q_out - cache["dip_guide"]).square().mean(dim=-1)
    pose_score = torch.exp(-err_sq / (std ** 2))
    gate = (~state["dip_ready"] & ~state["head_hit"] & ~state["foot_hit_first"]).float()
    return torch.nan_to_num(gate * pose_score, nan=0.0)


def head_flick_strike_drive(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Bridge from ready dip into fast forward-upward head strike on the ball."""
    state = _update_hf_state(env)
    cache = _ensure_hf_cache(env)
    ball: Entity = env.scene["ball"]

    mouth_w = env.sim.data.site_xpos[:, cache["mouth_site_id"], :]
    ball_w = torch.nan_to_num(ball.data.root_link_pos_w, nan=0.0)

    # Target slightly behind and below ball center to promote scoop/upward flick.
    tgt_w = ball_w.clone()
    tgt_w[:, 0] -= 0.025 * state["spawn_fwd_xy"][:, 0]
    tgt_w[:, 1] -= 0.025 * state["spawn_fwd_xy"][:, 1]
    tgt_w[:, 2] = env.scene.terrain.env_origins[:, 2] + BALL_RADIUS - 0.005

    dist = torch.linalg.vector_norm(tgt_w - mouth_w, dim=-1)
    prox = torch.exp(-dist / 0.08)

    mouth_vel = _mouth_world_vel(env)
    v_fwd = (mouth_vel[:, :2] * state["spawn_fwd_xy"]).sum(dim=-1)
    v_up = mouth_vel[:, 2]
    v_flick = (0.45 * v_fwd + 0.55 * v_up).clamp(0.0, 1.5)

    q_vel = _servo_output_vel(env)
    whip_up = ((q_vel[:, 5] - q_vel[:, 6]) / 8.0).clamp(0.0, 1.0)

    active = (state["dip_ready"] & ~state["head_hit"] & ~state["foot_hit_first"]).float()
    return torch.nan_to_num(active * (prox + 0.45 * v_flick + 0.35 * whip_up), nan=0.0)


def head_flick_ball_launch(
    env: ManagerBasedRlEnv,
    target_speed: float = TARGET_BALL_SPEED,
    max_speed: float = MAX_BALL_SPEED,
) -> torch.Tensor:
    """One-time monotonic impulse reward for launching the ball forward (no static annuity)."""
    state = _update_hf_state(env)
    ball: Entity = env.scene["ball"]

    vel_xy = torch.nan_to_num(ball.data.root_link_lin_vel_w[:, :2], nan=0.0)
    v_fwd = (vel_xy * state["spawn_fwd_xy"]).sum(dim=-1)
    v_lat = (vel_xy * state["spawn_left_xy"]).sum(dim=-1)
    speed_xy = torch.linalg.vector_norm(vel_xy, dim=-1)

    fwd_norm = (v_fwd / max(target_speed, 1e-6)).clamp(0.0, 1.0)
    overshoot = 0.8 * (speed_xy - max_speed).clamp(0.0, 2.0)
    lat_pen = 0.20 * v_lat.abs() * (v_fwd > 0.1).float()

    valid_hit = (state["head_hit"] & ~state["foot_hit_first"]).float()
    dip_mult = 0.15 + 0.85 * state["hit_dip_quality"]
    launch_score = (valid_hit * dip_mult * (fwd_norm - overshoot - lat_pen)).clamp(0.0, 1.0)

    state["peak_launch_score"] = torch.maximum(state["peak_launch_score"], launch_score)
    peak = state["peak_launch_score"]
    paid = state["paid_launch_score"]
    delta = (peak - paid).clamp_min(0.0)
    state["paid_launch_score"] = torch.maximum(paid, peak)
    return torch.nan_to_num(delta / max(float(env.step_dt), 1e-6), nan=0.0)


def head_flick_ball_loft(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Monotonic one-time progress reward for popping/lofting the ball upward."""
    state = _update_hf_state(env)
    dt = float(env.step_dt)
    peak = state["peak_loft_score"]
    paid = state["paid_loft_score"]
    delta = (peak - paid).clamp_min(0.0)
    state["paid_loft_score"] = torch.maximum(paid, peak)

    valid_hit = (state["head_hit"] & ~state["foot_hit_first"]).float()
    dip_mult = 0.15 + 0.85 * state["hit_dip_quality"]
    return torch.nan_to_num(valid_hit * dip_mult * delta / max(dt, 1e-6), nan=0.0)


def head_flick_foot_foul_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalty indicator if a foot touches the ball before a valid head strike."""
    state = _update_hf_state(env)
    foot_now = _sensor_touched(env, "foot_ball_contact")
    return (state["foot_hit_first"] | foot_now).float()


def head_flick_seamless_rise(
    env: ManagerBasedRlEnv,
    target_height: float = XGODUCK_STAND_Z,
) -> torch.Tensor:
    """Additive follow-through rise rewarding direct upward progress toward upright stand."""
    state = _update_hf_state(env)
    cache = _ensure_hf_cache(env)
    robot: Entity = env.scene["robot"]

    return_ramp = (state["time_since_hit"] / RISE_DURATION_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.75, 1.0)

    pg = torch.nan_to_num(robot.data.projected_gravity_b, nan=0.0)
    trunk_pitch = torch.atan2(pg[:, 0], -pg[:, 2])
    pitch_score = torch.exp(-(trunk_pitch / 0.35).square())

    trunk_z = torch.nan_to_num(
        robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=target_height,
    )
    height_score = torch.exp(-((trunk_z - target_height) / 0.040).square())

    q_out = _servo_output_pos(env, robot)
    q_def = microduck_mdp._servo_default_joint_pos(env, robot)
    head_err_sq = (q_out[:, _NECK_JOINTS] - cache["post_head"]).square().mean(dim=-1)
    head_score = torch.exp(-head_err_sq / (0.60 ** 2))

    leg_err_sq = (q_out[:, _LEG_JOINTS] - q_def[:, _LEG_JOINTS]).square().mean(dim=-1)
    leg_score = torch.exp(-leg_err_sq / (0.55 ** 2))

    valid_hit = (state["head_hit"] & ~state["foot_hit_first"]).float()
    gate = valid_hit * (1.0 - settled_gate) * state["both_feet"].float()
    score = 0.25 * pitch_score + 0.30 * height_score + 0.25 * head_score + 0.20 * leg_score
    return torch.nan_to_num(gate * score, nan=0.0)


def head_flick_stand_shaping(
    env: ManagerBasedRlEnv,
    target_height: float = XGODUCK_STAND_Z,
) -> torch.Tensor:
    """Smooth additive post-hit standing gradient gated by height so crouching cannot farm."""
    state = _update_hf_state(env)
    cache = _ensure_hf_cache(env)
    robot: Entity = env.scene["robot"]

    return_ramp = (state["time_since_hit"] / RISE_DURATION_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.75, 1.0)

    pg = torch.nan_to_num(robot.data.projected_gravity_b, nan=0.0)
    upright_w = torch.exp(-(pg[:, 0].square() + pg[:, 1].square()) / (0.30 ** 2))

    trunk_z = torch.nan_to_num(
        robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    height_w = torch.exp(-((trunk_z - target_height) / 0.035).square())
    mouth_w = torch.exp(-((0.19 - state["mouth_z"]).clamp_min(0.0) / 0.055).square())

    q_out = _servo_output_pos(env, robot)
    q_def = microduck_mdp._servo_default_joint_pos(env, robot)
    legs_w = torch.exp(
        -(q_out[:, _LEG_JOINTS] - q_def[:, _LEG_JOINTS]).square().mean(dim=-1) / (0.40 ** 2)
    )
    head_w = torch.exp(
        -(q_out[:, _NECK_JOINTS] - cache["post_head"]).square().mean(dim=-1) / (0.45 ** 2)
    )

    valid_hit = (state["head_hit"] & ~state["foot_hit_first"]).float()
    score = (
        0.30 * height_w
        + 0.20 * mouth_w
        + 0.20 * (height_w * upright_w)
        + 0.15 * legs_w
        + 0.15 * (height_w * head_w)
    )
    return torch.nan_to_num(valid_hit * settled_gate * state["both_feet"].float() * score, nan=0.0)


def head_flick_post_crouch_penalty(
    env: ManagerBasedRlEnv,
    target_height: float = XGODUCK_STAND_Z,
) -> torch.Tensor:
    """Penalize remaining crouched or head-tucked after the post-hit rise window completes."""
    state = _update_hf_state(env)
    cache = _ensure_hf_cache(env)
    robot: Entity = env.scene["robot"]

    return_ramp = (state["time_since_hit"] / RISE_DURATION_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.75, 1.0)

    trunk_z = torch.nan_to_num(
        robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    z_def = ((target_height - 0.008) - trunk_z).clamp_min(0.0) / 0.04
    mouth_def = (0.195 - state["mouth_z"]).clamp_min(0.0) / 0.06

    q_out = _servo_output_pos(env, robot)
    head_err = (q_out[:, _NECK_JOINTS] - cache["post_head"]).abs().mean(dim=-1)
    head_def = (head_err - 0.15).clamp_min(0.0) / 0.50

    valid_hit = (state["head_hit"] & ~state["foot_hit_first"]).float()
    return torch.nan_to_num(valid_hit * settled_gate * (z_def + mouth_def + head_def), nan=0.0)


def head_flick_stand_composite(
    env: ManagerBasedRlEnv,
    target_height: float = XGODUCK_STAND_Z,
) -> torch.Tensor:
    """Post-rise standing annuity with +30° chin-up separation for stateless 61D MLP."""
    state = _update_hf_state(env)
    cache = _ensure_hf_cache(env)
    robot: Entity = env.scene["robot"]

    return_ramp = (state["time_since_hit"] / RISE_DURATION_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.75, 1.0)

    pg = torch.nan_to_num(robot.data.projected_gravity_b, nan=0.0)
    upright = torch.exp(-(pg[:, 0].square() + pg[:, 1].square()) / (0.18 ** 2))

    trunk_z = torch.nan_to_num(
        robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    height = torch.exp(-((trunk_z - target_height) / 0.025).square())

    q_out = _servo_output_pos(env, robot)
    q_def = microduck_mdp._servo_default_joint_pos(env, robot)
    legs_home = torch.exp(-(q_out[:, _LEG_JOINTS] - q_def[:, _LEG_JOINTS]).square().mean(dim=-1) / (0.28 ** 2))
    head_post = torch.exp(-(q_out[:, _NECK_JOINTS] - cache["post_head"]).square().mean(dim=-1) / (0.25 ** 2))

    valid_hit = (state["head_hit"] & ~state["foot_hit_first"]).float()
    val = valid_hit * settled_gate * upright * height * legs_home * head_post * state["both_feet"].float()
    return torch.nan_to_num(val, nan=0.0)


def head_flick_stand_stillness(
    env: ManagerBasedRlEnv,
    target_height: float = XGODUCK_STAND_Z,
) -> torch.Tensor:
    """Post-recovery stillness reward gated on upright standing height and legs."""
    state = _update_hf_state(env)
    robot: Entity = env.scene["robot"]

    return_ramp = (state["time_since_hit"] / RISE_DURATION_S).clamp(0.0, 1.0)
    settled_gate = _smoothstep(return_ramp, 0.75, 1.0)

    pg = torch.nan_to_num(robot.data.projected_gravity_b, nan=0.0)
    upright = torch.exp(-(pg[:, 0].square() + pg[:, 1].square()) / (0.18 ** 2))

    trunk_z = torch.nan_to_num(
        robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    height = torch.exp(-((trunk_z - target_height) / 0.030).square())

    q_out = _servo_output_pos(env, robot)
    q_def = microduck_mdp._servo_default_joint_pos(env, robot)
    legs_home = torch.exp(
        -(q_out[:, _LEG_JOINTS] - q_def[:, _LEG_JOINTS]).square().mean(dim=-1) / (0.30 ** 2)
    )

    omega_sq = torch.nan_to_num(robot.data.root_link_ang_vel_b, nan=0.0).square().sum(dim=-1)
    dq_sq = _servo_output_vel(env).square().mean(dim=-1)
    still = torch.exp(-omega_sq / (0.35 ** 2)) * torch.exp(-dq_sq / (0.50 ** 2))

    valid_hit = (state["head_hit"] & ~state["foot_hit_first"]).float()
    val = valid_hit * settled_gate * state["both_feet"].float() * upright * height * legs_home * still
    return torch.nan_to_num(val, nan=0.0)


def head_flick_base_drift_l1(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize horizontal XY displacement and yaw drift from the reset pose."""
    state = _ensure_hf_state(env)
    robot: Entity = env.scene["robot"]
    pos_xy = torch.nan_to_num(robot.data.root_link_pos_w[:, :2], nan=0.0)
    xy_err = torch.linalg.vector_norm(pos_xy - state["spawn_xy"], dim=-1)
    yaw_err = wrap_to_pi(torch.nan_to_num(robot.data.heading_w, nan=0.0) - state["spawn_yaw"]).abs()
    return torch.nan_to_num(xy_err + 0.1 * yaw_err, nan=0.0)


def head_flick_privileged_state(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ball_cfg: SceneEntityCfg = _DEFAULT_BALL_CFG,
) -> torch.Tensor:
    """Strictly read-only 8D critic vector: mouth->ball in base (3) + phase state (5)."""
    state = _ensure_hf_state(env)
    cache = _ensure_hf_cache(env)
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_cfg.name]

    mouth_w = env.sim.data.site_xpos[:, cache["mouth_site_id"], :]
    delta_w = torch.nan_to_num(ball.data.root_link_pos_w - mouth_w, nan=0.0)
    delta_b = quat_apply_inverse(robot.data.root_link_quat_w, delta_w)
    return_ramp = (state["time_since_hit"] / RISE_DURATION_S).clamp(0.0, 1.0)

    phase = torch.stack(
        (
            state["dip_depth"],
            state["dip_ready"].float(),
            state["head_hit"].float(),
            state["foot_hit_first"].float(),
            return_ramp,
        ),
        dim=-1,
    )
    return torch.nan_to_num(torch.cat((delta_b, phase), dim=-1), nan=0.0)


__all__ = [
    "BALL_OFFSET_X",
    "BALL_OFFSET_Y",
    "BALL_RADIUS",
    "DIP_GUIDE_POSE",
    "DIP_MOUTH_Z_TARGET",
    "MAX_BALL_SPEED",
    "MAX_DIP_RATE",
    "POST_STAND_HEAD_RAD",
    "RISE_DURATION_S",
    "TARGET_BALL_SPEED",
    "bilateral_leg_symmetry_l2",
    "head_flick_ball_launch",
    "head_flick_ball_loft",
    "head_flick_base_drift_l1",
    "head_flick_dip_guidance",
    "head_flick_dip_progress",
    "head_flick_foot_foul_penalty",
    "head_flick_post_crouch_penalty",
    "head_flick_privileged_state",
    "head_flick_seamless_rise",
    "head_flick_stand_composite",
    "head_flick_stand_shaping",
    "head_flick_stand_stillness",
    "head_flick_strike_drive",
    "lateral_gravity_abs",
    "reset_head_flick_state",
    "servo_deviation_l1_backlash",
    "xgoduck_feet_flat_penalty",
]
