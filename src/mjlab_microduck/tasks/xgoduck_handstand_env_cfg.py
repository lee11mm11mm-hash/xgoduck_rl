"""XgoDuck Handstand (倒立) task configuration.

Commanded bidirectional policy on flat terrain using the full-contact
HLS1910 + ±1.5° backlash robot model (XGODUCK_STANDUP_ROBOT_CFG):
  - Unified 61D stateless blind actor / asymmetric critic / 14D action layout.
  - Command interface matches SitStand: twist[0] ∈ {0.0 = STAND, 1.0 = HANDSTAND}.
  - Transitions backward: standing -> lie backward onto back -> push up onto
    flat head top -> inverted headstand with naturally slightly bent legs ->
    hold until twist[0] flips back to 0.0 -> recover to upright standing.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.xgoduck_constants import (
    XGODUCK_GETUP_COLLISION,
    XGODUCK_STANDUP_ROBOT_CFG,
    XGODUCK_STAND_Z,
)
from . import mdp as microduck_mdp
from . import xgoduck_handstand_mdp as hs_mdp
from .symmetry import PpoWithSymmetryCfg
from .xgoduck_physics import HEAD_BODIES, configure_xgoduck_physics


EPISODE_LENGTH_S = 12.0
POSTURE_DWELL_S = (5.0, 8.0)

COM_RANDOMIZATION_RANGE = 0.003
HEAD_COM_RANDOMIZATION_RANGE = 0.003
ARMATURE_RANDOMIZATION_RANGE = (0.9, 1.1)
ENCODER_BIAS_RANGE = (-0.015, 0.015)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0
VELOCITY_PUSH_INTERVAL_S = (3.0, 6.0)
VELOCITY_PUSH_RANGE = (-0.18, 0.18)


def make_xgoduck_handstand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the XgoDuck commanded bidirectional Handstand environment config."""
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    non_foot_ground_cfg = ContactSensorCfg(
        name="non_foot_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r".*_collision",
            entity="robot",
            exclude=(r"^(left|right)_foot_collision$",),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
        track_air_time=True,
    )

    head_ground_cfg = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^head_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
        track_air_time=True,
    )

    non_head_ground_cfg = ContactSensorCfg(
        name="non_head_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r".*_collision",
            entity="robot",
            exclude=(r"^head_collision$",),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    cfg = make_velocity_env_cfg()

    robot_cfg = deepcopy(XGODUCK_STANDUP_ROBOT_CFG)
    hs_collision = replace(
        deepcopy(XGODUCK_GETUP_COLLISION),
        condim={r"^(left|right)_foot_collision$|^head_collision$": 3, ".*_collision": 1},
        priority={r"^(left|right)_foot_collision$|^head_collision$": 1},
        friction={r"^(left|right)_foot_collision$|^head_collision$": (0.85,)},
    )
    robot_cfg.collisions = (hs_collision,)
    cfg.scene.entities = {"robot": robot_cfg}
    cfg.scene.sensors = (
        feet_ground_cfg,
        non_foot_ground_cfg,
        head_ground_cfg,
        non_head_ground_cfg,
        self_collision_cfg,
    )
    cfg.viewer.body_name = "trunk_base"

    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.sim.nconmax = 128
    cfg.sim.mujoco.iterations = 20
    cfg.sim.mujoco.ls_iterations = 30

    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── Rewards ───────────────────────────────────────────────────────────────
    for name in (
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
        "upright",
        "soft_landing",
    ):
        cfg.rewards.pop(name, None)

    cfg.rewards["handstand_upright_linear"] = RewardTermCfg(
        func=hs_mdp.handstand_upright_linear,
        weight=1.5,
    )
    cfg.rewards["handstand_rise_velocity"] = RewardTermCfg(
        func=hs_mdp.handstand_rise_velocity,
        weight=0.75,
        params={"max_height": hs_mdp.HANDSTAND_TRUNK_Z + 0.01},
    )
    cfg.rewards["handstand_feet_lift_velocity"] = RewardTermCfg(
        func=hs_mdp.handstand_feet_lift_velocity,
        weight=0.5,
        params={"max_foot_z": 0.22},
    )
    cfg.rewards["handstand_head_flat_shaping"] = RewardTermCfg(
        func=hs_mdp.handstand_head_flat_shaping,
        weight=1.0,
    )
    cfg.rewards["handstand_height_shaping"] = RewardTermCfg(
        func=hs_mdp.handstand_height_shaping,
        weight=2.0,
        params={"target_height": hs_mdp.HANDSTAND_TRUNK_Z, "std": 0.05},
    )
    cfg.rewards["handstand_feet_height_shaping"] = RewardTermCfg(
        func=hs_mdp.handstand_feet_height_shaping,
        weight=3.5,
    )
    cfg.rewards["handstand_tripod_contact_penalty"] = RewardTermCfg(
        func=hs_mdp.handstand_tripod_contact_penalty,
        weight=-1.5,
    )
    cfg.rewards["handstand_balance_composite"] = RewardTermCfg(
        func=hs_mdp.handstand_balance_composite,
        weight=7.0,
        params={"target_height": hs_mdp.HANDSTAND_TRUNK_Z},
    )
    cfg.rewards["handstand_pose_hold"] = RewardTermCfg(
        func=hs_mdp.handstand_pose_hold,
        weight=2.0,
        params={"std": 0.45},
    )
    cfg.rewards["handstand_stillness"] = RewardTermCfg(
        func=hs_mdp.handstand_stillness,
        weight=2.5,
    )
    cfg.rewards["handstand_symmetry"] = RewardTermCfg(
        func=hs_mdp.handstand_symmetry,
        weight=-1.5,
    )
    cfg.rewards["handstand_neck_vertical"] = RewardTermCfg(
        func=hs_mdp.handstand_neck_vertical,
        weight=3.5,
    )
    cfg.rewards["handstand_neck_torque_penalty"] = RewardTermCfg(
        func=hs_mdp.handstand_neck_torque_penalty,
        weight=-1.5,
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torques_l2,
        weight=-2.0e-3,
    )
    cfg.rewards["stand_upright_linear"] = RewardTermCfg(
        func=hs_mdp.stand_upright_linear,
        weight=1.5,
    )
    cfg.rewards["stand_rise_velocity"] = RewardTermCfg(
        func=hs_mdp.stand_rise_velocity,
        weight=0.75,
        params={"max_height": XGODUCK_STAND_Z + 0.01},
    )
    cfg.rewards["stand_height_shaping"] = RewardTermCfg(
        func=hs_mdp.stand_height_shaping,
        weight=2.0,
        params={"target_height": XGODUCK_STAND_Z, "std": 0.05},
    )
    cfg.rewards["stand_pose_shaping"] = RewardTermCfg(
        func=hs_mdp.stand_pose_shaping,
        weight=1.5,
        params={"std": 0.50},
    )
    cfg.rewards["stand_head_up_shaping"] = RewardTermCfg(
        func=hs_mdp.stand_head_up_shaping,
        weight=1.5,
    )
    cfg.rewards["stand_balance_composite"] = RewardTermCfg(
        func=hs_mdp.stand_balance_composite,
        weight=7.0,
        params={"target_height": XGODUCK_STAND_Z},
    )
    cfg.rewards["stand_stillness"] = RewardTermCfg(
        func=hs_mdp.stand_stillness,
        weight=2.5,
    )
    # Zero attempt-tax during discovery (StandUp lesson): introduce late at iter 2000+.
    cfg.rewards["ang_vel_overspeed"] = RewardTermCfg(
        func=hs_mdp.ang_vel_overspeed_penalty,
        weight=0.0,
        params={"limit": 4.5},
    )
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )
    cfg.rewards["action_rate_l2"] = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-0.1,
    )
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torque_rate_l2,
        weight=0.0,
    )
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = 0.0
    cfg.rewards["angular_momentum"].weight = -0.02

    # ── Observations (unified 61D blind actor + privileged critic) ────────────
    cfg.observations["actor"].terms.pop("base_lin_vel", None)
    cfg.observations["actor"].terms.pop("height_scan", None)
    cfg.observations["critic"].terms.pop("foot_height", None)
    cfg.observations["critic"].terms.pop("height_scan", None)

    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )
    if "foot_contact_forces" in cfg.observations["critic"].terms:
        cfg.observations["critic"].terms["foot_contact_forces"].func = microduck_mdp.foot_contact_forces_safe
    if "foot_air_time" in cfg.observations["critic"].terms:
        cfg.observations["critic"].terms["foot_air_time"].func = microduck_mdp.foot_air_time_safe

    cfg.observations["actor"].terms["projected_gravity"] = deepcopy(
        cfg.observations["actor"].terms["projected_gravity"]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    for term_name in ("base_ang_vel", "projected_gravity"):
        term = cfg.observations["actor"].terms[term_name]
        term.delay_min_lag = 0
        term.delay_max_lag = 1
        term.delay_update_period = 64

    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.05, n_max=0.05)
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(n_min=-0.02, n_max=0.02)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.005, n_max=0.005)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    av = cfg.observations["actor"].terms["base_ang_vel"]
    av.func = microduck_mdp.base_ang_vel_imu_misaligned
    av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
    g = cfg.observations["actor"].terms["projected_gravity"]
    g.func = microduck_mdp.projected_gravity_imu_misaligned
    g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term_name in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term_name] = deepcopy(cfg.observations[grp].terms[term_name])
            cfg.observations[grp].terms[term_name].params["asset_cfg"] = deepcopy(passive_excluded)

    cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
    cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
    cfg.observations["critic"].terms["joint_pos"].params["biased"] = False

    for grp in ("actor", "critic"):
        cfg.observations[grp].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[grp].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6},
        )

    cfg.observations["critic"].terms["handstand_state"] = ObservationTermCfg(
        func=hs_mdp.handstand_critic_state,
    )

    # ── Command: twist[0] ∈ {0 = STAND, 1 = HANDSTAND} ────────────────────────
    command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.resampling_time_range = POSTURE_DWELL_S
    command.debug_vis = False
    cfg.commands["twist"] = hs_mdp.HandstandCommandCfg(
        **{
            **vars(command),
            "handstand_prob": 0.5,
            "fixed_flag": 0.0 if play else None,
        }
    )

    # ── Terminations ──────────────────────────────────────────────────────────
    # No fell_over termination: transitions intentionally pass through supine
    # and inverted states.
    cfg.terminations.pop("fell_over", None)
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={
            "sensor_names": (
                feet_ground_cfg.name,
                non_foot_ground_cfg.name,
                head_ground_cfg.name,
                non_head_ground_cfg.name,
            )
        },
    )

    # ── Events ────────────────────────────────────────────────────────────────
    cfg.events.pop("base_com", None)
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.0)
    if play:
        cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)

    cfg.events["reset_handstand_state"] = EventTermCfg(
        func=hs_mdp.reset_handstand_state,
        mode="reset",
        params={
            "standing_prob": 1.0 if play else 0.20,
            "face_up_prob": 0.0 if play else 0.15,
            "face_down_prob": 0.0 if play else 0.15,
            "handstand_prob": 0.0 if play else 0.50,
            "joint_noise": 0.0 if play else 0.05,
            "tilt_noise_rad": 0.0 if play else math.radians(5.0),
        },
    )
    cfg.events["ground_handstand_reset"] = EventTermCfg(
        func=microduck_mdp.reset_root_to_ground,
        mode="reset",
        params={"clearance": 0.0005},
    )
    cfg.events["randomize_com"] = EventTermCfg(
        func=dr.body_ipos,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "operation": "add",
            "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
        },
    )
    cfg.events["randomize_head_com"] = EventTermCfg(
        func=dr.body_ipos,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODIES),
            "operation": "add",
            "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
        },
    )
    cfg.events["randomize_armature"] = EventTermCfg(
        func=dr.joint_armature,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
            "operation": "scale",
            "ranges": ARMATURE_RANDOMIZATION_RANGE,
        },
    )
    cfg.events["randomize_joint_friction"] = EventTermCfg(
        func=microduck_mdp.randomize_bam_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "scale_range": (0.9, 1.1),
        },
    )

    if play:
        cfg.events.pop("push_robot", None)
    else:
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=VELOCITY_PUSH_INTERVAL_S,
            params={
                "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    # ── Curriculum ────────────────────────────────────────────────────────────
    cfg.curriculum.pop("terrain_levels", None)
    cfg.curriculum.pop("command_vel", None)

    if not play:
        cfg.curriculum["handstand_spawn_mix"] = CurriculumTermCfg(
            func=hs_mdp.handstand_spawn_mix_curriculum,
            params={
                "event_name": "reset_handstand_state",
                "mix_stages": [
                    {"step": 0, "standing_prob": 0.20, "face_up_prob": 0.15, "face_down_prob": 0.15, "handstand_prob": 0.50},
                    {"step": 800 * 24, "standing_prob": 0.35, "face_up_prob": 0.15, "face_down_prob": 0.15, "handstand_prob": 0.35},
                    {"step": 1800 * 24, "standing_prob": 0.55, "face_up_prob": 0.10, "face_down_prob": 0.10, "handstand_prob": 0.25},
                ],
            },
        )
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": 1200 * 24, "weight": -0.3},
                {"step": 2000 * 24, "weight": -0.5},
                {"step": 3000 * 24, "weight": -1.0},
            ],
        },
    )
    cfg.curriculum["ang_vel_overspeed_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "ang_vel_overspeed",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 2000 * 24, "weight": -0.3},
                {"step": 3000 * 24, "weight": -0.5},
            ],
        },
    )
    cfg.curriculum["body_ang_vel_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "body_ang_vel",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 2000 * 24, "weight": -0.05},
            ],
        },
    )
    cfg.curriculum["joint_torque_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "joint_torque_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 800 * 24, "weight": -1.0e-4},
                {"step": 2000 * 24, "weight": -2.0e-4},
            ],
        },
    )
    cfg.curriculum["com_range"] = CurriculumTermCfg(
        func=microduck_mdp.com_range_curriculum,
        params={
            "event_name": "randomize_com",
            "range_stages": [
                {"step": 0, "range": 0.003},
                {"step": 800 * 24, "range": 0.007},
                {"step": 1800 * 24, "range": 0.012},
            ],
        },
    )
    cfg.curriculum["head_com_range"] = CurriculumTermCfg(
        func=microduck_mdp.com_range_curriculum,
        params={
            "event_name": "randomize_head_com",
            "range_stages": [
                {"step": 0, "range": 0.003},
                {"step": 800 * 24, "range": 0.006},
                {"step": 1800 * 24, "range": 0.008},
            ],
        },
    )
    if not play:
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=microduck_mdp.push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
                    {"step": 1500 * 24, "velocity_range": {"x": (-0.10, 0.10), "y": (-0.10, 0.10)}},
                    {"step": 2500 * 24, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
                ],
            },
        )

    cfg = configure_xgoduck_physics(cfg)
    # Apply after configure_xgoduck_physics so head_collision friction isn't
    # overwritten by the shared walk foot_friction defaults.
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
        "left_foot_collision",
        "right_foot_collision",
        "head_collision",
    )
    cfg.events["foot_friction"].params["ranges"] = (0.6, 1.2)
    return cfg


XgoduckHandstandRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=None,
    ),
    logger="tensorboard",
    experiment_name="xgoduck_handstand",
    run_name="xgoduck",
    upload_model=False,
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=4_000,
)
