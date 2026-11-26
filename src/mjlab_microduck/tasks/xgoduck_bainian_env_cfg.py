"""XgoDuck Bainian (standing deep bow) task configuration.

Episodic policy on flat terrain using the full-contact HLS1910 + ±1.5° backlash
robot model (XGODUCK_STANDUP_ROBOT_CFG):
  - Starts standing upright at XGODUCK_STAND_Z with small joint/tilt noise.
  - Triggered with the unified all-zero 13D command (same 61D stateless MLP
    actor layout as Velocity / BallKick / Roulade).
  - Performs one deliberate deep standing bow (~1.3 s down, ~0.7 s hold,
    ~1.25 s smooth rise) while keeping both feet planted and flat on the floor,
    then settles into a slightly taller post-bow upright stand (neck/head +30°)
    so the stateless policy cleanly stays put instead of re-triggering.
"""

from copy import deepcopy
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
    XGODUCK_STANDUP_ROBOT_CFG,
    XGODUCK_STAND_Z,
)
from . import mdp as microduck_mdp
from . import xgoduck_bainian_mdp as bainian_mdp
from .kick_ground_contact import failure_event_cost, non_foot_ground_contact
from .symmetry import PpoWithSymmetryCfg
from .xgoduck_physics import HEAD_BODIES, configure_xgoduck_physics


EPISODE_LENGTH_S = 5.0

COM_RANDOMIZATION_RANGE = 0.003
HEAD_COM_RANDOMIZATION_RANGE = 0.003
ARMATURE_RANDOMIZATION_RANGE = (0.9, 1.1)
ENCODER_BIAS_RANGE = (-0.015, 0.015)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0
VELOCITY_PUSH_INTERVAL_S = (3.0, 6.0)
VELOCITY_PUSH_RANGE = (-0.15, 0.15)


def make_xgoduck_bainian_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the XgoDuck standing deep-bow (Bainian) environment configuration."""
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

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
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

    cfg = make_velocity_env_cfg()

    cfg.scene.entities = {"robot": deepcopy(XGODUCK_STANDUP_ROBOT_CFG)}
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, non_foot_ground_cfg)
    cfg.viewer.body_name = "trunk_base"

    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.sim.nconmax = 64
    cfg.sim.mujoco.iterations = 12
    cfg.sim.mujoco.ls_iterations = 20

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

    cfg.rewards["bainian_descent_progress"] = RewardTermCfg(
        func=bainian_mdp.bainian_descent_progress,
        weight=8.0,
        params={"max_rate": bainian_mdp.MAX_DESCENT_RATE},
    )
    cfg.rewards["bainian_hold_progress"] = RewardTermCfg(
        func=bainian_mdp.bainian_hold_progress,
        weight=10.0,
    )
    cfg.rewards["bainian_bow_guidance"] = RewardTermCfg(
        func=bainian_mdp.bainian_bow_guidance,
        weight=1.5,
        params={"std": 0.45},
    )
    cfg.rewards["bainian_return_track"] = RewardTermCfg(
        func=bainian_mdp.bainian_return_track,
        weight=7.0,
    )
    cfg.rewards["bainian_stand_composite"] = RewardTermCfg(
        func=bainian_mdp.bainian_stand_composite,
        weight=6.0,
        params={"target_height": XGODUCK_STAND_Z},
    )
    cfg.rewards["bainian_stand_stillness"] = RewardTermCfg(
        func=bainian_mdp.bainian_stand_stillness,
        weight=3.0,
    )

    # Foot grounding, balance, symmetry, and failure penalty.
    cfg.rewards["feet_grounded"] = RewardTermCfg(
        func=microduck_mdp.feet_grounded_reward,
        weight=1.5,
        params={"sensor_name": feet_ground_cfg.name},
    )
    cfg.rewards["feet_flat"] = RewardTermCfg(
        func=bainian_mdp.xgoduck_feet_flat_penalty,
        weight=-3.0,
        params={"asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))},
    )
    cfg.rewards["lateral_gravity"] = RewardTermCfg(
        func=bainian_mdp.lateral_gravity_abs,
        weight=-2.0,
    )
    cfg.rewards["bilateral_leg_symmetry"] = RewardTermCfg(
        func=bainian_mdp.bilateral_leg_symmetry_l2,
        weight=-2.0,
    )
    cfg.rewards["hip_yaw_roll_hold"] = RewardTermCfg(
        func=bainian_mdp.servo_deviation_l1_backlash,
        weight=-3.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=("left_hip_yaw", "right_hip_yaw", "left_hip_roll", "right_hip_roll"),
            ),
        },
    )
    cfg.rewards["head_yaw_roll_hold"] = RewardTermCfg(
        func=bainian_mdp.servo_deviation_l1_backlash,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=("head_yaw", "head_roll"),
            ),
        },
    )
    cfg.rewards["base_drift"] = RewardTermCfg(
        func=bainian_mdp.base_xy_yaw_drift_l1,
        weight=-2.0,
    )
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )
    cfg.rewards["failure"] = RewardTermCfg(
        func=failure_event_cost,
        weight=-20.0,
    )

    # Regularization.
    cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.2)
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_action_rate_l2, weight=-0.1,
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torques_l2, weight=-2.0e-3,
    )
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["bow_overspeed"] = RewardTermCfg(
        func=bainian_mdp.bow_overspeed_penalty,
        weight=-1.0,
        params={"max_pitch_rate": 1.2, "max_neck_vel": 1.8},
    )

    # ── Observations (unified 61D actor layout + privileged critic) ───────────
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

    cfg.observations["critic"].terms["bainian_state"] = ObservationTermCfg(
        func=bainian_mdp.bainian_privileged_state,
    )

    # ── Command (all-zero / near-zero 3D twist slot) ──────────────────────────
    command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    if play:
        command.ranges.lin_vel_x = (0.0, 0.0)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)
    else:
        command.ranges.lin_vel_x = (-0.01, 0.01)
        command.ranges.lin_vel_y = (-0.01, 0.01)
        command.ranges.ang_vel_z = (-0.05, 0.05)
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))

    # ── Terminations ──────────────────────────────────────────────────────────
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(70.0)
    cfg.terminations["non_foot_ground_contact"] = TerminationTermCfg(
        func=non_foot_ground_contact,
    )
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": (feet_ground_cfg.name, non_foot_ground_cfg.name)},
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
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
        "left_foot_collision",
        "right_foot_collision",
    )
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.0)
    cfg.events["reset_robot_joints"].params["position_range"] = (
        (0.0, 0.0) if play else (-0.05, 0.05)
    )
    cfg.events["set_ground_state"] = EventTermCfg(
        func=microduck_mdp.set_random_ground_state,
        mode="reset",
        params={
            "face_down_prob": 0.0,
            "face_up_prob": 0.0,
            "sitting_prob": 0.0,
            "standing_prob": 1.0,
            "sitting_tilt_max": 0.0 if play else math.radians(5.0),
            "standing_z_min": XGODUCK_STAND_Z,
            "standing_z_max": XGODUCK_STAND_Z + 0.005,
        },
    )
    # Must follow set_ground_state so spawn_xy and spawn_yaw reflect final spawn pose.
    cfg.events["reset_bainian_state"] = EventTermCfg(
        func=bainian_mdp.reset_bainian_state,
        mode="reset",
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

    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.2},
                {"step": 500 * 24, "weight": -0.6},
                {"step": 1000 * 24, "weight": -1.2},
                {"step": 2000 * 24, "weight": -2.0},
            ],
        },
    )
    cfg.curriculum["neck_action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "neck_action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": 1000 * 24, "weight": -0.4},
                {"step": 2000 * 24, "weight": -0.8},
            ],
        },
    )
    cfg.curriculum["com_range"] = CurriculumTermCfg(
        func=microduck_mdp.com_range_curriculum,
        params={
            "event_name": "randomize_com",
            "range_stages": [
                {"step": 0, "range": 0.003},
                {"step": 500 * 24, "range": 0.006},
                {"step": 1000 * 24, "range": 0.010},
                {"step": 1500 * 24, "range": 0.015},
            ],
        },
    )
    cfg.curriculum["head_com_range"] = CurriculumTermCfg(
        func=microduck_mdp.com_range_curriculum,
        params={
            "event_name": "randomize_head_com",
            "range_stages": [
                {"step": 0, "range": 0.003},
                {"step": 500 * 24, "range": 0.006},
                {"step": 1000 * 24, "range": 0.010},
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
                    {"step": 750 * 24, "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                    {"step": 1500 * 24, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
                ],
            },
        )

    return configure_xgoduck_physics(cfg)


XgoduckBainianRlCfg = RslRlOnPolicyRunnerCfg(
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
    experiment_name="xgoduck_bainian",
    run_name="xgoduck",
    upload_model=False,
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=3_000,
)
