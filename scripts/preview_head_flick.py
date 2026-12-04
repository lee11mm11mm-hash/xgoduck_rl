#!/usr/bin/env python3
"""Pre-training & ONNX MuJoCo preview for Mjlab-HeadFlick-Flat-XgoDuck.

Runs the scripted HeadFlick trajectory (dip ~3–5 cm behind ball -> micro leg
push + rapid neck_pitch / head_pitch forward-upward flick -> immediate seamless
rise into upright standing) or an exported 61D->14D ONNX policy inside the
actual Mjlab-HeadFlick-Flat-XgoDuck environment (HLS1910 BAM + ±1.5° backlash).

Examples:
    # Interactive 3D web viewer (Viser, opens localhost port)
    uv run python scripts/preview_head_flick.py

    # Evaluate an exported ONNX policy in the interactive 3D viewer
    uv run python scripts/preview_head_flick.py --onnx head_flick.onnx

    # Offline contact sheet PNG + animated GIF (scripted or ONNX)
    uv run python scripts/preview_head_flick.py --viewer none \
        --save-strip /tmp/head_flick_preview.png --save-gif /tmp/head_flick_preview.gif
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

from mjlab_microduck.robot.xgoduck_constants import XGODUCK_STAND_Z
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import xgoduck_head_flick_mdp as hf_mdp


def _reset_fixed_yaw_stand(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    stand_z: float = XGODUCK_STAND_Z,
) -> None:
    """Reset robot root pose at env origin facing +X for repeatable preview framing."""
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        ids = env_ids.to(env.device, dtype=torch.long)
    if len(ids) == 0:
        return
    robot = env.scene["robot"]
    q_adr = robot.indexing.free_joint_q_adr
    v_adr = robot.indexing.free_joint_v_adr
    origins = env.scene.terrain.env_origins[ids]
    pose = torch.zeros(len(ids), 7, dtype=torch.float32, device=env.device)
    pose[:, 0] = origins[:, 0]
    pose[:, 1] = origins[:, 1]
    pose[:, 2] = stand_z
    pose[:, 3] = 1.0  # identity quaternion -> facing +X
    env.sim.data.qpos[ids[:, None], q_adr[None, :]] = pose
    env.sim.data.qvel[ids[:, None], v_adr[None, :]] = 0.0


def _make_joint_target(
    q_home: torch.Tensor,
    *,
    hip_deg: float = 22.0,
    knee_deg: float = -0.28,
    ankle_deg: float = 22.0,
    neck_deg: float = 20.0,
    head_deg: float = 20.0,
) -> torch.Tensor:
    qt = q_home.clone()
    qt[2] = -math.radians(hip_deg)
    qt[11] = math.radians(hip_deg)
    qt[3] = math.radians(knee_deg)
    qt[12] = -math.radians(knee_deg)
    qt[4] = math.radians(ankle_deg)
    qt[13] = -math.radians(ankle_deg)
    qt[5] = math.radians(neck_deg)
    qt[6] = math.radians(head_deg)
    return qt


class ScriptedHeadFlickPolicy:
    """Smooth scripted Dip -> Flick -> Seamless Rise reference with ankle PD."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        *,
        kp_ankle: float = 0.48,
        kd_ankle: float = 0.06,
        print_every_s: float = 0.25,
    ) -> None:
        self.env = env
        self.kp_ankle = kp_ankle
        self.kd_ankle = kd_ankle
        self.print_every_steps = max(1, int(round(print_every_s / float(env.step_dt))))

        robot = env.scene["robot"]
        self.sids = microduck_mdp._servo_joint_ids(env, robot)
        self.q_home = robot.data.default_joint_pos[0, self.sids].clone().cpu()
        self.mouth_site_id = hf_mdp._find_site_id(env, "mouth_tip")

        q_dip = _make_joint_target(
            self.q_home, hip_deg=70.0, knee_deg=12.0, ankle_deg=65.0, neck_deg=-60.0, head_deg=-5.0
        )
        q_flick = _make_joint_target(
            self.q_home, hip_deg=80.0, knee_deg=2.0, ankle_deg=54.0, neck_deg=-18.0, head_deg=-96.0
        )
        q_rise = _make_joint_target(
            self.q_home, hip_deg=56.0, knee_deg=8.0, ankle_deg=52.0, neck_deg=12.0, head_deg=-20.0
        )
        q_post = _make_joint_target(
            self.q_home,
            hip_deg=22.0,
            knee_deg=-0.28,
            ankle_deg=22.0,
            neck_deg=math.degrees(hf_mdp.POST_STAND_HEAD_RAD[0]),
            head_deg=math.degrees(hf_mdp.POST_STAND_HEAD_RAD[1]),
        )

        self.rise_t0 = 0.89
        self.rise_t1 = 1.95
        self.keyframes = [
            (0.00, "Stand", self.q_home),
            (0.75, "Dip", q_dip),
            (0.89, "Flick", q_flick),
            (1.22, "Rise", q_rise),
            (1.95, "Post-Stand", q_post),
            (10.0, "Settled", q_post),
        ]

        self._step_count = 0
        self._exit_pitch: float | None = None
        self.label = "Pre-Training Reference Preview"

    def reset(self) -> None:
        self._step_count = 0
        self._exit_pitch = None

    def phase_name(self, t: float) -> str:
        if t <= 1e-6:
            return "Stand"
        for i in range(len(self.keyframes) - 1):
            t1, lbl1, _ = self.keyframes[i + 1]
            if t <= t1 + 1e-6:
                return lbl1
        return "Settled"

    def _interp_target(self, t: float) -> torch.Tensor:
        for i in range(len(self.keyframes) - 1):
            t0, _, q0 = self.keyframes[i]
            t1, _, q1 = self.keyframes[i + 1]
            if t < t1:
                u = max(0.0, min(1.0, (t - t0) / max(t1 - t0, 1e-6)))
                w = 0.5 - 0.5 * math.cos(math.pi * u)
                return q0 + w * (q1 - q0)
        return self.keyframes[-1][2].clone()

    def __call__(self, obs) -> torch.Tensor:
        del obs
        if hasattr(self.env, "episode_length_buf") and int(self.env.episode_length_buf[0]) == 0:
            self.reset()

        dt = float(self.env.step_dt)
        t = self._step_count * dt

        robot = self.env.scene["robot"]
        ball = self.env.scene["ball"]
        pg = torch.nan_to_num(robot.data.projected_gravity_b[0], nan=0.0)
        trunk_pitch = float(torch.atan2(pg[0], -pg[2]))
        wy = float(torch.nan_to_num(robot.data.root_link_ang_vel_b[0, 1], nan=0.0))

        qt = self._interp_target(t)
        if t >= self.rise_t0:
            if self._exit_pitch is None:
                self._exit_pitch = trunk_pitch
            u = min(1.0, (t - self.rise_t0) / max(self.rise_t1 - self.rise_t0, 1e-6))
            w = 0.5 - 0.5 * math.cos(math.pi * u)
            tp_tgt = (1.0 - w) * self._exit_pitch
            corr = max(-0.28, min(0.28, self.kp_ankle * (trunk_pitch - tp_tgt) + self.kd_ankle * wy))
            qt[4] += corr
            qt[13] -= corr

        if self._step_count % self.print_every_steps == 0:
            st = getattr(self.env, "_hf_state", None)
            mpos = self.env.sim.data.site_xpos[0, self.mouth_site_id].tolist()
            bp = ball.data.root_link_pos_w[0].tolist()
            bv = ball.data.root_link_lin_vel_w[0].tolist()
            dip_d = float(st["dip_depth"][0]) if st is not None else 0.0
            ready = bool(st["dip_ready"][0]) if st is not None else False
            hit = bool(st["head_hit"][0]) if st is not None else False
            rew = float(self.env.reward_buf[0]) if hasattr(self.env, "reward_buf") else 0.0
            print(
                f"[t={t:4.2f}s {self.phase_name(t):10s}] pitch={math.degrees(trunk_pitch):+5.1f}deg "
                f"mouth_z={mpos[2]*100:4.1f}cm dip={dip_d:.2f} ready={ready} hit={hit} "
                f"ball=({bp[0]:+.3f},{bp[2]*100:4.1f}cm) v=({bv[0]:+.2f},{bv[2]:+.2f}) step_rew={rew:+.3f}"
            )

        self._step_count += 1
        return (qt - self.q_home).to(self.env.device).unsqueeze(0)


class OnnxHeadFlickPolicy:
    """Evaluates an exported 61D->14D ONNX policy inside Mjlab-HeadFlick-Flat-XgoDuck."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        onnx_path: str | Path,
        *,
        print_every_s: float = 0.25,
    ) -> None:
        self.env = env
        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.mouth_site_id = hf_mdp._find_site_id(env, "mouth_tip")
        self.label = f"ONNX Policy ({self.onnx_path.name})"
        self.print_every_steps = max(1, int(round(print_every_s / float(env.step_dt))))
        self._step_count = 0

    def reset(self) -> None:
        self._step_count = 0

    def phase_name(self, t: float) -> str:
        del t
        st = getattr(self.env, "_hf_state", None)
        if st is None:
            return "ONNX"
        if bool(st["head_hit"][0]):
            ramp = float(st["time_since_hit"][0]) / hf_mdp.RISE_DURATION_S
            return "Settled" if ramp >= 0.95 else "Rise"
        if bool(st["dip_ready"][0]):
            return "Flick"
        return "Dip"

    def __call__(self, obs) -> torch.Tensor:
        if hasattr(self.env, "episode_length_buf") and int(self.env.episode_length_buf[0]) == 0:
            self.reset()

        actor_obs = obs["actor"] if "actor" in obs else obs
        obs_np = actor_obs.detach().cpu().numpy().astype(np.float32, copy=False)
        act = self.session.run([self.output_name], {self.input_name: obs_np})[0]

        if self._step_count % self.print_every_steps == 0:
            st = getattr(self.env, "_hf_state", None)
            robot = self.env.scene["robot"]
            ball = self.env.scene["ball"]
            pg = torch.nan_to_num(robot.data.projected_gravity_b[0], nan=0.0)
            trunk_pitch = math.degrees(float(torch.atan2(pg[0], -pg[2])))
            mpos = self.env.sim.data.site_xpos[0, self.mouth_site_id].tolist()
            bp = ball.data.root_link_pos_w[0].tolist()
            bv = ball.data.root_link_lin_vel_w[0].tolist()
            t = float(st["elapsed_s"][0]) if st is not None else self._step_count * float(self.env.step_dt)
            dip_d = float(st["dip_depth"][0]) if st is not None else 0.0
            ready = bool(st["dip_ready"][0]) if st is not None else False
            hit = bool(st["head_hit"][0]) if st is not None else False
            rew = float(self.env.reward_buf[0]) if hasattr(self.env, "reward_buf") else 0.0
            print(
                f"[t={t:4.2f}s {self.phase_name(t):10s}] pitch={trunk_pitch:+5.1f}deg "
                f"mouth_z={mpos[2]*100:4.1f}cm dip={dip_d:.2f} ready={ready} hit={hit} "
                f"ball=({bp[0]:+.3f},{bp[2]*100:4.1f}cm) v=({bv[0]:+.2f},{bv[2]:+.2f}) step_rew={rew:+.3f}"
            )

        self._step_count += 1
        return torch.from_numpy(act).to(device=self.env.device, dtype=torch.float32)


def _build_preview_env(
    args: argparse.Namespace,
    render_mode: str | None,
) -> tuple[ManagerBasedRlEnv, RslRlVecEnvWrapper]:
    env_cfg = load_env_cfg("Mjlab-HeadFlick-Flat-XgoDuck", play=True)
    agent_cfg = load_rl_cfg("Mjlab-HeadFlick-Flat-XgoDuck")

    env_cfg.scene.num_envs = 1
    env_cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (0.0, 0.0),
        "yaw": (0.0, 0.0),
    }
    env_cfg.events["set_ground_state"].func = _reset_fixed_yaw_stand
    env_cfg.events["set_ground_state"].params = {"stand_z": XGODUCK_STAND_Z}
    env_cfg.events["reset_ball"].params["offset"] = (args.ball_x, args.ball_y)
    env_cfg.events["reset_ball"].params["noise_xy"] = 0.0

    env_cfg.viewer.origin_type = env_cfg.viewer.OriginType.WORLD
    env_cfg.viewer.body_name = None
    env_cfg.viewer.distance = args.distance
    env_cfg.viewer.elevation = args.elevation
    env_cfg.viewer.azimuth = args.azimuth
    env_cfg.viewer.lookat = (0.24, 0.0, 0.05)
    env_cfg.viewer.width = 520
    env_cfg.viewer.height = 360

    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu", render_mode=render_mode)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    return env, vec_env


def _save_preview_media(
    env: ManagerBasedRlEnv,
    vec_env: RslRlVecEnvWrapper,
    policy: ScriptedHeadFlickPolicy | OnnxHeadFlickPolicy,
    *,
    total_s: float,
    strip_path: str | None,
    gif_path: str | None,
) -> dict[str, float | bool]:
    obs = vec_env.get_observations()
    policy.reset()
    n_steps = max(1, int(round(total_s / float(env.step_dt))))

    robot = env.scene["robot"]
    ball = env.scene["ball"]
    mouth_site_id = hf_mdp._find_site_id(env, "mouth_tip")
    ball0 = ball.data.root_link_pos_w[0].clone().cpu()
    mz0 = float(env.sim.data.site_xpos[0, mouth_site_id, 2]) * 100.0
    bz0 = float(ball0[2]) * 100.0

    frames: list[np.ndarray] = []
    times: list[float] = []
    mz_cm_hist: list[float] = []
    vx_hist: list[float] = []
    vz_hist: list[float] = []
    bz_cm_hist: list[float] = []
    pitch_hist: list[float] = []
    phases: list[str] = []

    frame0 = env.render()
    assert frame0 is not None
    frames.append(frame0)
    times.append(0.0)
    mz_cm_hist.append(mz0)
    vx_hist.append(0.0)
    vz_hist.append(0.0)
    bz_cm_hist.append(bz0)
    pitch_hist.append(0.0)
    phases.append(policy.phase_name(0.0))

    total_return = 0.0
    pre_strike_disp = 0.0
    peak_vx = 0.0
    peak_vz = 0.0
    max_ball_z = float(ball0[2])
    min_mouth_z = float(env.sim.data.site_xpos[0, mouth_site_id, 2])
    dip_ready = False
    head_hit = False
    foot_foul = False
    nf_hit = False
    settled = False
    terminated = False

    for k in range(n_steps):
        act = policy(obs)
        obs, rew, dones, _ = vec_env.step(act)
        total_return += float(rew[0])

        t = (k + 1) * float(env.step_dt)
        st = env._hf_state
        mp = env.sim.data.site_xpos[0, mouth_site_id].cpu()
        bp = ball.data.root_link_pos_w[0].cpu()
        bv = ball.data.root_link_lin_vel_w[0].cpu()
        pg = torch.nan_to_num(robot.data.projected_gravity_b[0], nan=0.0)
        tp_deg = math.degrees(float(torch.atan2(pg[0], -pg[2])))

        min_mouth_z = min(min_mouth_z, float(mp[2]))
        if not bool(st["head_hit"][0]):
            disp = math.hypot(float(bp[0] - ball0[0]), float(bp[1] - ball0[1]))
            pre_strike_disp = max(pre_strike_disp, disp)
        peak_vx = max(peak_vx, float(bv[0]))
        peak_vz = max(peak_vz, float(bv[2]))
        max_ball_z = max(max_ball_z, float(bp[2]))
        dip_ready = dip_ready or bool(st["dip_ready"][0])
        head_hit = head_hit or bool(st["head_hit"][0])
        foot_foul = foot_foul or bool(st["foot_hit_first"][0])
        if bool(env.termination_manager._term_dones["non_foot_ground_contact"][0]) or bool(
            hf_mdp.non_foot_ground_contact(env, sensor_name="non_foot_ground_contact")[0]
        ):
            nf_hit = True
        if head_hit and not foot_foul:
            settled = (float(st["time_since_hit"][0]) / hf_mdp.RISE_DURATION_S) >= 1.0

        frame = env.render()
        if frame is not None:
            frames.append(frame)
            times.append(t)
            mz_cm_hist.append(float(mp[2]) * 100.0)
            vx_hist.append(float(bv[0]))
            vz_hist.append(float(bv[2]))
            bz_cm_hist.append(float(bp[2]) * 100.0)
            pitch_hist.append(tp_deg)
            phases.append(policy.phase_name(t))

        if bool(dones[0]) and k < n_steps - 1:
            terminated = True
            print(f"[WARN] Episode ended early at t={t:.2f}s")
            break

    end_bp = ball.data.root_link_pos_w[0].cpu()
    ball_travel = math.hypot(float(end_bp[0] - ball0[0]), float(end_bp[1] - ball0[1]))
    summary = {
        "total_return": total_return,
        "min_mouth_z": min_mouth_z,
        "pre_strike_disp": pre_strike_disp,
        "peak_vx": peak_vx,
        "peak_vz": peak_vz,
        "max_ball_z": max_ball_z,
        "ball_travel": ball_travel,
        "dip_ready": dip_ready,
        "head_hit": head_hit,
        "foot_foul": foot_foul,
        "nf_hit": nf_hit,
        "settled": settled,
        "terminated": terminated,
    }
    print(
        f"\nPreview summary: return={total_return:.2f}, min_mouth_z={min_mouth_z*100:.2f}cm, "
        f"pre_disp={pre_strike_disp:.4f}m, peak_vx={peak_vx:.2f}m/s, peak_vz={peak_vz:+.2f}m/s, "
        f"max_ball_z={max_ball_z*100:.2f}cm, travel={ball_travel:.2f}m, "
        f"dip_ready={dip_ready}, head_hit={head_hit}, foot_foul={foot_foul}, "
        f"nf_hit={nf_hit}, settled={settled}, terminated={terminated}"
    )

    if gif_path:
        out_gif = Path(gif_path)
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        pil_frames = [Image.fromarray(f) for f in frames[::2]]
        pil_frames[0].save(
            out_gif,
            save_all=True,
            append_images=pil_frames[1:],
            duration=40,
            loop=0,
        )
        print(f"Saved GIF: {out_gif} ({len(pil_frames)} frames)")

    if strip_path:
        out_png = Path(strip_path)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        target_ts = [0.00, 0.55, 0.76, 0.88, 1.02, 1.45, min(2.20, times[-1])]
        indices = [min(range(len(times)), key=lambda i: abs(times[i] - ts)) for ts in target_ts]

        fig, axes = plt.subplots(2, 4, figsize=(16.5, 6.8), dpi=140)
        axes_flat = axes.ravel()
        for panel_idx, idx in enumerate(indices):
            ax = axes_flat[panel_idx]
            ax.imshow(frames[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"t={times[idx]:.2f}s ({phases[idx]})\n"
                f"mouth_z={mz_cm_hist[idx]:.1f}cm  vx={vx_hist[idx]:+.2f} vz={vz_hist[idx]:+.2f}  "
                f"bz={bz_cm_hist[idx]:.1f}cm  pitch={pitch_hist[idx]:+.1f}°",
                fontsize=8.6,
            )

        ax_plot = axes_flat[7]
        ax_plot.plot(times, mz_cm_hist, label="Mouth z (cm)", color="#2ca02c", lw=2.0)
        ax_plot.plot(times, bz_cm_hist, label="Ball z (cm)", color="#ff7f0e", lw=1.8)
        ax_plot.set_xlabel("Time (s)", fontsize=9)
        ax_plot.set_ylabel("Height (cm)", fontsize=9)
        ax_plot.grid(alpha=0.25)

        ax_plot_r = ax_plot.twinx()
        ax_plot_r.plot(times, vx_hist, label="Ball vx (m/s)", color="#d62728", lw=1.8)
        ax_plot_r.plot(times, vz_hist, label="Ball vz (m/s)", color="#1f77b4", ls="--", lw=1.5)
        ax_plot_r.plot(
            times,
            [p / 20.0 for p in pitch_hist],
            label="Pitch / 20 (°)",
            color="#9467bd",
            ls=":",
            lw=1.6,
        )
        ax_plot_r.set_ylabel("Ball vel (m/s) / Pitch÷20", fontsize=8.8)

        ax_plot.set_title(
            f"Ret={total_return:.1f}  min_mz={min_mouth_z*100:.1f}cm  Trav={ball_travel:.2f}m",
            fontsize=9.2,
        )
        l1, lb1 = ax_plot.get_legend_handles_labels()
        l2, lb2 = ax_plot_r.get_legend_handles_labels()
        ax_plot.legend(l1 + l2, lb1 + lb2, fontsize=7.2, loc="upper right")

        title_suffix = getattr(policy, "label", "Preview")
        fig.suptitle(
            f"Mjlab-HeadFlick-Flat-XgoDuck — {title_suffix} (MuJoCo HLS1910 BAM + Backlash)",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved keyframe strip: {out_png}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MuJoCo visual preview for XgoDuck HeadFlick.")
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Path to exported HeadFlick ONNX policy (if omitted, runs scripted reference flick).",
    )
    parser.add_argument(
        "--viewer",
        choices=("viser", "native", "none"),
        default=None,
        help="Viewer backend (default: 'none' when saving media only, else 'viser').",
    )
    parser.add_argument("--save-strip", type=str, default=None, help="Save 2x4 keyframe strip PNG.")
    parser.add_argument("--save-gif", type=str, default=None, help="Save animated GIF.")
    parser.add_argument("--azimuth", type=float, default=124.0, help="Camera azimuth deg.")
    parser.add_argument("--distance", type=float, default=0.80, help="Camera distance in meters.")
    parser.add_argument("--elevation", type=float, default=-24.0, help="Camera elevation deg.")
    parser.add_argument(
        "--ball-x",
        type=float,
        default=hf_mdp.BALL_OFFSET_X,
        help="Initial ball forward X offset (m).",
    )
    parser.add_argument(
        "--ball-y",
        type=float,
        default=hf_mdp.BALL_OFFSET_Y,
        help="Initial ball lateral Y offset (m).",
    )
    parser.add_argument("--total-s", type=float, default=3.5, help="Offline capture duration (s).")
    parser.add_argument("--kp-ankle", type=float, default=0.48, help="Ankle pitch stabilizer kp.")
    parser.add_argument("--kd-ankle", type=float, default=0.06, help="Ankle pitch stabilizer kd.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    viewer = args.viewer
    if viewer is None:
        viewer = "none" if (args.save_strip or args.save_gif) else "viser"

    want_media = bool(args.save_strip or args.save_gif)
    render_mode = "rgb_array" if want_media else None

    env, vec_env = _build_preview_env(args, render_mode=render_mode)
    env.reset()

    if args.onnx:
        policy: ScriptedHeadFlickPolicy | OnnxHeadFlickPolicy = OnnxHeadFlickPolicy(env, args.onnx)
    else:
        policy = ScriptedHeadFlickPolicy(
            env,
            kp_ankle=args.kp_ankle,
            kd_ankle=args.kd_ankle,
        )

    try:
        if want_media:
            _save_preview_media(
                env,
                vec_env,
                policy,
                total_s=args.total_s,
                strip_path=args.save_strip,
                gif_path=args.save_gif,
            )

        if viewer == "viser":
            env.reset()
            policy.reset()
            ViserPlayViewer(vec_env, policy).run()
        elif viewer == "native":
            env.reset()
            policy.reset()
            NativeMujocoViewer(vec_env, policy).run()
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
