#!/usr/bin/env python3
"""Pre-training preview for Mjlab-Bainian-Flat-XgoDuck (HLS1910 BAM + backlash).

Runs a scripted deep-bow trajectory with a gentle closed-loop ankle stabilizer
inside the actual Mjlab-Bainian-Flat-XgoDuck environment so you can visually
verify the bow posture, rhythm, and reward metrics before launching GPU training.

Examples:
    # Interactive 3D web viewer (Viser, opens localhost port)
    uv run python scripts/preview_bainian.py

    # Evaluate an exported ONNX policy in the interactive 3D viewer
    uv run python scripts/preview_bainian.py --onnx bainian.onnx

    # Offline contact sheet PNG + animated GIF (scripted or ONNX)
    uv run python scripts/preview_bainian.py --viewer none \
        --save-strip /tmp/bainian_preview.png --save-gif /tmp/bainian_preview.gif
    uv run python scripts/preview_bainian.py --onnx bainian.onnx --viewer none \
        --save-strip /tmp/bainian_onnx_preview.png --save-gif /tmp/bainian_onnx_preview.gif
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
from mjlab_microduck.tasks import xgoduck_bainian_mdp as bmdp


def _reset_fixed_yaw_stand(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    stand_z: float = XGODUCK_STAND_Z,
) -> None:
    """Reset root pose with fixed yaw=0 facing +X for repeatable preview framing."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return
    env.sim.data.qpos[env_ids, 2] = stand_z
    env.sim.data.qpos[env_ids, 3:7] = torch.tensor(
        [1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=env.device
    )
    env.sim.data.qvel[env_ids, :6] = 0.0


class ScriptedBainianPolicy:
    """Smooth scripted bow + gentle closed-loop ankle stabilizer for previewing."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        *,
        hip_deg: float = 72.0,
        knee_deg: float = 10.0,
        ankle_deg: float = 64.0,
        neck_deg: float = -38.0,
        head_deg: float = -12.0,
        post_neck_deg: float = 30.0,
        post_head_deg: float = 30.0,
        down_s: float = 1.2,
        hold_s: float = 0.8,
        up_s: float = 1.2,
        kp_ankle: float = 0.45,
        print_every_s: float = 0.5,
    ) -> None:
        self.env = env
        self.down_s = max(down_s, 1e-3)
        self.hold_s = max(hold_s, 0.0)
        self.up_s = max(up_s, 1e-3)
        self.kp_ankle = kp_ankle
        self.print_every_steps = max(1, int(round(print_every_s / float(env.step_dt))))

        robot = env.scene["robot"]
        sids = microduck_mdp._servo_joint_ids(env, robot)
        self.q_home = robot.data.default_joint_pos[0, sids].clone().cpu()

        self.q_bow = self.q_home.clone()
        self.q_bow[2] = -math.radians(hip_deg)
        self.q_bow[11] = math.radians(hip_deg)
        self.q_bow[3] = math.radians(knee_deg)
        self.q_bow[12] = -math.radians(knee_deg)
        self.q_bow[4] = math.radians(ankle_deg)
        self.q_bow[13] = -math.radians(ankle_deg)
        self.q_bow[5] = math.radians(neck_deg)
        self.q_bow[6] = math.radians(head_deg)

        self.q_post = self.q_home.clone()
        self.q_post[5] = math.radians(post_neck_deg)
        self.q_post[6] = math.radians(post_head_deg)

        self._step_count = 0
        self._bow_exit_pitch: float | None = None
        self.label = "Pre-Training Reference Preview"

    def phase_name(self, t: float) -> str:
        if t < self.down_s:
            return "Bow Down"
        if t < self.down_s + self.hold_s:
            return "Hold Bow"
        if t < self.down_s + self.hold_s + self.up_s:
            return "Rise Up"
        return "Post-Stand"

    def __call__(self, obs) -> torch.Tensor:
        del obs
        st = getattr(self.env, "_bainian_state", None)
        t = float(st["elapsed_s"][0]) if st is not None else 0.0
        if t < 1e-6:
            self._bow_exit_pitch = None

        robot = self.env.scene["robot"]
        pg = torch.nan_to_num(robot.data.projected_gravity_b[0], nan=0.0)
        trunk_pitch = float(torch.atan2(pg[0], -pg[2]))

        t1 = self.down_s
        t2 = t1 + self.hold_s
        t3 = t2 + self.up_s

        if t < t1:
            s = 0.5 - 0.5 * math.cos(math.pi * t / self.down_s)
            qt = self.q_home + s * (self.q_bow - self.q_home)
        elif t < t2:
            qt = self.q_bow.clone()
            self._bow_exit_pitch = trunk_pitch
        elif t < t3:
            if self._bow_exit_pitch is None:
                self._bow_exit_pitch = trunk_pitch
            r = (t - t2) / self.up_s
            s = 0.5 - 0.5 * math.cos(math.pi * r)
            qt = self.q_bow + s * (self.q_post - self.q_bow)
            tp_tgt = (1.0 - s) * self._bow_exit_pitch
            corr = max(-0.25, min(0.25, self.kp_ankle * (trunk_pitch - tp_tgt)))
            qt[4] += corr
            qt[13] -= corr
        else:
            qt = self.q_post.clone()
            corr = max(-0.25, min(0.25, self.kp_ankle * trunk_pitch))
            qt[4] += corr
            qt[13] -= corr

        if st is not None and self._step_count % self.print_every_steps == 0:
            tp_deg = math.degrees(float(st["trunk_pitch"][0]))
            bk_deg = math.degrees(float(st["beak_down"][0]))
            depth = float(st["depth"][0])
            hold_s = float(st["hold_s"][0])
            done = bool(st["hold_done"][0])
            ramp = min(1.0, float(st["return_elapsed_s"][0]) / bmdp.RISE_RAMP_S)
            rew = float(self.env.reward_buf[0]) if hasattr(self.env, "reward_buf") else 0.0
            print(
                f"[t={t:4.2f}s {self.phase_name(t):10s}] "
                f"pitch={tp_deg:+5.1f}deg beak={bk_deg:+5.1f}deg "
                f"d={depth:.2f} hold={hold_s:.2f}s done={done} ramp={ramp:.2f} step_rew={rew:+.3f}"
            )

        self._step_count += 1
        act = (qt - self.q_home).to(self.env.device).unsqueeze(0)
        return act


class OnnxBainianPolicy:
    """Evaluates an exported ONNX policy inside Mjlab-Bainian-Flat-XgoDuck."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        onnx_path: str | Path,
        *,
        print_every_s: float = 0.5,
    ) -> None:
        self.env = env
        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.label = f"ONNX Policy ({self.onnx_path.name})"
        self.print_every_steps = max(1, int(round(print_every_s / float(env.step_dt))))
        self._step_count = 0

    def phase_name(self, t: float) -> str:
        del t
        st = getattr(self.env, "_bainian_state", None)
        if st is None:
            return "ONNX"
        if bool(st["hold_done"][0]):
            return "Post-Stand" if float(st["depth"][0]) < 0.25 else "Rise Up"
        if float(st["depth"][0]) >= 0.75 or float(st["hold_s"][0]) > 0.0:
            return "Hold Bow"
        return "Bow Down"

    def __call__(self, obs) -> torch.Tensor:
        actor_obs = obs["actor"] if "actor" in obs else obs
        obs_np = actor_obs.detach().cpu().numpy().astype(np.float32, copy=False)
        act = self.session.run([self.output_name], {self.input_name: obs_np})[0]

        st = getattr(self.env, "_bainian_state", None)
        if st is not None and self._step_count % self.print_every_steps == 0:
            t = float(st["elapsed_s"][0])
            tp_deg = math.degrees(float(st["trunk_pitch"][0]))
            bk_deg = math.degrees(float(st["beak_down"][0]))
            depth = float(st["depth"][0])
            hold_s = float(st["hold_s"][0])
            done = bool(st["hold_done"][0])
            ramp = min(1.0, float(st["return_elapsed_s"][0]) / bmdp.RISE_RAMP_S)
            rew = float(self.env.reward_buf[0]) if hasattr(self.env, "reward_buf") else 0.0
            print(
                f"[t={t:4.2f}s {self.phase_name(t):10s}] "
                f"pitch={tp_deg:+5.1f}deg beak={bk_deg:+5.1f}deg "
                f"d={depth:.2f} hold={hold_s:.2f}s done={done} ramp={ramp:.2f} step_rew={rew:+.3f}"
            )

        self._step_count += 1
        return torch.from_numpy(act).to(device=self.env.device, dtype=torch.float32)


def _build_preview_env(args: argparse.Namespace, render_mode: str | None) -> tuple[ManagerBasedRlEnv, RslRlVecEnvWrapper]:
    env_cfg = load_env_cfg("Mjlab-Bainian-Flat-XgoDuck", play=True)
    agent_cfg = load_rl_cfg("Mjlab-Bainian-Flat-XgoDuck")

    env_cfg.scene.num_envs = 1
    env_cfg.events["set_ground_state"].func = _reset_fixed_yaw_stand
    env_cfg.events["set_ground_state"].params = {"stand_z": XGODUCK_STAND_Z}

    env_cfg.viewer.distance = args.distance
    env_cfg.viewer.elevation = args.elevation
    env_cfg.viewer.azimuth = args.azimuth
    env_cfg.viewer.lookat = (0.02, 0.0, -0.02)
    env_cfg.viewer.width = 480
    env_cfg.viewer.height = 360

    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu", render_mode=render_mode)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    return env, vec_env


def _save_preview_media(
    env: ManagerBasedRlEnv,
    vec_env: RslRlVecEnvWrapper,
    policy: ScriptedBainianPolicy | OnnxBainianPolicy,
    *,
    total_s: float,
    strip_path: str | None,
    gif_path: str | None,
) -> None:
    obs = vec_env.get_observations()
    n_steps = max(1, int(round(total_s / float(env.step_dt))))

    frames: list[np.ndarray] = []
    times: list[float] = []
    tp_hist: list[float] = []
    bk_hist: list[float] = []
    depth_hist: list[float] = []
    hold_hist: list[float] = []
    phases: list[str] = []

    frame0 = env.render()
    assert frame0 is not None
    frames.append(frame0)
    times.append(0.0)
    tp_hist.append(0.0)
    bk_hist.append(0.0)
    depth_hist.append(0.0)
    hold_hist.append(0.0)
    phases.append(policy.phase_name(0.0))

    total_return = 0.0
    max_depth = 0.0
    hold_done = False
    terminated = False

    for k in range(n_steps):
        act = policy(obs)
        obs, rew, dones, _ = vec_env.step(act)
        total_return += float(rew[0])

        t = (k + 1) * float(env.step_dt)
        st = env._bainian_state
        frame = env.render()
        if frame is not None:
            frames.append(frame)
            times.append(t)
            tp_hist.append(math.degrees(float(st["trunk_pitch"][0])))
            bk_hist.append(math.degrees(float(st["beak_down"][0])))
            depth_hist.append(float(st["depth"][0]))
            hold_hist.append(float(st["hold_s"][0]))
            phases.append(policy.phase_name(t))
        max_depth = max(max_depth, float(st["max_depth"][0]))
        hold_done = hold_done or bool(st["hold_done"][0])

        if bool(dones[0]) and k < n_steps - 1:
            terminated = True
            print(f"[WARN] Episode ended early at t={t:.2f}s")
            break

    print(
        f"\nPreview summary: total_return={total_return:.2f}, max_depth={max_depth:.3f}, "
        f"hold_s={hold_hist[-1]:.3f}, hold_done={hold_done}, terminated={terminated}"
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
        target_ts = [0.0, 0.6, 1.2, 1.9, 2.5, 3.2, min(4.2, times[-1])]
        indices = [min(range(len(times)), key=lambda i: abs(times[i] - ts)) for ts in target_ts]

        fig, axes = plt.subplots(2, 4, figsize=(16, 6.8), dpi=140)
        axes_flat = axes.ravel()
        for panel_idx, idx in enumerate(indices):
            ax = axes_flat[panel_idx]
            ax.imshow(frames[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"t={times[idx]:.2f}s ({phases[idx]})\n"
                f"pitch={tp_hist[idx]:+.1f}°  beak={bk_hist[idx]:+.1f}°  d={depth_hist[idx]:.2f}",
                fontsize=9.5,
            )

        ax_plot = axes_flat[7]
        ax_plot.plot(times, tp_hist, label="Trunk pitch (°)", color="#1f77b4", lw=2)
        ax_plot.plot(times, bk_hist, label="Beak down (°)", color="#ff7f0e", lw=2)
        ax_plot_r = ax_plot.twinx()
        ax_plot_r.plot(times, depth_hist, label="Bow depth d", color="#2ca02c", ls="--", lw=1.8)
        ax_plot_r.plot(times, hold_hist, label="Hold time (s)", color="#9467bd", ls=":", lw=1.8)
        ax_plot.set_xlabel("Time (s)", fontsize=9)
        ax_plot.set_ylabel("Angle (deg)", fontsize=9)
        ax_plot_r.set_ylabel("Depth / Hold (s)", fontsize=9)
        ax_plot_r.set_ylim(-0.05, 1.1)
        ax_plot.set_title(
            f"Metrics (return={total_return:.1f}, hold_done={hold_done})",
            fontsize=9.5,
        )
        lines1, labels1 = ax_plot.get_legend_handles_labels()
        lines2, labels2 = ax_plot_r.get_legend_handles_labels()
        ax_plot.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper right")
        ax_plot.grid(alpha=0.25)

        title_suffix = getattr(policy, "label", "Preview")
        fig.suptitle(f"Mjlab-Bainian-Flat-XgoDuck — {title_suffix}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved keyframe strip: {out_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-training visual preview for XgoDuck Bainian.")
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Path to exported Bainian ONNX policy (if omitted, runs scripted reference bow).",
    )
    parser.add_argument(
        "--viewer",
        choices=("viser", "native", "none"),
        default=None,
        help="Viewer backend (default: 'none' when saving media only, else 'viser').",
    )
    parser.add_argument("--save-strip", type=str, default=None, help="Save keyframe strip PNG to this path.")
    parser.add_argument("--save-gif", type=str, default=None, help="Save animated GIF to this path.")
    parser.add_argument("--azimuth", type=float, default=135.0, help="Camera azimuth deg (90=side, 135=3/4).")
    parser.add_argument("--distance", type=float, default=0.55, help="Camera distance in meters.")
    parser.add_argument("--elevation", type=float, default=-12.0, help="Camera elevation deg.")
    parser.add_argument("--hip", type=float, default=72.0, help="Bow target hip pitch magnitude (deg).")
    parser.add_argument("--knee", type=float, default=10.0, help="Bow target knee angle magnitude (deg).")
    parser.add_argument("--ankle", type=float, default=64.0, help="Bow target ankle angle magnitude (deg).")
    parser.add_argument("--neck", type=float, default=-38.0, help="Bow target neck_pitch angle (deg).")
    parser.add_argument("--head", type=float, default=-12.0, help="Bow target head_pitch angle (deg).")
    parser.add_argument("--post-neck", type=float, default=30.0, help="Post-stand neck_pitch angle (deg).")
    parser.add_argument("--post-head", type=float, default=30.0, help="Post-stand head_pitch angle (deg).")
    parser.add_argument("--down-s", type=float, default=1.2, help="Bow descent duration (s).")
    parser.add_argument("--hold-s", type=float, default=0.8, help="Bottom hold duration (s).")
    parser.add_argument("--up-s", type=float, default=1.2, help="Bow rise duration (s).")
    parser.add_argument("--total-s", type=float, default=4.5, help="Offline capture duration (s).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    viewer = args.viewer
    if viewer is None:
        viewer = "none" if (args.save_strip or args.save_gif) else "viser"

    want_media = bool(args.save_strip or args.save_gif)
    render_mode = "rgb_array" if want_media else None

    env, vec_env = _build_preview_env(args, render_mode=render_mode)
    env.reset()

    if args.onnx:
        policy: ScriptedBainianPolicy | OnnxBainianPolicy = OnnxBainianPolicy(env, args.onnx)
    else:
        policy = ScriptedBainianPolicy(
            env,
            hip_deg=args.hip,
            knee_deg=args.knee,
            ankle_deg=args.ankle,
            neck_deg=args.neck,
            head_deg=args.head,
            post_neck_deg=args.post_neck,
            post_head_deg=args.post_head,
            down_s=args.down_s,
            hold_s=args.hold_s,
            up_s=args.up_s,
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
            ViserPlayViewer(vec_env, policy).run()
        elif viewer == "native":
            env.reset()
            NativeMujocoViewer(vec_env, policy).run()
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
