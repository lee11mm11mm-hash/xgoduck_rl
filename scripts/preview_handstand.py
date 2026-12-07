#!/usr/bin/env python3
"""Pre-training spawn/target check & ONNX evaluation for Mjlab-Handstand-Flat-XgoDuck.

Examples:
    # Offline 4-panel spawn & target pose verification PNG (no scripted transition)
    uv run python scripts/preview_handstand.py --viewer none \
        --save-strip out/handstand_preview.png

    # Evaluate an exported ONNX policy (12 s: 0-1s stand -> 1-7s handstand -> 7-12s recover)
    uv run python scripts/preview_handstand.py --onnx handstand.onnx --viewer none \
        --save-strip out/handstand_onnx.png

    # Batch DR evaluation across 32 randomized envs
    uv run python scripts/preview_handstand.py --onnx handstand.onnx --eval --num-envs 32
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
from mjlab_microduck.tasks import xgoduck_handstand_mdp as hs_mdp


def _set_cmd_flag(env: ManagerBasedRlEnv, flag: float) -> None:
    term = env.command_manager.get_term("twist")
    term.vel_command_b[:, 0] = float(flag)
    term.vel_command_b[:, 1:] = 0.0


def _render_spawn_target_strip(
    env: ManagerBasedRlEnv,
    *,
    strip_path: str | None,
) -> None:
    """Render the 4 real spawn/target poses (Stand, Face-Up, Face-Down, Handstand)."""
    robot = env.scene["robot"]
    buckets = [
        ("Stand (cmd=0)", dict(standing_prob=1.0, face_up_prob=0.0, face_down_prob=0.0, handstand_prob=0.0), 0.0),
        ("Face-Up (仰躺)", dict(standing_prob=0.0, face_up_prob=1.0, face_down_prob=0.0, handstand_prob=0.0), 1.0),
        ("Face-Down (趴卧)", dict(standing_prob=0.0, face_up_prob=0.0, face_down_prob=1.0, handstand_prob=0.0), 1.0),
        ("Handstand (双腿微屈)", dict(standing_prob=0.0, face_up_prob=0.0, face_down_prob=0.0, handstand_prob=1.0), 1.0),
    ]

    frames, titles = [], []
    reset_cfg = env.event_manager.get_term_cfg("reset_handstand_state")
    for label, probs, cmd_flag in buckets:
        reset_cfg.params.update(probs)
        env.reset()
        _set_cmd_flag(env, cmd_flag)
        act = torch.zeros((1, 14), device=env.device)
        if cmd_flag > 0.5 and probs["handstand_prob"] > 0.5:
            from mjlab_microduck.tasks import mdp as microduck_mdp
            sids = microduck_mdp._servo_joint_ids(env, robot)
            q_home = robot.data.default_joint_pos[0, sids]
            q_hs = torch.tensor([hs_mdp.HANDSTAND_TARGET_OVERRIDES[i] for i in range(14)], device=env.device)
            act = (q_hs - q_home).unsqueeze(0)
        _, rew, _, _, _ = env.step(act)

        st = env._handstand_state
        pg_z = float(robot.data.projected_gravity_b[0, 2])
        inv_pct = 50.0 * (pg_z + 1.0)
        head_z = float(st["head_top_z"][0])
        trunk_z = float(robot.data.root_link_pos_w[0, 2])
        foot_z = float(st["min_foot_z"][0])
        h_on = bool(st["head_on_ground"][0])
        non_h = bool(st["non_head_on_ground"][0])
        print(
            f"Pose {label:20s} | inv={inv_pct:5.1f}% | head_top_z={head_z:+.2f} | "
            f"trunk_z={trunk_z:.3f}m | foot_z={foot_z:.3f}m | head_on={h_on} non_head={non_h} | rew={float(rew[0]):+.3f}"
        )
        frame = env.render()
        if frame is not None:
            frames.append(frame)
            titles.append(
                f"{label}\ninv={inv_pct:.0f}%  head_z={head_z:+.2f}  trunk_z={trunk_z:.3f}  foot_z={foot_z:.2f}"
            )

    if strip_path and frames:
        out_png = Path(strip_path)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=140)
        for idx, ax in enumerate(axes):
            ax.imshow(frames[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(titles[idx], fontsize=9.5)
        fig.suptitle(
            "Mjlab-Handstand-Flat-XgoDuck — Spawn & Target Poses (Pre-Training Check)",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved pose strip: {out_png}")


class OnnxHandstandPolicy:
    """Runs an exported 61D->14D ONNX policy with a 0-1s stand / 1-7s handstand / 7-12s recover schedule."""

    def __init__(self, env: ManagerBasedRlEnv, onnx_path: str) -> None:
        self.env = env
        self.session = ort.InferenceSession(onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.label = f"ONNX ({Path(onnx_path).name})"
        self.step_count = 0

    def phase_name(self, t: float) -> str:
        if t < 1.0:
            return "Stand (0)"
        if t < 7.0:
            return "Handstand (1)"
        return "Recover (0)"

    def __call__(self, obs) -> torch.Tensor:
        t = self.step_count * float(self.env.step_dt)
        self.step_count += 1
        flag = 1.0 if (1.0 <= t < 7.0) else 0.0
        _set_cmd_flag(self.env, flag)

        actor_obs = obs["actor"] if hasattr(obs, "get") else obs
        obs_np = actor_obs.detach().cpu().numpy().astype(np.float32)
        obs_np[:, 6] = flag
        obs_np[:, 7:9] = 0.0
        if obs_np.shape[0] == 1:
            act_np = self.session.run([self.output_name], {self.input_name: obs_np})[0]
        else:
            act_np = np.concatenate(
                [
                    self.session.run([self.output_name], {self.input_name: obs_np[i : i + 1]})[0]
                    for i in range(obs_np.shape[0])
                ],
                axis=0,
            )
        return torch.from_numpy(act_np).to(self.env.device)


def _build_preview_env(args: argparse.Namespace, render_mode: str | None = None, num_envs: int = 1):
    cfg = load_env_cfg("Mjlab-Handstand-Flat-XgoDuck", play=True)
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = max(float(args.total_s) + 1.0, 13.0)
    if render_mode is not None:
        cfg.viewer.distance = args.distance
        cfg.viewer.azimuth = args.azimuth
        cfg.viewer.elevation = args.elevation
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=render_mode)
    rl_cfg = load_rl_cfg("Mjlab-Handstand-Flat-XgoDuck")
    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    return env, vec_env


def _save_onnx_media(
    env: ManagerBasedRlEnv,
    vec_env: RslRlVecEnvWrapper,
    policy: OnnxHandstandPolicy,
    *,
    total_s: float,
    strip_path: str | None,
    gif_path: str | None,
) -> None:
    obs = vec_env.get_observations()
    n_steps = int(round(total_s / float(env.step_dt)))
    frames, times, inv_hist, head_hist, tz_hist, fz_hist, phases = [], [], [], [], [], [], []
    total_return = 0.0
    terminated = False

    for k in range(n_steps):
        t = k * float(env.step_dt)
        with torch.no_grad():
            actions = policy(obs)
        obs, rew, dones, _ = vec_env.step(actions)
        total_return += float(rew[0])

        st = env._handstand_state
        pg_z = float(env.scene["robot"].data.projected_gravity_b[0, 2])
        frame = env.render()
        if frame is not None:
            frames.append(frame)
            times.append(t)
            inv_hist.append(50.0 * (pg_z + 1.0))
            head_hist.append(float(st["head_top_z"][0]))
            tz_hist.append(float(env.scene["robot"].data.root_link_pos_w[0, 2]))
            fz_hist.append(float(st["min_foot_z"][0]))
            phases.append(policy.phase_name(t))

        if bool(dones[0]) and k < n_steps - 1:
            terminated = True
            print(f"[WARN] Episode ended early at t={t:.2f}s")
            break

    print(
        f"\nPreview summary: total_return={total_return:.2f}, max_invert={max(inv_hist):.1f}%, "
        f"min_head_top_z={min(head_hist):.3f}, max_foot_z={max(fz_hist):.3f}, terminated={terminated}"
    )

    if gif_path and frames:
        out_gif = Path(gif_path)
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        pil_frames = [Image.fromarray(f) for f in frames[::2]]
        pil_frames[0].save(
            out_gif, save_all=True, append_images=pil_frames[1:], duration=40, loop=0
        )
        print(f"Saved GIF: {out_gif} ({len(pil_frames)} frames)")

    if strip_path and frames:
        out_png = Path(strip_path)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        target_ts = np.linspace(0.0, times[-1], 7).tolist()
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
                f"inv={inv_hist[idx]:.0f}%  head_z={head_hist[idx]:+.2f}  foot_z={fz_hist[idx]:.2f}",
                fontsize=9.0,
            )

        ax_plot = axes_flat[7]
        ax_plot.plot(times, inv_hist, label="Invert (%)", color="#1f77b4", lw=2)
        ax_plot_r = ax_plot.twinx()
        ax_plot_r.plot(times, tz_hist, label="Trunk z (m)", color="#2ca02c", ls="--", lw=1.8)
        ax_plot_r.plot(times, fz_hist, label="Min foot z (m)", color="#ff7f0e", ls="-.", lw=1.8)
        ax_plot.set_xlabel("Time (s)", fontsize=9)
        ax_plot.set_ylabel("Invert (%)", fontsize=9)
        ax_plot_r.set_ylabel("Height (m)", fontsize=9)
        ax_plot.set_title(f"Metrics (return={total_return:.1f})", fontsize=9.5)
        l1, lb1 = ax_plot.get_legend_handles_labels()
        l2, lb2 = ax_plot_r.get_legend_handles_labels()
        ax_plot.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="upper left")
        ax_plot.grid(alpha=0.25)

        fig.suptitle(f"Mjlab-Handstand-Flat-XgoDuck — {policy.label}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved keyframe strip: {out_png}")


def _run_batch_eval(args: argparse.Namespace) -> None:
    if not args.onnx:
        raise ValueError("--eval requires --onnx <path>")
    cfg = load_env_cfg("Mjlab-Handstand-Flat-XgoDuck", play=False)
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = 13.0
    cfg.events["reset_handstand_state"].params.update(
        standing_prob=1.0, face_up_prob=0.0, face_down_prob=0.0, handstand_prob=0.0
    )
    cfg.commands["twist"].fixed_flag = 0.0
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    rl_cfg = load_rl_cfg("Mjlab-Handstand-Flat-XgoDuck")
    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    policy = OnnxHandstandPolicy(env, args.onnx)

    obs = vec_env.get_observations()
    n_steps = int(round(12.0 / float(env.step_dt)))
    hold_samples, recover_samples = [], []

    try:
        for k in range(n_steps):
            t = k * float(env.step_dt)
            with torch.no_grad():
                actions = policy(obs)
            obs, _, _, _ = vec_env.step(actions)
            st = env._handstand_state
            pg_z = env.scene["robot"].data.projected_gravity_b[:, 2]
            if 5.5 <= t < 7.0:
                hs_ok = (
                    (pg_z > 0.85)
                    & (st["head_top_z"] < -0.85)
                    & (st["min_foot_z"] > 0.16)
                    & st["head_on_ground"]
                    & (~st["non_head_on_ground"])
                )
                hold_samples.append((
                    hs_ok.float().mean().item(),
                    env.scene["robot"].data.root_link_pos_w[:, 2].mean().item(),
                    st["min_foot_z"].mean().item(),
                    st["head_top_z"].mean().item(),
                    (st["head_on_ground"] & (~st["non_head_on_ground"])).float().mean().item(),
                ))
            elif 11.0 <= t < 12.0:
                tz = env.scene["robot"].data.root_link_pos_w[:, 2]
                rec_ok = (pg_z < -0.85) & ((tz - XGODUCK_STAND_Z).abs() < 0.03) & st["both_feet_on_ground"]
                recover_samples.append(rec_ok.float().mean().item())

        hs_arr = np.mean(hold_samples, axis=0)
        rec_rate = float(np.mean(recover_samples))
        print(
            f"\nBatch DR Eval ({args.num_envs} envs):\n"
            f"  Handstand hold (t=5.5-7.0s): success={hs_arr[0]*100:.1f}%, "
            f"trunk_z={hs_arr[1]:.3f}m, min_foot_z={hs_arr[2]:.3f}m, "
            f"head_top_z={hs_arr[3]:+.3f}, head_only_contact={hs_arr[4]*100:.1f}%\n"
            f"  Stand recovery (t=11-12s):   success={rec_rate*100:.1f}%"
        )
    finally:
        vec_env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview & eval for XgoDuck Handstand.")
    parser.add_argument("--onnx", type=str, default=None, help="Path to exported Handstand ONNX policy.")
    parser.add_argument("--viewer", choices=("viser", "native", "none"), default=None)
    parser.add_argument("--save-strip", type=str, default=None, help="Save contact sheet PNG.")
    parser.add_argument("--save-gif", type=str, default=None, help="Save animated GIF (with --onnx).")
    parser.add_argument("--eval", action="store_true", help="Run batch DR evaluation.")
    parser.add_argument("--num-envs", type=int, default=32, help="Number of envs for --eval.")
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--distance", type=float, default=0.55)
    parser.add_argument("--elevation", type=float, default=-12.0)
    parser.add_argument("--total-s", type=float, default=12.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.eval:
        _run_batch_eval(args)
        return

    viewer = args.viewer
    if viewer is None:
        viewer = "none" if (args.save_strip or args.save_gif) else "viser"

    want_media = bool(args.save_strip or args.save_gif)
    render_mode = "rgb_array" if want_media else None
    env, vec_env = _build_preview_env(args, render_mode=render_mode)
    env.reset()

    try:
        if want_media:
            if args.onnx:
                _save_onnx_media(
                    env, vec_env, OnnxHandstandPolicy(env, args.onnx),
                    total_s=args.total_s, strip_path=args.save_strip, gif_path=args.save_gif,
                )
            else:
                _render_spawn_target_strip(env, strip_path=args.save_strip)
        if viewer in ("viser", "native"):
            if not args.onnx:
                print("Interactive viewer requires --onnx <path> for closed-loop rollout.")
            else:
                env.reset()
                policy = OnnxHandstandPolicy(env, args.onnx)
                if viewer == "viser":
                    ViserPlayViewer(vec_env, policy).run()
                else:
                    NativeMujocoViewer(vec_env, policy).run()
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
