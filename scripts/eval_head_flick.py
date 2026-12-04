#!/usr/bin/env python3
"""Unified evaluation, visualization, and ONNX parity tool for HeadFlick policies.

Supports `.pt` / `.pth` training checkpoints (loading actor + obs_normalizer),
exported 61D->14D `.onnx` policies, or a training run / experiment directory
(automatically picking the newest checkpoint).

Examples:
    # 1) Interactive 3D Viser playback of a checkpoint or training run dir
    uv run python scripts/eval_head_flick.py logs/rsl_rl/xgoduck_head_flick/

    # 2) Interactive 3D Viser playback of an exported ONNX policy
    uv run python scripts/eval_head_flick.py head_flick.onnx

    # 3) Batch domain-randomization evaluation across ball positions & seeds
    uv run python scripts/eval_head_flick.py logs/rsl_rl/xgoduck_head_flick/.../model_3000.pt --eval

    # 4) Export .pt -> .onnx and verify numerical parity in MuJoCo rollout
    uv run python scripts/eval_head_flick.py logs/rsl_rl/xgoduck_head_flick/ \
        --export-onnx head_flick.onnx --verify-export

    # 5) Render offline 2x4 contact sheet PNG + animated GIF
    uv run python scripts/eval_head_flick.py head_flick.onnx \
        --save-strip out/head_flick_eval.png --save-gif out/head_flick_eval.gif
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

from mjlab_microduck.robot.xgoduck_constants import XGODUCK_STAND_Z
from mjlab_microduck.tasks import xgoduck_head_flick_mdp as hf_mdp


TASK_ID = "Mjlab-HeadFlick-Flat-XgoDuck"
_CKPT_RE = re.compile(r"^model_(\d+)\.pt$")


def _reset_fixed_yaw_stand(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    stand_z: float = XGODUCK_STAND_Z,
) -> None:
    """Reset robot root pose at env origin facing +X for repeatable evaluation."""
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
    pose[:, 3] = 1.0
    env.sim.data.qpos[ids[:, None], q_adr[None, :]] = pose
    env.sim.data.qvel[ids[:, None], v_adr[None, :]] = 0.0


def _latest_ckpt_in_dir(run_dir: Path) -> Path | None:
    ckpts: list[tuple[int, float, Path]] = []
    for p in run_dir.iterdir():
        if not p.is_file():
            continue
        m = _CKPT_RE.match(p.name)
        if m:
            ckpts.append((int(m.group(1)), p.stat().st_mtime, p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda item: (item[0], item[1]))
    return ckpts[-1][2]


def resolve_policy_path(path_str: str) -> Path:
    """Resolve a `.pt`/`.pth` file, `.onnx` file, or training run/experiment directory."""
    raw = Path(path_str).expanduser()
    if not raw.exists():
        raise FileNotFoundError(f"Policy path does not exist: {raw}")

    if raw.is_file():
        suffix = raw.suffix.lower()
        if suffix not in {".pt", ".pth", ".onnx"}:
            raise ValueError(f"Unsupported policy extension '{raw.suffix}' (expected .pt, .pth, or .onnx): {raw}")
        return raw.resolve()

    direct = _latest_ckpt_in_dir(raw)
    if direct is not None:
        return direct.resolve()

    sub_candidates: list[tuple[float, Path]] = []
    for sub in raw.iterdir():
        if not sub.is_dir():
            continue
        found = _latest_ckpt_in_dir(sub)
        if found is not None:
            sub_candidates.append((found.stat().st_mtime, found))
    if not sub_candidates:
        raise FileNotFoundError(f"No model_<iter>.pt checkpoint found in directory or immediate subdirectories: {raw}")
    sub_candidates.sort(key=lambda item: item[0])
    return sub_candidates[-1][1].resolve()


class _HeadFlickPolicyBase:
    """Shared HeadFlick phase classification & periodic telemetry printer."""

    def __init__(self, env: ManagerBasedRlEnv, *, print_every_s: float = 0.25, quiet: bool = False) -> None:
        self.env = env
        self.mouth_site_id = hf_mdp._find_site_id(env, "mouth_tip")
        self.print_every_steps = max(1, int(round(print_every_s / float(env.step_dt))))
        self.quiet = quiet
        self._step_count = 0
        self.label = "Policy"

    def reset(self) -> None:
        self._step_count = 0

    def phase_name(self, t: float) -> str:
        del t
        st = getattr(self.env, "_hf_state", None)
        if st is None:
            return "Eval"
        if bool(st["head_hit"][0]):
            ramp = float(st["time_since_hit"][0]) / hf_mdp.RISE_DURATION_S
            return "Settled" if ramp >= 0.95 else "Rise"
        if bool(st["dip_ready"][0]):
            return "Flick"
        return "Dip"

    def predict(self, obs: Any) -> torch.Tensor:
        raise NotImplementedError

    def _maybe_log_step(self) -> None:
        if self.quiet or (self._step_count % self.print_every_steps != 0):
            return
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
            f"[t={t:4.2f}s {self.phase_name(t):8s}] pitch={trunk_pitch:+5.1f}deg "
            f"mouth_z={mpos[2]*100:4.1f}cm dip={dip_d:.2f} ready={ready} hit={hit} "
            f"ball=({bp[0]:+.3f},{bp[2]*100:4.1f}cm) v=({bv[0]:+.2f},{bv[2]:+.2f}) step_rew={rew:+.3f}"
        )

    def __call__(self, obs: Any) -> torch.Tensor:
        if hasattr(self.env, "episode_length_buf") and int(self.env.episode_length_buf[0]) == 0:
            self.reset()
        act = self.predict(obs)
        self._maybe_log_step()
        self._step_count += 1
        return act


class PtHeadFlickPolicy(_HeadFlickPolicyBase):
    """Evaluates an RSL-RL `.pt`/`.pth` checkpoint (actor + EmpiricalNormalization)."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        vec_env: RslRlVecEnvWrapper,
        agent_cfg: Any,
        pt_path: str | Path,
        *,
        device: str = "cpu",
        print_every_s: float = 0.25,
        quiet: bool = False,
    ) -> None:
        super().__init__(env, print_every_s=print_every_s, quiet=quiet)
        self.vec_env = vec_env
        self.pt_path = Path(pt_path)
        runner_cls = load_runner_cls(TASK_ID) or OnPolicyRunner
        self.runner = runner_cls(vec_env, asdict(agent_cfg), log_dir=None, device=device)
        self.runner.load(
            str(self.pt_path),
            load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": True, "rnd": False},
            map_location=device,
        )
        self._policy = self.runner.get_inference_policy(device=device)
        self.iteration = getattr(self.runner, "current_learning_iteration", None)
        if self.iteration is not None:
            self.label = f"PT ({self.pt_path.name}, iter={self.iteration})"
        else:
            self.label = f"PT ({self.pt_path.name})"

    def predict(self, obs: Any) -> torch.Tensor:
        td = obs if isinstance(obs, TensorDict) else TensorDict(obs, batch_size=[self.env.num_envs])
        with torch.no_grad():
            act = self._policy(td)
        return act.to(device=self.env.device, dtype=torch.float32)

    def export_onnx(self, onnx_out: str | Path) -> Path:
        out = Path(onnx_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        self.runner.export_policy_to_onnx(str(out.parent), out.name)
        metadata = get_base_metadata(self.runner.env.unwrapped, run_path=str(self.pt_path))
        attach_metadata_to_onnx(str(out), metadata)
        return out


class OnnxHeadFlickPolicy(_HeadFlickPolicyBase):
    """Evaluates an exported 61D->14D ONNX policy inside Mjlab-HeadFlick-Flat-XgoDuck."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        onnx_path: str | Path,
        *,
        print_every_s: float = 0.25,
        quiet: bool = False,
    ) -> None:
        super().__init__(env, print_every_s=print_every_s, quiet=quiet)
        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"Expected 1 input and 1 output in {self.onnx_path}, got {len(inputs)} / {len(outputs)}")
        in_shape = inputs[0].shape
        if not in_shape or in_shape[-1] != 61:
            raise ValueError(f"Expected actor observation dim 61 in {self.onnx_path}, got input shape {in_shape}")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self.label = f"ONNX ({self.onnx_path.name})"

    def predict(self, obs: Any) -> torch.Tensor:
        actor_obs = obs["actor"] if "actor" in obs else obs
        obs_np = actor_obs.detach().cpu().numpy().astype(np.float32, copy=False)
        act = self.session.run([self.output_name], {self.input_name: obs_np})[0]
        return torch.from_numpy(act).to(device=self.env.device, dtype=torch.float32)


def load_policy(
    path: Path,
    env: ManagerBasedRlEnv,
    vec_env: RslRlVecEnvWrapper,
    agent_cfg: Any,
    *,
    device: str = "cpu",
    print_every_s: float = 0.25,
    quiet: bool = False,
) -> PtHeadFlickPolicy | OnnxHeadFlickPolicy:
    if path.suffix.lower() == ".onnx":
        return OnnxHeadFlickPolicy(env, path, print_every_s=print_every_s, quiet=quiet)
    return PtHeadFlickPolicy(
        env, vec_env, agent_cfg, path, device=device, print_every_s=print_every_s, quiet=quiet
    )


def set_ball_offset(env: ManagerBasedRlEnv, ball_x: float, ball_y: float, ball_noise: float = 0.0) -> None:
    """Update reset_ball offset cleanly for both cfg and live EventManager."""
    params = {"offset": (ball_x, ball_y), "noise_xy": ball_noise}
    env.cfg.events["reset_ball"].params.update(params)
    term_cfg = env.event_manager.get_term_cfg("reset_ball")
    term_cfg.params.update(params)


def build_eval_env(
    *,
    ball_x: float,
    ball_y: float,
    ball_noise: float,
    random_yaw: bool,
    seed: int,
    total_s: float,
    azimuth: float,
    distance: float,
    elevation: float,
    device: str,
    render_mode: str | None,
) -> tuple[ManagerBasedRlEnv, RslRlVecEnvWrapper, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env_cfg = load_env_cfg(TASK_ID, play=True)
    agent_cfg = load_rl_cfg(TASK_ID)

    env_cfg.scene.num_envs = 1
    env_cfg.seed = seed
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), float(total_s) + 0.25)

    if not random_yaw:
        env_cfg.events["reset_base"].params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        env_cfg.events["set_ground_state"].func = _reset_fixed_yaw_stand
        env_cfg.events["set_ground_state"].params = {"stand_z": XGODUCK_STAND_Z}

    env_cfg.events["reset_ball"].params["offset"] = (ball_x, ball_y)
    env_cfg.events["reset_ball"].params["noise_xy"] = ball_noise

    env_cfg.viewer.origin_type = env_cfg.viewer.OriginType.WORLD
    env_cfg.viewer.body_name = None
    env_cfg.viewer.distance = distance
    env_cfg.viewer.elevation = elevation
    env_cfg.viewer.azimuth = azimuth
    env_cfg.viewer.lookat = (0.24, 0.0, 0.05)
    env_cfg.viewer.width = 520
    env_cfg.viewer.height = 360

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    return env, vec_env, agent_cfg


def _select_strip_indices(
    times: list[float],
    t_min_mouth_z: float,
    t_head_hit: float | None,
) -> list[int]:
    n = len(times)
    if n <= 7:
        return np.linspace(0, max(0, n - 1), 7).round().astype(int).tolist()

    t_end = times[-1]
    if t_head_hit is not None and t_end > 0.3:
        t_dip = max(0.05 * t_end, t_min_mouth_z)
        t_mid_dip = 0.55 * t_dip
        t_hit = max(t_dip, t_head_hit)
        t_loft = min(t_end, t_hit + 0.14)
        t_rise = min(t_end, t_hit + 0.55)
        cand_ts = [0.0, t_mid_dip, t_dip, t_hit, t_loft, t_rise, t_end]
        raw = [min(range(n), key=lambda i: abs(times[i] - ts)) for ts in cand_ts]
        # Nudge duplicates forward when possible so adjacent panels stay distinct.
        dedup: list[int] = []
        for idx in raw:
            if dedup and idx <= dedup[-1]:
                idx = min(n - 1, dedup[-1] + 1)
            dedup.append(idx)
        if len(set(dedup)) >= 5:
            return dedup
    return np.linspace(0, n - 1, 7).round().astype(int).tolist()


def _save_strip_and_gif(
    *,
    frames: list[np.ndarray],
    times: list[float],
    mz_cm_hist: list[float],
    bz_cm_hist: list[float],
    vx_hist: list[float],
    vz_hist: list[float],
    pitch_hist: list[float],
    phases: list[str],
    summary: dict[str, Any],
    policy_label: str,
    step_dt: float,
    strip_path: str | None,
    gif_path: str | None,
) -> None:
    if not frames:
        return

    if gif_path:
        out_gif = Path(gif_path).expanduser()
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        stride = max(1, int(round(0.04 / step_dt)))
        pil_frames = [Image.fromarray(f) for f in frames[::stride]]
        pil_frames[0].save(
            out_gif,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(round(stride * step_dt * 1000)),
            loop=0,
        )
        print(f"Saved GIF: {out_gif} ({len(pil_frames)} frames)")

    if strip_path:
        out_png = Path(strip_path).expanduser()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        indices = _select_strip_indices(times, summary["t_min_mouth_z"], summary["t_head_hit"])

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
                fontsize=8.5,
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
            f"Ret={summary['total_return']:.1f}  min_mz={summary['min_mouth_z']*100:.1f}cm  "
            f"Trav={summary['ball_travel']:.2f}m",
            fontsize=9.2,
        )
        l1, lb1 = ax_plot.get_legend_handles_labels()
        l2, lb2 = ax_plot_r.get_legend_handles_labels()
        ax_plot.legend(l1 + l2, lb1 + lb2, fontsize=7.2, loc="upper right")

        fig.suptitle(
            f"{TASK_ID} — {policy_label} (MuJoCo HLS1910 BAM + Backlash)",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved keyframe strip: {out_png}")


def rollout_episode(
    env: ManagerBasedRlEnv,
    vec_env: RslRlVecEnvWrapper,
    policy: _HeadFlickPolicyBase,
    *,
    total_s: float,
    compare_policy: _HeadFlickPolicyBase | None = None,
    strip_path: str | None = None,
    gif_path: str | None = None,
) -> dict[str, Any]:
    """Run one deterministic evaluation rollout without auto-reset masking termination."""
    orig_auto_reset = env.cfg.auto_reset
    want_render = bool(strip_path or gif_path) and (env.render_mode == "rgb_array")

    frames: list[np.ndarray] = []
    times: list[float] = []
    mz_cm_hist: list[float] = []
    bx_vx_hist: list[float] = []
    vz_hist: list[float] = []
    bz_cm_hist: list[float] = []
    pitch_hist: list[float] = []
    phases: list[str] = []

    try:
        env.cfg.auto_reset = False
        env.reset()
        policy.reset()
        obs = vec_env.get_observations()

        robot = env.scene["robot"]
        ball = env.scene["ball"]
        mouth_site_id = hf_mdp._find_site_id(env, "mouth_tip")
        ball_init = ball.data.root_link_pos_w[0].clone()
        st = env._hf_state
        fwd = st["spawn_fwd_xy"][0].clone()

        mz0 = float(env.sim.data.site_xpos[0, mouth_site_id, 2])
        bz0 = float(ball_init[2])
        min_mouth_z = mz0
        t_min_mouth_z = 0.0
        max_ball_z = bz0
        pre_strike_disp = 0.0
        peak_vx = 0.0
        peak_vz = 0.0
        dip_ready = False
        head_hit = False
        t_head_hit: float | None = None
        foot_foul = False
        nf_hit = False
        terminated = False
        truncated = False
        term_reason = "none"
        total_return = 0.0
        diff_max = 0.0
        diff_sum = 0.0
        diff_steps = 0

        if want_render:
            f0 = env.render()
            if f0 is not None:
                frames.append(f0)
                times.append(0.0)
                mz_cm_hist.append(mz0 * 100.0)
                bz_cm_hist.append(bz0 * 100.0)
                bx_vx_hist.append(0.0)
                vz_hist.append(0.0)
                pg0 = torch.nan_to_num(robot.data.projected_gravity_b[0], nan=0.0)
                pitch_hist.append(math.degrees(float(torch.atan2(pg0[0], -pg0[2]))))
                phases.append(policy.phase_name(0.0))

        n_steps = max(1, int(round(total_s / float(env.step_dt))))
        for k in range(n_steps):
            act = policy(obs)
            if compare_policy is not None:
                ref_act = compare_policy.predict(obs)
                step_diff = torch.abs(act - ref_act)
                diff_max = max(diff_max, float(step_diff.max()))
                diff_sum += float(step_diff.mean())
                diff_steps += 1

            obs, rew, _, _ = vec_env.step(act)
            total_return += float(rew[0])

            t = (k + 1) * float(env.step_dt)
            st = env._hf_state
            mp_z = float(env.sim.data.site_xpos[0, mouth_site_id, 2])
            bp = ball.data.root_link_pos_w[0]
            bv = ball.data.root_link_lin_vel_w[0]
            vx = float(torch.dot(bv[:2], fwd))
            vz = float(bv[2])
            pg = torch.nan_to_num(robot.data.projected_gravity_b[0], nan=0.0)
            tp_deg = math.degrees(float(torch.atan2(pg[0], -pg[2])))

            if mp_z < min_mouth_z:
                min_mouth_z = mp_z
                t_min_mouth_z = t
            if not bool(st["head_hit"][0]):
                disp = float(torch.linalg.norm(bp[:2] - ball_init[:2]))
                pre_strike_disp = max(pre_strike_disp, disp)
            peak_vx = max(peak_vx, vx)
            peak_vz = max(peak_vz, vz)
            max_ball_z = max(max_ball_z, float(bp[2]))
            dip_ready = dip_ready or bool(st["dip_ready"][0])
            if bool(st["head_hit"][0]) and not head_hit:
                head_hit = True
                t_head_hit = t
            foot_foul = foot_foul or bool(st["foot_hit_first"][0])

            term_dones = env.termination_manager._term_dones
            if bool(term_dones["non_foot_ground_contact"][0]) or bool(
                hf_mdp.non_foot_ground_contact(env, sensor_name="non_foot_ground_contact")[0]
            ):
                nf_hit = True

            if want_render:
                fr = env.render()
                if fr is not None:
                    frames.append(fr)
                    times.append(t)
                    mz_cm_hist.append(mp_z * 100.0)
                    bz_cm_hist.append(float(bp[2]) * 100.0)
                    bx_vx_hist.append(vx)
                    vz_hist.append(vz)
                    pitch_hist.append(tp_deg)
                    phases.append(policy.phase_name(t))

            if bool(env.reset_terminated[0]):
                terminated = True
                for name in ("fell_over", "non_foot_ground_contact", "nan_state"):
                    if name in term_dones and bool(term_dones[name][0]):
                        term_reason = name
                        break
                else:
                    term_reason = "terminated"
                break
            if bool(env.reset_time_outs[0]):
                truncated = True
                term_reason = "time_out"
                break

        end_bp = ball.data.root_link_pos_w[0]
        ball_travel = float(torch.dot(end_bp[:2] - ball_init[:2], fwd))
        pg_end = torch.nan_to_num(robot.data.projected_gravity_b[0], nan=0.0)
        final_pitch_deg = math.degrees(math.atan2(float(pg_end[0]), -float(pg_end[2])))
        final_trunk_z = float(robot.data.root_link_pos_w[0, 2] - env.scene.terrain.env_origins[0, 2])
        final_mouth_z = float(env.sim.data.site_xpos[0, mouth_site_id, 2] - env.scene.terrain.env_origins[0, 2])
        max_jvel = float(torch.max(torch.abs(robot.data.joint_vel[0])))
        both_feet = bool(env._hf_state["both_feet"][0])
        settled = (
            (not terminated)
            and head_hit
            and both_feet
            and abs(final_pitch_deg) < 6.0
            and max_jvel < 0.8
            and final_trunk_z >= XGODUCK_STAND_Z - 0.018
            and final_mouth_z >= 0.16
        )
        success = (
            (not terminated)
            and (not nf_hit)
            and (not foot_foul)
            and dip_ready
            and head_hit
            and settled
            and pre_strike_disp < 0.005
        )

        summary: dict[str, Any] = {
            "success": success,
            "terminated": terminated,
            "truncated": truncated,
            "term_reason": term_reason,
            "nf_hit": nf_hit,
            "foot_foul": foot_foul,
            "dip_ready": dip_ready,
            "head_hit": head_hit,
            "t_head_hit": t_head_hit,
            "t_min_mouth_z": t_min_mouth_z,
            "settled": settled,
            "min_mouth_z": min_mouth_z,
            "pre_strike_disp": pre_strike_disp,
            "peak_vx": peak_vx,
            "peak_vz": peak_vz,
            "max_ball_z": max_ball_z,
            "ball_travel": ball_travel,
            "final_pitch_deg": final_pitch_deg,
            "final_trunk_z": final_trunk_z,
            "final_mouth_z": final_mouth_z,
            "max_joint_vel": max_jvel,
            "total_return": total_return,
            "steps": k + 1,
            "duration_s": (k + 1) * float(env.step_dt),
        }
        if compare_policy is not None:
            summary["compare_max_abs_diff"] = diff_max
            summary["compare_mean_abs_diff"] = diff_sum / max(1, diff_steps)

        if want_render:
            _save_strip_and_gif(
                frames=frames,
                times=times,
                mz_cm_hist=mz_cm_hist,
                bz_cm_hist=bz_cm_hist,
                vx_hist=bx_vx_hist,
                vz_hist=vz_hist,
                pitch_hist=pitch_hist,
                phases=phases,
                summary=summary,
                policy_label=policy.label,
                step_dt=float(env.step_dt),
                strip_path=strip_path,
                gif_path=gif_path,
            )

        return summary
    finally:
        env.cfg.auto_reset = orig_auto_reset
        env.reset()


def run_eval_suite(
    policy_path: Path,
    *,
    ball_xs: list[float],
    seeds: list[int],
    ball_y: float,
    ball_noise: float,
    random_yaw: bool,
    total_s: float,
    fast: bool,
    device: str,
    save_json: str | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    shared_env = shared_vec = shared_policy = None

    try:
        if fast:
            shared_env, shared_vec, shared_cfg = build_eval_env(
                ball_x=ball_xs[0],
                ball_y=ball_y,
                ball_noise=ball_noise,
                random_yaw=random_yaw,
                seed=seeds[0],
                total_s=total_s,
                azimuth=124.0,
                distance=0.80,
                elevation=-24.0,
                device=device,
                render_mode=None,
            )
            shared_policy = load_policy(policy_path, shared_env, shared_vec, shared_cfg, device=device, quiet=True)
            policy_label = shared_policy.label
        else:
            policy_label = policy_path.name

        print(f"\nEvaluating {policy_path} across {len(ball_xs)} ball_x x {len(seeds)} seeds (fast={fast}):")
        header = (
            f"{'bx':>6s} {'seed':>4s} {'ok':>5s} {'term':>10s} {'nf':>5s} {'foul':>5s} "
            f"{'rdy':>5s} {'hit':>5s} {'stl':>5s} {'min_mz':>7s} {'pre':>7s} "
            f"{'vx':>5s} {'vz':>6s} {'max_bz':>7s} {'trav':>6s} {'ret':>6s}"
        )
        print(header)
        print("-" * len(header))

        for bx in ball_xs:
            for seed in seeds:
                if fast:
                    assert shared_env is not None and shared_vec is not None and shared_policy is not None
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    set_ball_offset(shared_env, bx, ball_y, ball_noise)
                    res = rollout_episode(shared_env, shared_vec, shared_policy, total_s=total_s)
                else:
                    env, vec_env, agent_cfg = build_eval_env(
                        ball_x=bx,
                        ball_y=ball_y,
                        ball_noise=ball_noise,
                        random_yaw=random_yaw,
                        seed=seed,
                        total_s=total_s,
                        azimuth=124.0,
                        distance=0.80,
                        elevation=-24.0,
                        device=device,
                        render_mode=None,
                    )
                    try:
                        pol = load_policy(policy_path, env, vec_env, agent_cfg, device=device, quiet=True)
                        policy_label = pol.label
                        res = rollout_episode(env, vec_env, pol, total_s=total_s)
                    finally:
                        vec_env.close()

                row = {"ball_x": bx, "seed": seed, **res}
                rows.append(row)
                term_str = res["term_reason"] if res["terminated"] else "False"
                print(
                    f"{bx:6.3f} {seed:4d} {str(res['success']):>5s} {term_str:>10s} "
                    f"{str(res['nf_hit']):>5s} {str(res['foot_foul']):>5s} "
                    f"{str(res['dip_ready']):>5s} {str(res['head_hit']):>5s} {str(res['settled']):>5s} "
                    f"{res['min_mouth_z']*100:5.2f}cm {res['pre_strike_disp']:6.4f}m "
                    f"{res['peak_vx']:5.2f} {res['peak_vz']:+6.2f} {res['max_ball_z']*100:5.2f}cm "
                    f"{res['ball_travel']:5.2f}m {res['total_return']:6.2f}"
                )
    finally:
        if shared_vec is not None:
            shared_vec.close()

    n = len(rows)
    if n > 0:
        n_ok = sum(1 for r in rows if r["success"])
        n_term = sum(1 for r in rows if r["terminated"])
        n_nf = sum(1 for r in rows if r["nf_hit"])
        n_hit = sum(1 for r in rows if r["head_hit"])
        n_settled = sum(1 for r in rows if r["settled"])
        print("\n=== Aggregate Summary ===")
        print(f"Policy   : {policy_label} ({policy_path})")
        print(
            f"Rates    : success={n_ok}/{n} ({100*n_ok/n:.1f}%) | hit={n_hit}/{n} | "
            f"settled={n_settled}/{n} | terminated={n_term}/{n} | nf_contact={n_nf}/{n}"
        )
        print(
            f"Means    : return={np.mean([r['total_return'] for r in rows]):.2f} | "
            f"min_mz={np.mean([r['min_mouth_z']*100 for r in rows]):.2f}cm | "
            f"vx={np.mean([r['peak_vx'] for r in rows]):.2f}m/s | "
            f"vz={np.mean([r['peak_vz'] for r in rows]):+.2f}m/s | "
            f"travel={np.mean([r['ball_travel'] for r in rows]):.2f}m"
        )

    if save_json:
        out_json = Path(save_json).expanduser()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"policy": str(policy_path), "policy_label": policy_label, "fast": fast, "trials": rows}
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report: {out_json}")

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate & visualize trained XgoDuck HeadFlick (.pt / .onnx).")
    parser.add_argument(
        "policy",
        type=str,
        help="Path to .pt/.pth checkpoint, .onnx file, or training run/experiment directory.",
    )
    parser.add_argument(
        "--viewer",
        choices=("viser", "native", "none"),
        default=None,
        help="Viewer backend (default: 'none' if --eval/--save-strip/--save-gif/--compare/--export-onnx is set, else 'viser').",
    )
    parser.add_argument("--eval", action="store_true", help="Run multi ball_x x seed evaluation suite.")
    parser.add_argument("--fast", action="store_true", help="Reuse one env across --eval trials (reset DR only).")
    parser.add_argument("--ball-xs", type=str, default="0.182,0.192,0.200", help="Comma-separated ball X offsets (m) for --eval.")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,42", help="Comma-separated seeds for --eval.")
    parser.add_argument("--save-json", type=str, default=None, help="Save --eval metrics table as JSON.")

    parser.add_argument("--ball-x", type=float, default=hf_mdp.BALL_OFFSET_X, help="Ball forward X offset (m) for single rollout/viewer.")
    parser.add_argument("--ball-y", type=float, default=hf_mdp.BALL_OFFSET_Y, help="Ball lateral Y offset (m).")
    parser.add_argument("--ball-noise", type=float, default=0.0, help="Uniform XY ball placement noise (m).")
    parser.add_argument("--random-yaw", action="store_true", help="Allow random initial yaw instead of facing +X.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for single rollout/viewer.")
    parser.add_argument("--total-s", type=float, default=4.0, help="Evaluation rollout duration (s).")

    parser.add_argument("--save-strip", type=str, default=None, help="Save 2x4 adaptive keyframe strip PNG.")
    parser.add_argument("--save-gif", type=str, default=None, help="Save animated GIF.")
    parser.add_argument("--azimuth", type=float, default=124.0, help="Camera azimuth (deg).")
    parser.add_argument("--distance", type=float, default=0.80, help="Camera distance (m).")
    parser.add_argument("--elevation", type=float, default=-24.0, help="Camera elevation (deg).")

    parser.add_argument("--export-onnx", type=str, default=None, help="Export loaded .pt checkpoint to an .onnx file.")
    parser.add_argument("--verify-export", action="store_true", help="Compare .pt and newly exported .onnx step-by-step.")
    parser.add_argument("--compare", type=str, default=None, help="Secondary .pt/.onnx policy to compare action diff against.")

    parser.add_argument("--device", type=str, default="cpu", help="Torch/env device (default: cpu).")
    parser.add_argument("--print-every", type=float, default=0.25, help="Telemetry log interval (s).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    policy_path = resolve_policy_path(args.policy)

    want_media = bool(args.save_strip or args.save_gif)
    want_offline = bool(args.eval or want_media or args.compare or args.export_onnx or args.verify_export)
    viewer = args.viewer if args.viewer is not None else ("none" if want_offline else "viser")
    render_mode = "rgb_array" if want_media else None

    if args.verify_export and not args.export_onnx:
        raise ValueError("--verify-export requires --export-onnx <output.onnx>")

    need_single_env = (viewer != "none") or want_media or bool(args.export_onnx or args.compare)
    compare_path = resolve_policy_path(args.compare) if args.compare else None

    if need_single_env:
        env, vec_env, agent_cfg = build_eval_env(
            ball_x=args.ball_x,
            ball_y=args.ball_y,
            ball_noise=args.ball_noise,
            random_yaw=args.random_yaw,
            seed=args.seed,
            total_s=args.total_s,
            azimuth=args.azimuth,
            distance=args.distance,
            elevation=args.elevation,
            device=args.device,
            render_mode=render_mode,
        )
        try:
            policy = load_policy(
                policy_path,
                env,
                vec_env,
                agent_cfg,
                device=args.device,
                print_every_s=args.print_every,
                quiet=False,
            )

            exported_onnx: Path | None = None
            if args.export_onnx:
                if not isinstance(policy, PtHeadFlickPolicy):
                    raise ValueError("--export-onnx requires a .pt/.pth checkpoint (or directory containing one).")
                exported_onnx = policy.export_onnx(args.export_onnx)
                print(f"Exported ONNX: {exported_onnx}")

            compare_pol: _HeadFlickPolicyBase | None = None
            if args.verify_export:
                assert exported_onnx is not None
                compare_pol = OnnxHeadFlickPolicy(env, exported_onnx, quiet=True)
            elif compare_path is not None:
                compare_pol = load_policy(compare_path, env, vec_env, agent_cfg, device=args.device, quiet=True)

            if want_media or compare_pol is not None:
                summary = rollout_episode(
                    env,
                    vec_env,
                    policy,
                    total_s=args.total_s,
                    compare_policy=compare_pol,
                    strip_path=args.save_strip,
                    gif_path=args.save_gif,
                )
                print(
                    f"\nSingle-episode summary ({policy.label}): return={summary['total_return']:.2f}, "
                    f"min_mouth_z={summary['min_mouth_z']*100:.2f}cm, pre_disp={summary['pre_strike_disp']:.4f}m, "
                    f"peak_vx={summary['peak_vx']:.2f}m/s, peak_vz={summary['peak_vz']:+.2f}m/s, "
                    f"max_ball_z={summary['max_ball_z']*100:.2f}cm, travel={summary['ball_travel']:.2f}m, "
                    f"dip_ready={summary['dip_ready']}, head_hit={summary['head_hit']}, settled={summary['settled']}, "
                    f"terminated={summary['terminated']} ({summary['term_reason']})"
                )
                if "compare_max_abs_diff" in summary:
                    print(
                        f"Parity check vs {compare_pol.label}: "
                        f"max_abs_diff={summary['compare_max_abs_diff']:.3e}, "
                        f"mean_abs_diff={summary['compare_mean_abs_diff']:.3e}"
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

    if args.eval:
        ball_xs = [float(x.strip()) for x in args.ball_xs.split(",") if x.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        run_eval_suite(
            policy_path,
            ball_xs=ball_xs,
            seeds=seeds,
            ball_y=args.ball_y,
            ball_noise=args.ball_noise,
            random_yaw=args.random_yaw,
            total_s=args.total_s,
            fast=args.fast,
            device=args.device,
            save_json=args.save_json,
        )


if __name__ == "__main__":
    main()
