---
name: xgoduck-rl-action-workflow
description: >-
  Use this skill when designing, debugging, evaluating, packaging, or resuming
  reinforcement learning action tasks for XgoDuck (mjlab_microduck) in MuJoCo,
  including reward shaping against reward hacking, local preview verification,
  .pt/.onnx evaluation, and remote GPU training preparation.
---

# XgoDuck RL Action Development & Verification Workflow

Follow this end-to-end workflow whenever creating a new XgoDuck RL action task
or fixing reward hacking / posture regressions on an existing task.

## 1. Architecture & Physics Alignment (Local First)

1. Keep the unified **61D blind actor / asymmetric critic / 14D action**
   interface (`XGODUCK_STANDUP_ROBOT_CFG`, HLS1910 BAM + ±1.5° backlash) so
   new policies hot-swap cleanly in `scripts/infer_policy.py` and support
   checkpoint resumption after reward tuning.
2. Match MuJoCo solver settings to task complexity: for flat single-object
   tasks, `solver="newton"`, `integrator="implicitfast"`, `iterations=12`,
   `ls_iterations=20`, `nconmax=64` is sufficient and fast.
3. Verify geometry, clearances, and `non_foot_ground_contact` locally across
   multiple DR seeds before GPU training (e.g., check that `head_pitch` /
   forehead geometry never grazes `z=0` during deep dips, and calibrate reward
   normalization to real physical scales such as ball radius `0.035 m` and
   achievable loft height/velocity).
4. **Non-foot ground support friction**: `XGODUCK_COLLISION` defaults all
   non-foot geoms to `condim=1` (frictionless). Any task that uses the head,
   back, or trunk as a ground support/pivot (e.g., StandUp, Handstand) MUST
   override `condim=3`, `priority=1`, `friction` on those geoms (and apply
   friction DR **after** `configure_xgoduck_physics(cfg)`).
5. **PyTorch `qpos` reset indexing**: Always write
   `env.sim.data.qpos[env_ids[:, None], cols] = val` (never
   `qpos[env_ids][:, cols] = val`, which writes to a temporary copy silently).
6. Set `max_iterations` near curriculum completion (~`3000–4000` when all
   curriculum stages saturate by iteration `2500`).

## 2. Anti-Reward-Hack Reward Design

1. **One-time monotonic impulse (`peak / paid` diff) for transient phases**:
   Never pay per-step annuities for intermediate or impulsive achievements
   (such as dip depth, ball launch velocity, or ball loft). Otherwise the
   policy learns to strike prematurely to farm seconds of annuity and then
   freeze in a safe crouch.
2. **Reserve continuous annuities for final steady-state stance**: Only the
   target post-action standing/stillness terms should pay per step to episode
   end.
3. **Stateless 61D terminal separation + complete recovery gradient**:
   - Separate final stand head angles (`POST_STAND_HEAD_RAD = (+30°, +30°, 0, 0)`)
     from `t=0` HOME (`(+20°, +20°, 0, 0)`) to prevent infinite re-trigger loops.
   - During follow-through rise, reward direct progress toward upright height
     and head-up target rather than tracking a slow latched-low ramp that pulls
     fast motions back down.
   - Combine height-gated smooth shaping (`stand_shaping`), explicit
     post-window crouch + head-tuck penalty (`trunk_z`, `mouth_z`, and
     `_NECK_JOINTS` error), and sharp terminal composite precision.
4. **Large-pose / bidirectional transitions (`StandUp` / `Handstand` paradigm)**:
   - Prefer **organic discovery** (no prescribed mid-transition waypoints),
     **zero attempt-tax during discovery** (`ang_vel_overspeed` / `body_ang_vel`
     at `0.0` until iter `~2000`, then ramped), and **Easy → Hard** spawn
     curricula (start with high target/lying spawns before ramping standing
     spawns).
   - Pair **wide additive shaping** (height `std=0.05`, pose `std=0.5`,
     foot-lift / head-up) with **sharp multiplicative `*_balance_composite`**
     terms, and gate intermediate shaping against transitional camping (e.g.
     head+feet tripod) plus a light camping penalty.
   - For multi-joint `stillness` / velocity penalties, always use **RMS** across
     the 14 joints (`sqrt((v**2).mean(-1))`), never 14D L2 norm (which inflates
     by $\sqrt{14}\approx 3.74\times$ and collapses `stillness` to `0.0000`).

## 3. Local Verification & Anti-Hack Regression Check

1. **Reward sanity check before GPU**: Whenever modifying rewards to fix a bad
   trained policy, evaluate both the broken `.onnx` and a clean scripted
   reference trajectory under the new reward function over a full episode and
   confirm a large positive return margin (`scripted >> broken`) before
   launching GPU training.
2. **Verify both numbers and rendered frames**:
   - Do not rely on `pitch` and `joint_vel` alone for `settled` checks; assert
     final `trunk_z` and `mouth_z` meet upright standing thresholds.
   - Always render and visually inspect a 2×4 contact sheet (`--save-strip`)
     alongside batch DR evaluation (`--eval`).
3. **Smoke test training mode**: Run `play=False` with `num_envs=4` for 100
   random steps plus a partial `env.reset(env_ids=...)` check to confirm zero
   NaNs and clean per-env state reset.

## 4. GPU Training, Resume & TensorBoard Monitoring

1. If only reward terms/weights changed (61D/88D/14D interfaces unchanged),
   resume from the latest `.pt` checkpoint rather than retraining from scratch:
   `uv run train <TaskId> --env.scene.num-envs 4096 --agent.resume True --agent.load-run <run_dir> --agent.load-checkpoint <model_XXXX.pt> --agent.max-iterations <extra_iters>`
2. Check TensorBoard scalars from SSH if no browser port is forwarded by
   inspecting `EventAccumulator` on the latest `events.out.tfevents.*` file,
   verifying phase trigger rates, physical heights/velocities, and
   `stand_composite` together. Inspect **all** `Episode_Reward/*` scalars
   around iter `1000–1500` and export a mid-run `.onnx` with
   `uv run python scripts/export.py <TaskId> --checkpoint-file ... --onnx-file ... --device cpu`
   (zero GPU VRAM) for early 2×4 strip inspection before committing to 4000+ iters.
3. In Docker containers without `--pid=host`, `nvidia-smi` hides running
   processes; verify GPU activity with
   `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv`.

## 5. Clean Source Packaging & Remote Sync

1. Package clean source archives with macOS resource forks stripped:
   `COPYFILE_DISABLE=1 tar -czf <archive>.tar.gz -C <parent> --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' --exclude='._*' xgoduck_rl/.gitattributes xgoduck_rl/.gitignore xgoduck_rl/LICENSE xgoduck_rl/README.md xgoduck_rl/pyproject.toml xgoduck_rl/uv.lock xgoduck_rl/scripts xgoduck_rl/src xgoduck_rl/vendor`
2. Verify zero `.git`, `.venv`, `out/`, `logs/`, `*.onnx`, `*.pt`, `__pycache__`,
   or `._*` entries in the archive, and never create git commits unless
   explicitly asked.
3. When updating a remote GPU machine where `uv.lock` is unchanged, preserve
   `.venv/`, `~/.cache/warp`, and unrelated `logs/rsl_rl/` runs; delete only
   stale `src/`, `scripts/`, `vendor/` before unpacking and running `uv sync`.
