"""PPO training for the air hockey simulation (Godot RL Agents + Stable-Baselines3).

In the editor (Godot open on training/train.tscn, then F6):
    python training/train_sb3.py --timesteps 300000

Exported Linux build, headless (e.g. on Kaggle):
    python train_sb3.py --env_path game/hockey_train.x86_64 --n_parallel 3 --speedup 8 \
        --opponent random --max_minutes 60 --name hockey_random
"""
import argparse
import os
import pathlib
import time

import torch as th
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor

p = argparse.ArgumentParser()
p.add_argument("--env_path", default=None, help="exported game; omit to train live in the editor")
p.add_argument("--n_parallel", type=int, default=1, help="Godot processes (needs --env_path)")
p.add_argument("--speedup", type=int, default=1)
p.add_argument("--timesteps", type=int, default=100_000_000)
p.add_argument("--max_minutes", type=float, default=None, help="stop (and save) after this long")
p.add_argument("--load", default=None, help="checkpoint .zip to continue from")
p.add_argument("--name", default="hockey")
p.add_argument("--opponent", default=None, choices=["chase", "random", "bot", "selfplay", "mixed"])
p.add_argument("--bot_speed", type=float, default=None)
p.add_argument("--shaping", type=float, default=None)
p.add_argument("--onnx", default=None, help="also export the final policy to this .onnx path")
p.add_argument("--torch_threads", type=int, default=1)
args = p.parse_args()

th.set_num_threads(args.torch_threads)  # leave CPU cores to the Godot processes

# read by train_manager.gd inside Godot (the Godot processes inherit these variables)
for key, val in (("HOCKEY_OPPONENT", args.opponent), ("HOCKEY_BOT_SPEED", args.bot_speed), ("HOCKEY_SHAPING", args.shaping)):
    if val is not None:
        os.environ[key] = str(val)

env_kwargs = {}
if args.env_path:
    env_kwargs = dict(env_path=args.env_path, n_parallel=args.n_parallel, speedup=args.speedup)
env = VecMonitor(StableBaselinesGodotEnv(**env_kwargs))

n_envs = env.num_envs
n_steps = 256
total = n_steps * n_envs  # PPO needs rollout size divisible by batch size
batch_size = next((b for b in (1024, 512, 256, 128, 64) if total % b == 0), total)
print(f"agents (parallel envs): {n_envs} | rollout {total} | batch {batch_size}")


class TimeLimit(BaseCallback):
    def __init__(self, minutes):
        super().__init__()
        self.deadline = time.time() + minutes * 60 if minutes else None

    def _on_step(self) -> bool:
        return not (self.deadline and time.time() > self.deadline)


if args.load:
    model = PPO.load(args.load, env=env, device="cpu")
else:
    model = PPO(
        "MultiInputPolicy",
        env,
        n_steps=n_steps,
        batch_size=batch_size,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.005,
        verbose=1,
        device="cpu",
    )

out_dir = pathlib.Path("checkpoints") / args.name
out_dir.mkdir(parents=True, exist_ok=True)
callbacks = [
    CheckpointCallback(save_freq=max(50_000 // n_envs, 1), save_path=str(out_dir), name_prefix=args.name),
    TimeLimit(args.max_minutes),
]
try:
    model.learn(total_timesteps=args.timesteps, callback=callbacks, reset_num_timesteps=not args.load)
finally:
    final = pathlib.Path("checkpoints") / f"{args.name}_final"
    model.save(str(final))
    print(f"saved {final}.zip")
    env.close()

if args.onnx:
    try:
        try:
            from godot_rl.wrappers.onnx.stable_baselines_export import export_ppo_model_as_onnx as export_onnx
        except ImportError:
            from godot_rl.wrappers.onnx.stable_baselines_export import export_model_as_onnx as export_onnx
        export_onnx(model, str(pathlib.Path(args.onnx).with_suffix(".onnx")))
        print("exported ONNX:", args.onnx)
    except Exception as e:  # ONNX export is optional; the .zip checkpoint is what matters
        print("ONNX export failed (not critical):", e)
