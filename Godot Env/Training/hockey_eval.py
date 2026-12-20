"""Shared helpers for the air hockey training scripts (bc_dagger.py, train_selfplay.py, eval_panel.py).

The single evaluation protocol lives here, so every number in every phase is measured the same way:
deterministic actions, shaping OFF, so each episode ends as a clean win (+1), loss (-1) or draw (0 = timeout or
puck lost); win rate = wins / all episodes.

    parse_spec / parse_list   opponent specs: 'chase', 'random', 'bot:0.5'
    make_env / close_env      launch / stop the exported Godot game with a given opponent
    evaluate / summarize      play full episodes with a model and turn the returns into win / loss / draw stats
    log_jsonl / print_table   logging helpers
    build_model / train_summary / DeadlineStop   PPO helpers
"""
import json
import os
import time

import numpy as np
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor


# ----------------------------------------------------------------------------- opponent specs

def parse_spec(text):
    """'chase', 'random' or 'bot:0.5' -> {"label", "opponent", "bot_speed"}."""
    t = text.strip().lower()
    if t == "chase":   # stage 0: motionless puck, idle opponent, win = hit the puck forward
        return {"label": "chase", "opponent": "chase", "bot_speed": None}
    if t == "random":
        return {"label": "random", "opponent": "random", "bot_speed": None}
    if t.startswith("bot:"):
        speed = float(t.split(":", 1)[1])
        if not 0.2 <= speed <= 1.0:
            raise ValueError(f"bot speed must be in [0.2, 1.0], got {speed}")
        return {"label": f"bot{speed:g}", "opponent": "bot", "bot_speed": speed}
    raise ValueError(f"bad opponent spec {text!r}: use 'chase', 'random' or 'bot:<0.2-1.0>'")


def parse_list(text):
    return [parse_spec(t) for t in text.split(",") if t.strip()]


# ----------------------------------------------------------------------------- environments

def make_env(spec, shaping, n_parallel, env_path, speedup, port=None, tries=3):
    """Launch Godot with the given opponent. Settings travel as env vars read by train_manager.gd."""
    os.environ["HOCKEY_OPPONENT"] = spec["opponent"]
    if spec["bot_speed"] is not None:
        os.environ["HOCKEY_BOT_SPEED"] = str(spec["bot_speed"])
    else:
        os.environ.pop("HOCKEY_BOT_SPEED", None)
    os.environ["HOCKEY_SHAPING"] = str(shaping)
    kwargs = dict(env_path=env_path, n_parallel=n_parallel, speedup=speedup)
    if port is not None:
        kwargs["port"] = port
    for attempt in range(1, tries + 1):
        try:
            return VecMonitor(StableBaselinesGodotEnv(**kwargs))
        except Exception as e:  # port still held by the previous Godot process, slow start, ...
            print(f"[env] launch failed (attempt {attempt}/{tries}): {e}")
            if attempt == tries:
                raise
            time.sleep(5)


def close_env(env, sleep=3.0):
    try:
        env.close()
    except Exception as e:
        print(f"[env] close error (ignored): {e}")
    time.sleep(sleep)  # give the OS time to release the port before the next launch


# ----------------------------------------------------------------------------- evaluation

def summarize(returns, spec, expected):
    """Turn per-episode returns (shaping off: +1 / -1 / 0) into win / loss / draw statistics."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    wins = int((r > 0.5).sum())
    losses = int((r < -0.5).sum())
    draws = n - wins - losses
    # with shaping off every return should be exactly -1, 0 or +1; anything else means the numbers are not clean
    odd = int(((np.abs(r - np.round(r)) > 0.01) | (np.abs(r) > 1.01)).sum()) if n else 0
    d = max(n, 1)
    return {
        "opponent": spec["label"], "n": n, "expected": expected,
        "wins": wins, "losses": losses, "draws": draws,
        "win_rate": wins / d, "loss_rate": losses / d, "draw_rate": draws / d,
        "goal_diff": (wins - losses) / d, "odd": odd,
    }


def evaluate(model, spec, env_path, speedup, per_agent, port=None, max_steps=100_000, sleep=3.0):
    """Play `per_agent` full episodes on every agent of a fresh env (first N per agent, so quick goal
    episodes are not over-represented) with deterministic actions and shaping off."""
    env = make_env(spec, 0.0, 1, env_path, speedup, port)
    steps = 0
    try:
        obs = env.reset()
        returns = [[] for _ in range(env.num_envs)]
        while min(len(r) for r in returns) < per_agent and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, infos = env.step(action)
            steps += 1
            for i, info in enumerate(infos):
                ep = info.get("episode")
                if ep is not None and len(returns[i]) < per_agent:
                    returns[i].append(float(ep["r"]))
        expected = per_agent * env.num_envs
    finally:
        close_env(env, sleep)
    flat = [x for agent in returns for x in agent]
    stats = summarize(flat, spec, expected)
    if stats["n"] < expected:
        print(f"[eval] WARNING: only {stats['n']}/{expected} episodes finished in {steps} steps")
    if stats["odd"]:
        print(f"[eval] WARNING: {stats['odd']} returns are not in {{-1,0,1}} - is shaping really off?")
    return stats


def log_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def print_table(rows, title):
    print(f"\n=== {title} ===")
    print(f"{'opponent':<10} {'win%':>6} {'loss%':>6} {'draw%':>6} {'goal_diff':>10} {'n':>5}")
    for s in rows:
        print(f"{s['opponent']:<10} {100*s['win_rate']:6.1f} {100*s['loss_rate']:6.1f} "
              f"{100*s['draw_rate']:6.1f} {s['goal_diff']:10.2f} {s['n']:5d}")
    print()


class DeadlineStop(BaseCallback):
    def __init__(self, deadline):
        super().__init__()
        self.deadline = deadline

    def _on_step(self) -> bool:
        return not (self.deadline and time.time() > self.deadline)


def build_model(env, load_path=None):
    if load_path:
        return PPO.load(load_path, env=env, device="cpu")
    n_steps = 256
    total = n_steps * env.num_envs  # rollout size must be divisible by the batch size
    batch_size = next((b for b in (1024, 512, 256, 128, 64) if total % b == 0), total)
    print(f"agents (parallel envs): {env.num_envs} | rollout {total} | batch {batch_size}")
    return PPO("MultiInputPolicy", env, n_steps=n_steps, batch_size=batch_size, learning_rate=3e-4,
               gamma=0.99, ent_coef=0.005, verbose=0, device="cpu")


def train_summary(model):
    buf = getattr(model, "ep_info_buffer", None)
    if not buf:
        return {}
    return {"train_ep_rew_mean": float(np.mean([e["r"] for e in buf])),
            "train_ep_len_mean": float(np.mean([e["l"] for e in buf]))}


