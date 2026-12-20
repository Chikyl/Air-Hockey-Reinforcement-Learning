"""Imitation learning (DAgger) from the scripted bot, as the starting point for PPO and snapshot self-play.

Why DAgger and not plain cloning: a policy trained only on the expert's own states drifts into states the expert
never visited and has no idea what to do there. So we repeat:  roll out (the student plays, the teacher
only LABELS what it would have done in every visited state)  ->  add to the dataset  ->  regress the student on it.
Iteration 0 is driven by the teacher itself (beta = 1); later a fraction beta = 0.5 / iteration of the agents
is still driven by the teacher (with a little action noise), the rest by the student.

The teacher is a Python port of table.gd's `_bot_action` (including its go-around-the-puck step) at full speed and without aim error. It is a pure
function of the 12-float observation, so no Godot changes are needed. (Geometry constants are copied from
table.gd: change them here if you change the table.)

    python bc_dagger.py --env_path game/hockey_train.x86_64 --name bc
then:
    python train_selfplay.py --env_path game/hockey_train.x86_64 --load checkpoints/bc/latest.zip --warmup_steps 50000
"""
import argparse
import pathlib
import os
import time

import numpy as np
import torch as th
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from stable_baselines3 import PPO

import hockey_eval as tl

# ---- geometry, copied from table.gd / mallet.gd -------------------------------------------------------------
WIDTH, HEIGHT, GOAL_WIDTH = 800.0, 400.0, 160.0
PUCK_R, MALLET_R = 14.0, 28.0
HW, HH = WIDTH / 2, HEIGHT / 2


def teacher_actions(obs, speed=1.0):
    """obs: (n, 12) in the agent's mirrored frame (own goal on the left). Returns (n, 2) actions in [-1, 1].
    Same logic as table.gd `_bot_action` for the left side (without aim noise):
      puck on the opponent's half -> guard the goal;
      puck on our half -> get BEHIND it (goal side) and push it forward. If the mallet is on the wrong side of the
      puck it goes AROUND it first (slide out of its way, then to a waypoint beside-and-behind it); heading straight
      for the point behind the puck would drive through it and push it toward our own goal."""
    obs = np.asarray(obs, dtype=np.float64)
    m = np.stack([obs[:, 0] * HW, obs[:, 1] * HH], 1)
    p = np.stack([obs[:, 8] * HW, obs[:, 9] * HH], 1)
    cd = PUCK_R + MALLET_R
    behind = p + np.array([-(cd + 6.0), 0.0])
    ahead = m[:, 0] - p[:, 0]                                # > 0: mallet is on the opponent's side of the puck
    rel_y = m[:, 1] - p[:, 1]
    lane = np.where(np.abs(rel_y) > 4.0, np.sign(rel_y), np.where(p[:, 1] <= 0.0, 1.0, -1.0))
    lane = np.where(np.abs(p[:, 1] + lane * (cd + 24.0)) > HH - MALLET_R, -lane, lane)
    lane_y = p[:, 1] + lane * (cd + 24.0)
    around = np.stack([np.where(np.abs(rel_y) < cd + 14.0, m[:, 0], behind[:, 0]), lane_y], 1)
    aligned = np.abs(rel_y) < 18.0
    attack = np.where((ahead > -0.5 * cd)[:, None], around, np.where(aligned[:, None], p, behind))
    gh = GOAL_WIDTH / 2
    defend = np.stack([np.full(len(p), -(HW - 90.0)), np.clip(p[:, 1], -gh, gh)], 1)
    target = np.where((p[:, 0] < 0.0)[:, None], attack, defend)
    d = (target - m) / 30.0
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    d = d * np.minimum(1.0, 1.0 / np.maximum(norm, 1e-9))          # limit_length(1.0)
    return (d * speed).astype(np.float32)


class TeacherPolicy:
    """Quacks like an SB3 model so hockey_eval.evaluate can measure the teacher with the very same protocol."""
    def __init__(self, speed=1.0):
        self.speed = speed

    def predict(self, obs, deterministic=True):
        o = obs["obs"] if isinstance(obs, dict) else obs
        return teacher_actions(o, self.speed), None


# ---- environment -----------------------------------------------------------------------------------------------
def launch(a, opponent, tries=3):
    """opponent: 'chase' | 'random' | 'mixed' | 'bot:<speed>'. Settings travel as env vars read by train_manager.gd."""
    name, _, speed = opponent.partition(":")
    os.environ["HOCKEY_OPPONENT"] = name
    if speed:
        os.environ["HOCKEY_BOT_SPEED"] = speed
    else:
        os.environ.pop("HOCKEY_BOT_SPEED", None)
    os.environ["HOCKEY_SHAPING"] = "0"
    kwargs = dict(env_path=a.env_path, n_parallel=a.n_parallel, speedup=a.speedup)
    if a.port is not None:
        kwargs["port"] = a.port
    for attempt in range(1, tries + 1):
        try:
            return StableBaselinesGodotEnv(**kwargs)
        except Exception as e:
            print(f"[env] launch failed (attempt {attempt}/{tries}): {e}")
            if attempt == tries:
                raise
            time.sleep(5)


def rollout(env, model, beta, frames, a, rng):
    """Student (or teacher, for a fraction `beta` of the agents) plays; the teacher labels every visited state."""
    obs = env.reset()["obs"]
    drive = rng.random(len(obs)) < beta                      # fixed per rollout, like bc.py
    X, Y = [], []
    for _ in range(frames):
        lab = teacher_actions(obs, a.teacher_speed)
        X.append(obs.copy())
        Y.append(lab)
        act, _ = model.policy.predict({"obs": obs}, deterministic=True)
        noisy = np.clip(lab + a.drive_noise * rng.standard_normal(lab.shape), -1.0, 1.0)
        obs = env.step(np.where(drive[:, None], noisy, act).astype(np.float32))[0]["obs"]
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)


def fit(model, X, Y, epochs, lr, batch):
    """Regress the policy's action mean on the teacher's labels. Only the ACTOR is trained; the critic is left
    alone and is brought up to speed afterwards by train_selfplay.py --warmup_steps (actor frozen)."""
    pol = model.policy
    pol.set_training_mode(True)
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = th.optim.Adam(params, lr=lr)
    Xt, Yt = th.as_tensor(X), th.as_tensor(Y)
    loss_val = float("nan")
    for _ in range(epochs):
        perm = th.randperm(len(Xt))
        total, count = 0.0, 0
        for i in range(0, len(perm) - batch + 1, batch):
            ix = perm[i:i + batch]
            mean = pol.get_distribution({"obs": Xt[ix]}).distribution.mean
            loss = ((mean - Yt[ix]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
            count += 1
        loss_val = total / max(count, 1)
    pol.set_training_mode(False)
    return loss_val


def run_panel(model, panel, a, log_path, tag, iteration):
    rows = []
    for spec in panel:
        stats = tl.evaluate(model, spec, a.env_path, a.speedup, a.eval_episodes_per_agent,
                            a.port, a.eval_max_steps, a.relaunch_sleep)
        rows.append(stats)
        tl.log_jsonl(log_path, {"kind": "panel", "tag": tag, "iter": iteration, **stats})
    tl.print_table(rows, f"{tag} (iteration {iteration})")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env_path", required=True)
    p.add_argument("--n_parallel", type=int, default=3)
    p.add_argument("--speedup", type=int, default=8)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--name", default="bc")
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--frames", type=int, default=3000, help="env steps per iteration (x number of agents = samples)")
    p.add_argument("--schedule", default="chase,bot:0.5,mixed,bot:0.8,random,mixed,bot:0.5,bot:0.8",
                   help="opponent used in each iteration (cycled): diverse states make a robust student")
    p.add_argument("--teacher_speed", type=float, default=1.0, help="1.0 = the bot at full speed, no aim error")
    p.add_argument("--drive_noise", type=float, default=0.15, help="action noise while the teacher drives")
    p.add_argument("--hid", type=int, default=128)
    p.add_argument("--agg", type=int, default=4, help="train on the last N iterations of data")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--final_logstd", type=float, default=-1.0, help="exploration noise PPO starts with after cloning (std = e^x)")
    p.add_argument("--panel", default="chase,random,bot:0.5,bot:0.8")
    p.add_argument("--eval_every", type=int, default=2, help="measure the student every N iterations (0 = only at the end)")
    p.add_argument("--eval_episodes_per_agent", type=int, default=10)
    p.add_argument("--eval_max_steps", type=int, default=100_000)
    p.add_argument("--parity", type=float, default=0.9, help="stop early when the student reaches this fraction of the teacher's win rate on every panel opponent")
    p.add_argument("--min_iters", type=int, default=4)
    p.add_argument("--skip_teacher_eval", action="store_true")
    p.add_argument("--torch_threads", type=int, default=2)
    p.add_argument("--relaunch_sleep", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    th.set_num_threads(a.torch_threads)
    th.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    panel = tl.parse_list(a.panel)
    schedule = [s.strip() for s in a.schedule.split(",") if s.strip()]

    out = pathlib.Path("checkpoints") / a.name
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "bc_log.jsonl"

    # ---- yardstick: how good is the teacher under the SAME evaluation protocol?
    teacher_rows = None
    if not a.skip_teacher_eval:
        teacher_rows = run_panel(TeacherPolicy(a.teacher_speed), panel, a, log_path, "TEACHER", -1)
    teacher_wr = {r["opponent"]: r["win_rate"] for r in teacher_rows} if teacher_rows else {}

    model = None
    data = []
    for it in range(a.iters):
        opp = schedule[it % len(schedule)]
        beta = 1.0 if it == 0 else 0.5 / it
        env = launch(a, opp)
        try:
            if model is None:
                batch = 256        # 256 * n_agents is always divisible by 256
                model = PPO("MultiInputPolicy", env, n_steps=256, batch_size=batch, learning_rate=3e-4, gamma=0.99,
                            ent_coef=0.005, verbose=0, device="cpu",
                            policy_kwargs=dict(net_arch=dict(pi=[a.hid, a.hid], vf=[a.hid, a.hid])))
            X, Y = rollout(env, model, beta, a.frames, a, rng)
        finally:
            tl.close_env(env, a.relaunch_sleep)
        data.append((X, Y))
        Xa = np.concatenate([d[0] for d in data[-a.agg:]])
        Ya = np.concatenate([d[1] for d in data[-a.agg:]])
        mse = fit(model, Xa, Ya, a.epochs, a.lr, a.batch)
        print(f"[iter {it}] opponent {opp} | beta {beta:.2f} | +{len(X)} samples, training on {len(Xa)} | mse {mse:.4f}")
        tl.log_jsonl(log_path, {"kind": "iter", "iter": it, "opponent": opp, "beta": beta, "samples": int(len(Xa)), "mse": mse})
        with th.no_grad():
            model.policy.log_std.fill_(a.final_logstd)
        model.save(str(out / "latest"))

        last = it == a.iters - 1
        if (a.eval_every and (it + 1) % a.eval_every == 0 and it + 1 >= a.min_iters) or last:
            rows = run_panel(model, panel, a, log_path, "STUDENT", it)
            if teacher_wr and it + 1 >= a.min_iters:
                ok = all(r["win_rate"] >= a.parity * teacher_wr[r["opponent"]] for r in rows if teacher_wr.get(r["opponent"], 0) > 0.05)
                tl.log_jsonl(log_path, {"kind": "parity", "iter": it, "passed": ok})
                if ok:
                    print(f"[done] student >= {a.parity:.0%} of the teacher on every opponent -> imitation gate passed")
                    break
    model.save(str(out / "latest"))
    print(f"[saved] {out / 'latest.zip'}  (next: train_selfplay.py --load {out / 'latest.zip'} --warmup_steps 50000)")


if __name__ == "__main__":
    main()
