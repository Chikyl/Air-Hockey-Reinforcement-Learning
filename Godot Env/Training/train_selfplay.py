"""Snapshot self-play for the air hockey agent (NOT shared-policy self-play).

One PPO learner plays the left mallet of every table. The right mallet is driven by a FROZEN snapshot of
an earlier version of the learner, drawn from a pool. Every --snapshot_every steps the current policy is
frozen and added to the pool, so the opponents get stronger as the learner does. Only the learner's
experience is used for training; the snapshots never change.

Self-play is gated. Before it starts, the policy must reach --gate (default: chase@0.90, i.e. a forward hit in
90% of evaluation episodes), measured exactly like the shared evaluation protocol (hockey_eval.py). Below the threshold it is trained
on that stage until it passes, then self-play begins automatically. You can start from scratch or from a checkpoint:
    python train_selfplay.py --env_path game/hockey_train.x86_64 [--load checkpoints/bc/latest.zip]
After imitation learning (bc_dagger.py) add --warmup_steps 50000 so the critic catches up before PPO touches the actor.

Progress is measured against opponents that never change: the scripted panel (random, bots) and the
very first snapshot (the "anchor"). Both are logged to checkpoints/<name>/eval_log.jsonl.
"""
import argparse
import json
import os
import pathlib
import time

import torch as th
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor

import hockey_eval as tl
from selfplay_env import SnapshotSelfPlayEnv


def launch(a, shaping, tries=3):
    """Start Godot in 'selfplay' mode (two agents per table). Settings travel as env vars read by train_manager.gd."""
    os.environ["HOCKEY_OPPONENT"] = "selfplay"
    os.environ.pop("HOCKEY_BOT_SPEED", None)
    os.environ["HOCKEY_SHAPING"] = str(shaping)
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


def make_train_env(a, pool, seed):
    sp = SnapshotSelfPlayEnv(launch(a, a.shaping), a.latest_prob, a.opp_deterministic, seed)
    env = VecMonitor(sp)  # VecMonitor only sees the learner agents
    sp.pool = list(pool)
    return env, sp


def load_policy(path):
    pol = PPO.load(str(path), device="cpu").policy
    pol.set_training_mode(False)
    return pol


def evaluate_vs_snapshot(model, opp_policy, label, a):
    """Learner (deterministic, shaping off) against one frozen snapshot. Returns win / loss / draw stats."""
    inner = launch(a, 0.0)
    sp = SnapshotSelfPlayEnv(inner, 1.0, True, 0)
    env = VecMonitor(sp)
    try:
        sp.set_pool([(label, opp_policy)])
        obs = env.reset()
        returns = [[] for _ in range(env.num_envs)]
        steps = 0
        while min(len(r) for r in returns) < a.eval_episodes_per_agent and steps < a.eval_max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, infos = env.step(action)
            steps += 1
            for i, info in enumerate(infos):
                ep = info.get("episode")
                if ep is not None and len(returns[i]) < a.eval_episodes_per_agent:
                    returns[i].append(float(ep["r"]))
        expected = a.eval_episodes_per_agent * env.num_envs
    finally:
        tl.close_env(env, a.relaunch_sleep)
    flat = [x for agent in returns for x in agent]
    return tl.summarize(flat, {"label": label}, expected)


def warmup_critic(model, steps):
    """After imitation the value network knows nothing. PPO with a junk critic would push the cloned actor around
    with meaningless advantages, so train ONLY the critic for a while (actor weights frozen), like league.py's --warmup."""
    frozen = (list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
              + [model.policy.log_std])
    for q in frozen:
        q.requires_grad_(False)
    try:
        model.learn(total_timesteps=steps, reset_num_timesteps=False)
    finally:
        for q in frozen:
            q.requires_grad_(True)
    print(f"[warmup] critic trained for {steps} steps with the actor frozen")


def parse_gates(text):
    """'chase@0.9,bot:0.3@0.6' -> [(spec, threshold), ...]  (spec syntax of hockey_eval.parse_spec)."""
    gates = []
    for part in (t.strip() for t in text.split(",")):
        if not part:
            continue
        spec_txt, sep, thr = part.rpartition("@")
        if not sep:
            raise SystemExit(f"bad --gate entry {part!r}: use spec@win_rate, e.g. chase@0.9")
        gates.append((tl.parse_spec(spec_txt), float(thr)))
    return gates


def run_gates(a, load_path, out, log_path, deadline):
    """Entry conditions for self-play. For every gate: measure the policy with the SAME evaluation protocol
    used everywhere (hockey_eval.evaluate); if its win rate is below the threshold, train on that spec for one chunk and measure again.
    Returns the path of the policy that passed (self-play starts from it)."""
    gates = parse_gates(a.gate)
    cur = load_path
    warmed = [False]
    for spec, thr in gates:
        chunks = 0
        while True:
            if cur is not None:
                stats = tl.evaluate(PPO.load(cur, device="cpu"), spec, a.env_path, a.speedup,
                                    a.gate_episodes_per_agent, a.port, a.eval_max_steps, a.relaunch_sleep)
                reliable = stats["n"] >= max(1, stats["expected"] // 2) and stats["odd"] <= 0.1 * stats["n"]
                passed = reliable and stats["win_rate"] >= thr
                tl.log_jsonl(log_path, {"kind": "gate", "gate": spec["label"], "threshold": thr,
                                        "passed": passed, "chunks": chunks, **stats})
                note = "" if reliable else " (evaluation unreliable: too few episodes or non-clean returns)"
                print(f"[gate] {spec['label']}: win_rate {stats['win_rate']:.2f} (need {thr:.2f}) "
                      f"draws {stats['draw_rate']:.2f}{note} -> {'PASSED' if passed else 'not yet'}")
                if passed:
                    break
            if chunks >= a.gate_max_chunks:
                raise SystemExit(f"[gate] '{spec['label']}' not reached after {chunks} chunks; self-play NOT started. "
                                 f"Continue with --load {cur}, or lower the threshold / raise --gate_max_chunks.")
            if deadline and time.time() > deadline:
                raise SystemExit(f"[gate] time budget used up before '{spec['label']}' was reached; self-play NOT started. "
                                 f"Rerun with --load {cur}")
            env = tl.make_env(spec, a.shaping, a.n_parallel, a.env_path, a.speedup, a.port)
            try:
                model = tl.build_model(env, cur)
                if a.warmup_steps and not warmed[0] and cur is not None:
                    warmup_critic(model, a.warmup_steps)
                    warmed[0] = True
                model.learn(total_timesteps=a.gate_chunk, reset_num_timesteps=False, callback=tl.DeadlineStop(deadline))
            finally:
                tl.close_env(env, a.relaunch_sleep)
            cur = str(out / "gate_latest")
            model.save(cur)
            cur += ".zip"
            chunks += 1
            print(f"[gate] trained chunk {chunks} on '{spec['label']}' ({int(model.num_timesteps)} steps)")
    print("[gate] all gates passed -> starting self-play")
    return cur


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env_path", required=True)
    p.add_argument("--n_parallel", type=int, default=3)
    p.add_argument("--speedup", type=int, default=8)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--name", default="selfplay")
    p.add_argument("--load", default=None, help="start from this checkpoint .zip (e.g. checkpoints/bc/latest.zip from bc_dagger.py)")
    p.add_argument("--resume", action="store_true", help="continue checkpoints/<name>/ (policy, pool, timesteps)")
    p.add_argument("--shaping", type=float, default=1.0, help="shaping scale while training (eval is always 0)")
    p.add_argument("--gate", default="chase@0.90",
                   help="entry conditions for self-play, as spec@win_rate,... e.g. 'chase@0.9,random@0.8'. Each is measured with "
                        "the shared evaluation protocol (hockey_eval.py) (deterministic, shaping off, wins / all episodes). If the policy is below a "
                        "threshold it is trained on that spec until it passes. Self-play only starts after every gate is passed.")
    p.add_argument("--skip_gate", action="store_true", help="start self-play without checking the gates")
    p.add_argument("--gate_chunk", type=int, default=100_000, help="training steps between gate evaluations")
    p.add_argument("--gate_max_chunks", type=int, default=12, help="give up on a gate after this many chunks (self-play is NOT started)")
    p.add_argument("--gate_episodes_per_agent", type=int, default=20)
    p.add_argument("--warmup_steps", type=int, default=0,
                   help="train only the critic for this many steps before the actor is allowed to change (use ~50000 after imitation learning)")
    p.add_argument("--snapshot_every", type=int, default=100_000, help="learner timesteps between snapshots")
    p.add_argument("--pool_size", type=int, default=10, help="how many recent snapshots stay in the pool")
    p.add_argument("--latest_prob", type=float, default=0.5, help="chance an episode is played against the newest snapshot; otherwise uniform over the pool")
    p.add_argument("--opp_deterministic", action="store_true", help="snapshots play greedily instead of sampling actions")
    p.add_argument("--panel", default="random,bot:0.5,bot:0.8", help="scripted opponents for the progress panel")
    p.add_argument("--panel_every", type=int, default=3, help="run the panel + anchor match every N snapshots (0 = only at the end)")
    p.add_argument("--eval_episodes_per_agent", type=int, default=10)
    p.add_argument("--eval_max_steps", type=int, default=100_000)
    p.add_argument("--total_steps", type=int, default=None, help="stop once the model has this many timesteps in total")
    p.add_argument("--max_minutes", type=float, default=None)
    p.add_argument("--skip_final_panel", action="store_true")
    p.add_argument("--torch_threads", type=int, default=1)
    p.add_argument("--relaunch_sleep", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    th.set_num_threads(a.torch_threads)
    panel = tl.parse_list(a.panel)

    out = pathlib.Path("checkpoints") / a.name
    pool_dir = out / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    state_path, log_path = out / "state.json", out / "eval_log.jsonl"
    state = {"timesteps": 0, "snapshots": 0}
    load_path = a.load
    if a.resume:
        if not state_path.exists():
            raise SystemExit(f"--resume: {state_path} not found")
        state.update(json.loads(state_path.read_text()))
        load_path = str(out / "latest.zip")
        print(f"[resume] {state['timesteps']} steps, {state['snapshots']} snapshots")
    deadline = time.time() + a.max_minutes * 60 if a.max_minutes else None

    if not a.resume and not a.skip_gate:
        load_path = run_gates(a, load_path, out, log_path, deadline)

    # ---- opponent pool: newest last. On a fresh run, snapshot 0 is the starting policy itself.
    snaps = sorted(pool_dir.glob("snap_*.zip"))
    pool = [(f.stem, load_policy(f)) for f in snaps[-a.pool_size:]]
    anchor_path = snaps[0] if snaps else None

    env = sp = model = None
    try:
        env, sp = make_train_env(a, pool, a.seed)
        if load_path:
            model = PPO.load(load_path, env=env, device="cpu")
        else:
            n_steps = 256
            total = n_steps * env.num_envs
            batch = next((b for b in (1024, 512, 256, 128, 64) if total % b == 0), total)
            print(f"learner agents (tables): {env.num_envs} | rollout {total} | batch {batch}")
            model = PPO("MultiInputPolicy", env, n_steps=n_steps, batch_size=batch, learning_rate=3e-4,
                        gamma=0.99, ent_coef=0.005, verbose=0, device="cpu")
        if not pool:  # fresh run: freeze the starting policy as snapshot 0
            path = pool_dir / f"snap_{state['snapshots']:04d}_{int(model.num_timesteps)}.zip"
            model.save(str(path))
            anchor_path = path
            pool = [(path.stem, load_policy(path))]
            state["snapshots"] += 1
        sp.set_pool(pool)
        if a.warmup_steps and not a.resume:
            warmup_critic(model, a.warmup_steps)

        while True:
            print(f"\n--- snapshot {state['snapshots']} | pool {len(pool)} | {int(model.num_timesteps)} steps ---")
            if getattr(model, "ep_info_buffer", None) is not None:
                model.ep_info_buffer.clear()
            model.learn(total_timesteps=a.snapshot_every, reset_num_timesteps=False,
                        callback=tl.DeadlineStop(deadline))
            tr = tl.train_summary(model)
            if tr:
                print(f"[train] shaped ep_rew_mean {tr['train_ep_rew_mean']:.2f} | ep_len_mean {tr['train_ep_len_mean']:.0f}")
            print(f"[pool] opponents played since last snapshot: {sp.assign_counts}")

            # freeze the current policy -> new opponent
            state["timesteps"] = int(model.num_timesteps)
            model.save(str(out / "latest"))
            path = pool_dir / f"snap_{state['snapshots']:04d}_{state['timesteps']}.zip"
            model.save(str(path))
            state["snapshots"] += 1
            pool.append((path.stem, load_policy(path)))
            pool = pool[-a.pool_size:]
            sp.set_pool(pool)
            state_path.write_text(json.dumps(state))
            tl.log_jsonl(log_path, {"kind": "snapshot", "timesteps": state["timesteps"], "snapshot": path.stem,
                                    "pool": [n for n, _ in pool], **(tr or {})})
            if deadline and time.time() > deadline:
                print("[time] budget used up")
                break
            if a.total_steps and model.num_timesteps >= a.total_steps:
                print("[done] reached --total_steps")
                break

            if a.panel_every and state["snapshots"] % a.panel_every == 0:
                tl.close_env(env, a.relaunch_sleep)
                env = None
                run_progress(model, panel, anchor_path, a, log_path, state["timesteps"])
                env, sp = make_train_env(a, pool, a.seed + state["snapshots"])
                model.set_env(env)
                sp.set_pool(pool)
    finally:
        if env is not None:
            tl.close_env(env, a.relaunch_sleep)
    if model is not None:
        model.save(str(out / "latest"))
        state_path.write_text(json.dumps(state))
        if not a.skip_final_panel:
            run_progress(model, panel, anchor_path, a, log_path, int(model.num_timesteps), tag="final")


def run_progress(model, panel, anchor_path, a, log_path, timesteps, tag="progress"):
    """Fixed yardsticks: scripted opponents + the first snapshot. Rising numbers here = real improvement."""
    rows = []
    for spec in panel:
        stats = tl.evaluate(model, spec, a.env_path, a.speedup, a.eval_episodes_per_agent,
                            a.port, a.eval_max_steps, a.relaunch_sleep)
        rows.append(stats)
        tl.log_jsonl(log_path, {"kind": "panel", "tag": tag, "timesteps": timesteps, **stats})
    if anchor_path is not None:
        stats = evaluate_vs_snapshot(model, load_policy(anchor_path), "anchor(snap0)", a)
        rows.append(stats)
        tl.log_jsonl(log_path, {"kind": "panel", "tag": tag, "timesteps": timesteps, **stats})
    tl.print_table(rows, f"{tag} @ {timesteps} steps")


if __name__ == "__main__":
    main()
