"""Snapshot self-play wrapper for the Godot air hockey env.

Every table has two agents ([left, right] side by side in the agent list). PPO only ever sees (and trains on)
the LEFT agent of each table. The RIGHT agent is driven here, in Python, by a FROZEN snapshot of an earlier
policy. Nothing is shared: the learner's weights change, the opponent's never do.

Because the observation is mirrored per side (see table.gd get_obs), the same kind of policy can play either
side, so "learner is always left" costs nothing.
"""
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

ME_Y, OPP_Y = 1, 5  # indices in the 12-float observation


class SnapshotSelfPlayEnv(VecEnv):
    def __init__(self, inner, latest_prob=0.5, deterministic_opp=False, seed=0):
        n = inner.num_envs
        if n % 2:
            raise ValueError(f"expected 2 agents per table, but the env reports {n} agents in total. "
                             "Use the 'selfplay' mode (every table has a LeftAgent and a RightAgent).")
        self.inner = inner
        self.n_tables = n // 2
        super().__init__(self.n_tables, inner.observation_space, inner.action_space)
        self.latest_prob = latest_prob
        self.deterministic_opp = deterministic_opp
        self.rng = np.random.default_rng(seed)
        self.pool = []                     # list of (name, policy)
        self.assign = np.zeros(self.n_tables, dtype=int)
        self.assign_counts = {}            # how often each snapshot was picked (for logging)
        self._opp_obs = None
        self._pending = None
        self._verified = False

    # ---------------------------------------------------------------- opponent pool
    def set_pool(self, pool):
        """pool: list of (name, policy), oldest first. Tables switch to a new opponent when their episode ends."""
        self.pool = list(pool)
        self.assign_counts = {}
        for t in range(self.n_tables):
            self._resample(t)

    def _resample(self, t):
        if not self.pool:
            return
        if len(self.pool) == 1 or self.rng.random() < self.latest_prob:
            idx = len(self.pool) - 1       # newest snapshot
        else:
            idx = int(self.rng.integers(len(self.pool)))
        self.assign[t] = idx
        name = self.pool[idx][0]
        self.assign_counts[name] = self.assign_counts.get(name, 0) + 1

    def _opp_actions(self):
        shape = self.inner.action_space.shape
        out = np.zeros((self.n_tables,) + tuple(shape), dtype=np.float32)
        if not self.pool:
            return out
        for idx in np.unique(self.assign):
            m = self.assign == idx
            obs = {k: v[m] for k, v in self._opp_obs.items()}
            act, _ = self.pool[idx][1].predict(obs, deterministic=self.deterministic_opp)
            out[m] = act
        return out

    # ---------------------------------------------------------------- pairing sanity check
    def _verify_pairing(self):
        """The wrapper assumes agent 2k and 2k+1 belong to the same table. Prove it with the mirrored
        y-coordinates (they are the same two numbers seen from either side) after some random moves."""
        n = 2 * self.n_tables
        rng = np.random.default_rng(123)
        obs = None
        for _ in range(8):
            act = rng.uniform(-1, 1, size=(n,) + tuple(self.inner.action_space.shape)).astype(np.float32)
            obs, *_ = self.inner.step(act)
        o = np.asarray(obs["obs"])

        def match(a, b):
            return np.isclose(o[a, ME_Y], o[b, OPP_Y], atol=1e-3) & np.isclose(o[a, OPP_Y], o[b, ME_Y], atol=1e-3)

        adj = match(np.arange(0, n, 2), np.arange(1, n, 2)).mean()
        shifted = match(np.arange(1, n - 1, 2), np.arange(2, n, 2)).mean() if self.n_tables > 1 else 0.0
        if adj < 0.9 or adj <= shifted:
            raise RuntimeError(f"agent order is not [left, right] per table (adjacent pairs match {adj:.0%}, "
                               f"shifted pairs {shifted:.0%}). The wrapper cannot tell which agent is whose opponent.")
        self._verified = True
        return obs

    # ---------------------------------------------------------------- VecEnv API
    def reset(self):
        obs = self.inner.reset()
        if not self._verified:
            obs = self._verify_pairing()
        self._opp_obs = {k: np.asarray(v)[1::2] for k, v in obs.items()}
        for t in range(self.n_tables):
            self._resample(t)
        return {k: np.asarray(v)[0::2] for k, v in obs.items()}

    def step_async(self, actions):
        self._pending = np.asarray(actions)

    def step_wait(self):
        learner = self._pending
        full = np.zeros((2 * self.n_tables,) + learner.shape[1:], dtype=np.float32)
        full[0::2] = learner
        full[1::2] = self._opp_actions()
        obs, rew, done, infos = self.inner.step(full)
        done = np.asarray(done)[0::2]
        self._opp_obs = {k: np.asarray(v)[1::2] for k, v in obs.items()}
        for t in np.flatnonzero(done):     # new episode -> maybe a new opponent
            self._resample(t)
        return ({k: np.asarray(v)[0::2] for k, v in obs.items()},
                np.asarray(rew, dtype=np.float32)[0::2], done, list(infos)[0::2])

    def close(self):
        self.inner.close()

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.n_tables

    def get_attr(self, attr_name, indices=None):
        if attr_name == "render_mode":
            return [None] * self.n_tables
        raise AttributeError(attr_name)

    def set_attr(self, *a, **k):
        raise NotImplementedError()

    def env_method(self, *a, **k):
        raise NotImplementedError()

    def seed(self, seed=None):
        raise NotImplementedError()
