import argparse
import time
import heapq
import numpy as np
from numba import njit
import features as F
from features import FREE, APPLE
from env import MegaSnakeEnv


@njit(cache=True)
def astar(g, W, start, goal, deltas, mark, stamp, gs, parent, max_exp):
    gy = goal // W
    gx = goal % W
    heap = [(0, start)]
    mark[start] = stamp
    gs[start] = 0
    parent[start] = -1
    exp = 0
    while len(heap) > 0 and exp < max_exp:
        f, c = heapq.heappop(heap)
        exp += 1
        if c == goal:
            L = gs[c]
            path = np.empty(L, np.int64)
            i = L - 1
            x = c
            while i >= 0:
                path[i] = x
                x = parent[x]
                i -= 1
            return path
        for k in range(4):
            n = c + deltas[k]
            v = g[n]
            if v == FREE or v == APPLE:
                ng = gs[c] + 1
                if mark[n] != stamp or ng < gs[n]:
                    mark[n] = stamp
                    gs[n] = ng
                    parent[n] = c
                    hh = abs(n // W - gy) + abs(n % W - gx)
                    heapq.heappush(heap, (ng + hh, n))
    return np.empty(0, np.int64)


class BaselineAgent:
    """A* to the apple; take a step only if flood fill says enough space remains,
    otherwise fall back to the safest / closest legal move."""

    def __init__(self, env, max_expand=60000):
        n = env.W * env.W
        self.mark = np.zeros(n, np.int32)
        self.gs = np.zeros(n, np.int32)
        self.parent = np.zeros(n, np.int64)
        self.stamp = 0
        self.max_expand = max_expand
        self.reset()

    def reset(self):
        self.path = np.empty(0, np.int64)
        self.pi = 0
        self.target = -1
        self.wait = 0

    def _plan(self, env):
        self.stamp += 1
        self.path = astar(env.g, env.W, env.head, env.apple, env.fb.deltas,
                          self.mark, self.stamp, self.gs, self.parent, self.max_expand)
        self.pi, self.target = 0, env.apple
        if len(self.path) == 0:
            self.wait = 25

    @staticmethod
    def _to_action(env, cell):
        for d in range(4):
            if env.head + env.dl[d] == cell:
                return {0: 0, 3: 1, 1: 2}.get((d - env.heading) % 4)
        return None

    @staticmethod
    def _space(env, cell):
        fb = env.fb
        fb.stamp += 1
        return F._flood(env.g, cell, env.budget, fb.queue, fb.seen, fb.stamp, fb.deltas)

    def act(self, env):
        mask = env.action_masks()
        need = min(env.length + 1, env.budget)
        self.wait = max(0, self.wait - 1)
        if (self.target != env.apple or self.pi >= len(self.path)) and self.wait == 0:
            self._plan(env)
        if self.pi < len(self.path):
            cell = int(self.path[self.pi])
            a = self._to_action(env, cell)
            if a is not None and mask[a] and self._space(env, cell) >= need:
                self.pi += 1
                return a
        self.path, self.pi, self.target = np.empty(0, np.int64), 0, -1
        reach = env.fb.reach_ratios(env.g, env.head, env.heading).copy() * env.budget
        ay, ax = divmod(env.apple, env.W)
        best, bkey = 0, None
        for a, off in enumerate((0, 3, 1)):
            if not mask[a]:
                continue
            n = env.head + env.dl[(env.heading + off) % 4]
            y, x = divmod(n, env.W)
            safe = reach[a] >= need
            key = (safe, -(abs(y - ay) + abs(x - ax)) if safe else reach[a])
            if bkey is None or key > bkey:
                best, bkey = a, key
        return best


def bench_env(env, n=100_000):
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for _ in range(n):
        m = env.action_masks()
        _, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(m))))
        if term or trunc:
            env.reset()
    dt = time.perf_counter() - t0
    print(f"raw env (random legal actions, incl. masks): {n / dt:,.0f} steps/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--obstacles", type=int, default=512)
    ap.add_argument("--sigma", type=float, default=80.0)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench-env", action="store_true")
    a = ap.parse_args()
    env = MegaSnakeEnv(size=a.size, n_obstacles=a.obstacles, sigma=a.sigma, flood_budget=a.budget)
    if a.bench_env:
        bench_env(env)
    agent = BaselineAgent(env)
    scores = []
    for ep in range(a.episodes):
        env.reset(seed=a.seed + ep)
        agent.reset()
        t0, steps, info = time.perf_counter(), 0, {}
        while steps < a.max_steps:
            _, _, term, trunc, info = env.step(agent.act(env))
            steps += 1
            if term or trunc:
                break
        dt = time.perf_counter() - t0
        scores.append(info["score"])
        print(f"ep {ep}: score={info['score']:,} ({100 * info['pct_max']:.4f}% of {env.max_score:,}) "
              f"steps={steps:,} {steps / dt:,.0f} steps/s")
    print(f"mean score {np.mean(scores):,.1f}")


if __name__ == "__main__":
    main()
