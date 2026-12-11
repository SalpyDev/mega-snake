import collections
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from numba import njit
import features as F
from features import FREE, OBST, BODY, WALL, APPLE, R as P


@njit(cache=True)
def _connected_count(free, sy, sx):
    N = free.shape[0]
    seen = np.zeros((N, N), np.bool_)
    stack = np.empty(N * N, np.int64)
    stack[0] = sy * N + sx
    seen[sy, sx] = True
    top = 1
    cnt = 0
    while top > 0:
        top -= 1
        c = stack[top]
        y = c // N
        x = c % N
        cnt += 1
        for k in range(4):
            ny = y + (-1 if k == 0 else (1 if k == 1 else 0))
            nx = x + (-1 if k == 2 else (1 if k == 3 else 0))
            if 0 <= ny < N and 0 <= nx < N and free[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack[top] = ny * N + nx
                top += 1
    return cnt


def generate_obstacles(N, n_obstacles=512, seed=0, spawn_radius=24):
    """Deterministic obstacles as dominoes (colour-balanced for Hamiltonian-cycle
    feasibility), 1-cell border margin, clear spawn zone. Verified: no dead-end
    pockets, one connected free region."""
    c = N // 2
    n_dom, n_mono = divmod(n_obstacles, 2)
    pieces = [2] * n_dom + [1] * n_mono
    for attempt in range(100):
        rng = np.random.default_rng(seed * 1000 + attempt)
        occ = np.zeros((N + 4, N + 4), bool)  # 2-cell halo
        ok = True
        for size in pieces:
            placed = False
            for _ in range(20000):
                y = int(rng.integers(1, N - 1))
                x = int(rng.integers(1, N - 1))
                if size == 2:
                    dy, dx = ((0, 1), (1, 0))[int(rng.integers(2))]
                else:
                    dy, dx = 0, 0
                y2, x2 = y + dy, x + dx
                if y2 > N - 2 or x2 > N - 2:
                    continue
                if (abs(y - c) <= spawn_radius and abs(x - c) <= spawn_radius) or \
                   (abs(y2 - c) <= spawn_radius and abs(x2 - c) <= spawn_radius):
                    continue
                if occ[y + 1:y2 + 4, x + 1:x2 + 4].any():
                    continue
                occ[y + 2, x + 2] = True
                occ[y2 + 2, x2 + 2] = True
                placed = True
                break
            if not placed:
                ok = False
                break
        if not ok:
            continue
        inner = occ[2:-2, 2:-2].copy()
        free = ~inner
        p = np.pad(free, 1).astype(np.int8)
        nb = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        if nb[free].min() < 2:
            continue
        if _connected_count(free, c, c) != int(free.sum()):
            continue
        return inner
    raise RuntimeError("Could not place obstacles; reduce n_obstacles or enlarge the map.")


class MegaSnakeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, size=1000, n_obstacles=512, map_seed=0, sigma=80.0,
                 init_length=3, flood_budget=2000, starve_base=5000,
                 spawn_radius=24, reward_cfg=None):
        super().__init__()
        self.N = N = size
        self.W = W = N + 2 * P
        self.sigma, self.init_length = sigma, init_length
        self.budget, self.starve_base = flood_budget, starve_base
        self.cfg = reward_cfg or F.RewardCfg()
        sr = min(spawn_radius, max(4, N // 8))
        obst = generate_obstacles(N, n_obstacles, map_seed, sr)
        self.n_obstacles = int(obst.sum())
        self.free_cells = N * N - self.n_obstacles
        self.max_score = self.free_cells - init_length   # 999,485 at full size
        self.g = np.full(W * W, WALL, np.int8)
        self.g2 = self.g.reshape(W, W)
        self.g2[P:P + N, P:P + N] = FREE
        self.g2[P:P + N, P:P + N][obst] = OBST
        self.c = N // 2
        self.center = (self.c + P) * W + self.c + P
        self.dl = (-W, 1, W, -1)                     # up, right, down, left
        self.fb = F.FeatureBuilder(W, self.center, flood_budget, max(10.0, 0.05 * N))
        self.action_space = spaces.Discrete(3)       # 0 straight, 1 left, 2 right
        self.observation_space = spaces.Box(-1.0, 1.0, (F.OBS_DIM,), np.float32)
        self._zero = np.zeros(F.OBS_DIM, np.float32)
        self.body = collections.deque()
        self.apple = -1
        self.length = 0
        self.prev_max = 0.0
        self.head = 0
        self.heading = 1
        self.steps = self.since_apple = 0

    def _spawn_apple(self):
        g, N, W, rng, c = self.g, self.N, self.W, self.np_random, self.c
        for i in range(24):                          # Gaussian, widening when crowded
            s = self.sigma * (1.0 + i / 6.0)
            y = int(round(c + rng.normal() * s))
            x = int(round(c + rng.normal() * s))
            if 0 <= y < N and 0 <= x < N:
                idx = (y + P) * W + x + P
                if g[idx] == FREE:
                    g[idx] = APPLE
                    self.apple = idx
                    return True
        for _ in range(64):                          # uniform probes
            idx = (int(rng.integers(N)) + P) * W + int(rng.integers(N)) + P
            if g[idx] == FREE:
                g[idx] = APPLE
                self.apple = idx
                return True
        free = np.flatnonzero(g == FREE)             # exact fallback (near-full board)
        if free.size == 0:
            self.apple = -1
            return False
        idx = int(free[rng.integers(free.size)])
        g[idx] = APPLE
        self.apple = idx
        return True

    def _info(self):
        sc = self.length - self.init_length
        return {"score": sc, "pct_max": sc / self.max_score, "length": self.length}

    def action_masks(self):
        g, tail = self.g, self.body[0]
        m = np.zeros(3, bool)
        for a, off in enumerate((0, 3, 1)):
            n = self.head + self.dl[(self.heading + off) % 4]
            v = g[n]
            m[a] = (v == FREE) or (v == APPLE) or (n == tail)
        if not m.any():
            m[:] = True
        return m

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        g, W = self.g, self.W
        for cell in self.body:
            g[cell] = FREE
        if self.apple >= 0:
            g[self.apple] = FREE
        self.body.clear()
        L = self.init_length
        row = (self.c + P) * W + P
        for i in range(L):
            cell = row + self.c - (L - 1) + i
            g[cell] = BODY
            self.body.append(cell)
        self.head, self.heading, self.length = self.body[-1], 1, L
        self.steps = self.since_apple = 0
        self._spawn_apple()
        obs, reach = self.fb.observe(g, self.g2, self.head, self.heading,
                                     self.apple, L, self.free_cells)
        self.prev_max = float(reach.max())
        return obs, self._info()

    def step(self, action):
        g, W = self.g, self.W
        h = (self.heading + (0, 3, 1)[int(action)]) % 4
        new = self.head + self.dl[h]
        ate = bool(g[new] == APPLE)
        if not ate:
            g[self.body.popleft()] = FREE
        v = g[new]
        self.steps += 1
        self.since_apple += 1
        if v == OBST or v == BODY or v == WALL:
            info = self._info()
            info["death"] = True
            return self._zero, self.cfg.death, True, False, info
        hy, hx = divmod(self.head, W)
        ay, ax = divmod(self.apple, W)
        d_old = abs(hy - ay) + abs(hx - ax)
        g[new] = BODY
        self.body.append(new)
        self.head, self.heading = new, h
        if ate:
            self.length += 1
            self.since_apple = 0
            if not self._spawn_apple():              # board full: perfect game
                info = self._info()
                info["win"] = True
                return self._zero, self.cfg.apple, True, False, info
        L = self.length
        obs, reach = self.fb.observe(g, self.g2, new, h, self.apple, L, self.free_cells)
        ny, nx = divmod(new, W)
        ay, ax = divmod(self.apple, W)
        d_new = abs(ny - ay) + abs(nx - ax)
        cur = float(reach.max())
        r = F.shaped_reward(self.cfg, ate, False, L, d_old, d_new,
                            self.prev_max, cur, self.budget)
        self.prev_max = cur
        trunc = self.since_apple > self.starve_base + 2 * L
        return obs, r, False, trunc, self._info()
