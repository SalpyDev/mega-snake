"""Observation + reward engineering (Numba-accelerated)."""
from dataclasses import dataclass
import numpy as np
from numba import njit

R = 10                      # window radius -> 21x21; also grid padding
WIN = 2 * R + 1
FREE, OBST, BODY, WALL, APPLE = 0, 1, 2, 3, 4
OBS_DIM = 3 * WIN * WIN + 8


@njit(cache=True)
def _flood(g, start, budget, queue, seen, stamp, deltas):
    qh = 0
    qt = 1
    queue[0] = start
    seen[start] = stamp
    while qh < qt and qt < budget:
        c = queue[qh]
        qh += 1
        for k in range(4):
            n = c + deltas[k]
            if seen[n] != stamp:
                v = g[n]
                if v == FREE or v == APPLE:
                    seen[n] = stamp
                    queue[qt] = n
                    qt += 1
    return qt


@njit(cache=True)
def reach3(g, head, h, deltas, budget, queue, seen, stamp, out):
    """Budget-capped reachable-space ratio for (straight, left, right)."""
    for a in range(3):
        off = 0 if a == 0 else (3 if a == 1 else 1)
        n = head + deltas[(h + off) % 4]
        v = g[n]
        if v == FREE or v == APPLE:
            stamp += 1
            cnt = _flood(g, n, budget, queue, seen, stamp, deltas)
            out[a] = min(cnt, budget) / budget
        else:
            out[a] = 0.0
    return stamp


@njit(cache=True)
def egocentric(g2, hy, hx, h, out):
    """21x21 window rotated so the snake always faces 'up'."""
    for i in range(WIN):
        f = R - i
        for j in range(WIN):
            r = j - R
            if h == 0:
                dy = -f
                dx = r
            elif h == 1:
                dy = r
                dx = f
            elif h == 2:
                dy = f
                dx = -r
            else:
                dy = -r
                dx = -f
            v = g2[hy + dy, hx + dx]
            out[0, i, j] = 1.0 if (v == OBST or v == WALL) else 0.0
            out[1, i, j] = 1.0 if v == BODY else 0.0
            out[2, i, j] = 1.0 if v == APPLE else 0.0


def rel(dy, dx, h):
    """World offset -> (forward, right) in the snake's frame."""
    if h == 0:
        return -dy, dx
    if h == 1:
        return dx, dy
    if h == 2:
        return dy, -dx
    return -dx, -dy


@dataclass
class RewardCfg:
    apple: float = 10.0
    len_scale: float = 1000.0   # apple reward = apple * (1 + length / len_scale)
    shaping: float = 0.1        # potential shaping: shaping * (d_old - d_new)
    trap: float = 5.0           # penalty weight for collapsing reachable space
    trap_margin: float = 1.5    # "enough space" = margin * length (capped by budget)
    death: float = -10.0


def shaped_reward(cfg, ate, died, length, d_old, d_new, prev_max, cur_max, budget):
    if died:
        return cfg.death
    if ate:
        return cfg.apple * (1.0 + length / cfg.len_scale)
    r = cfg.shaping * (d_old - d_new)
    need = min(1.0, cfg.trap_margin * length / budget)
    if cur_max < need and prev_max > cur_max:
        r -= cfg.trap * (prev_max - cur_max)
    return r


class FeatureBuilder:
    def __init__(self, W, center, budget=2000, scale=50.0):
        self.W, self.center, self.budget, self.scale = W, center, budget, scale
        self.deltas = np.array([-W, 1, W, -1], np.int64)
        self.queue = np.empty(budget + 8, np.int64)
        self.seen = np.zeros(W * W, np.int32)
        self.stamp = 0
        self.reach = np.zeros(3, np.float32)
        self.obs = np.zeros(OBS_DIM, np.float32)
        self._win = self.obs[:3 * WIN * WIN].reshape(3, WIN, WIN)

    def reach_ratios(self, g, head, h):
        if self.stamp > 2_000_000_000:
            self.seen.fill(0)
            self.stamp = 0
        self.stamp = reach3(g, head, h, self.deltas, self.budget,
                            self.queue, self.seen, self.stamp, self.reach)
        return self.reach

    def observe(self, g, g2, head, h, apple, length, free_cells):
        W = self.W
        hy, hx = divmod(head, W)
        ay, ax = divmod(apple, W)
        cy, cx = divmod(self.center, W)
        egocentric(g2, hy, hx, h, self._win)
        af, ar = rel(ay - hy, ax - hx, h)
        cf, cr = rel(cy - hy, cx - hx, h)
        s = self.scale
        v = self.obs[3 * WIN * WIN:]
        v[0], v[1] = np.tanh(af / s), np.tanh(ar / s)
        v[2], v[3] = np.tanh(cf / s), np.tanh(cr / s)
        v[4] = length / free_cells
        v[5:8] = self.reach_ratios(g, head, h)
        return self.obs.copy(), self.reach
