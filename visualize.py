import argparse
import time
import numpy as np
import pygame
from env import MegaSnakeEnv
from features import R as P
from baseline import BaselineAgent

PAL = np.array([[16, 16, 20], [255, 190, 0], [50, 200, 90], [0, 0, 0], [255, 50, 50]], np.uint8)


def paint(rgb, y, x, r, col):
    rgb[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1] = col


def render(env):
    N = env.N
    rgb = PAL[env.g2[P:P + N, P:P + N]]
    hy, hx = (v - P for v in divmod(env.head, env.W))
    if env.apple >= 0:
        ay, ax = (v - P for v in divmod(env.apple, env.W))
        paint(rgb, ay, ax, 1, (255, 50, 50))
    paint(rgb, hy, hx, 1, (255, 255, 255))
    return rgb, hy, hx


def headcam(rgb, hy, hx, size=100):
    N, half = rgb.shape[0], size // 2
    cam = np.zeros((size, size, 3), np.uint8)
    y0, x0 = hy - half, hx - half
    sy0, sy1 = max(y0, 0), min(y0 + size, N)
    sx0, sx1 = max(x0, 0), min(x0 + size, N)
    if sy1 > sy0 and sx1 > sx0:
        cam[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return cam


def to_surface(arr):
    return pygame.surfarray.make_surface(np.ascontiguousarray(arr.swapaxes(0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--obstacles", type=int, default=512)
    ap.add_argument("--sigma", type=float, default=80.0)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--agent", choices=["baseline", "ppo"], default="baseline")
    ap.add_argument("--model", default=None)
    ap.add_argument("--window", type=int, default=0, help="window px (default = map size, 1:1)")
    ap.add_argument("--steps-per-frame", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    env = MegaSnakeEnv(size=a.size, n_obstacles=a.obstacles, sigma=a.sigma, flood_budget=a.budget)
    if a.agent == "ppo":
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(a.model)
        policy = lambda obs: int(model.predict(obs, action_masks=env.action_masks(),
                                               deterministic=True)[0])
    else:
        agent = BaselineAgent(env)
        policy = lambda obs: agent.act(env)

    pygame.init()
    win = a.window or env.N
    screen = pygame.display.set_mode((win, win))
    pygame.display.set_caption("MegaSnake")
    font = pygame.font.SysFont("consolas,monospace", 16)
    clock = pygame.time.Clock()

    obs, _ = env.reset(seed=a.seed)
    if a.agent == "baseline":
        agent.reset()
    spf, paused, sps, last_score, episode = a.steps_per_frame, False, 0.0, None, 0
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_UP:
                    spf *= 2
                elif e.key == pygame.K_DOWN:
                    spf = max(1, spf // 2)
        if not paused:
            t0, n = time.perf_counter(), 0
            for _ in range(spf):
                obs, _, term, trunc, info = env.step(policy(obs))
                n += 1
                if term or trunc:
                    last_score = info["score"]
                    episode += 1
                    obs, _ = env.reset(seed=a.seed + episode)
                    if a.agent == "baseline":
                        agent.reset()
                    break
            sps = 0.9 * sps + 0.1 * (n / max(time.perf_counter() - t0, 1e-9))

        rgb, hy, hx = render(env)
        surf = to_surface(rgb)
        if win != env.N:
            surf = pygame.transform.scale(surf, (win, win))
        screen.blit(surf, (0, 0))
        cam = pygame.transform.scale(to_surface(headcam(rgb, hy, hx)), (300, 300))
        screen.blit(cam, (win - 304, 4))
        pygame.draw.rect(screen, (255, 255, 255), (win - 305, 3, 302, 302), 1)

        score = env.length - env.init_length
        lines = [f"score      {score:,}",
                 f"% of max   {100 * score / env.max_score:.4f}%  (max {env.max_score:,})",
                 f"steps/sec  {sps:,.0f}   x{spf}/frame",
                 f"reachable  {int(env.prev_max * env.budget):,} (best dir, cap {env.budget:,})",
                 f"last ep    {last_score if last_score is not None else '-'}   ep #{episode}"]
        for i, t in enumerate(lines):
            screen.blit(font.render(t, True, (255, 255, 255), (0, 0, 0)), (8, 8 + 20 * i))
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
