import argparse
import os
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from env import MegaSnakeEnv


def make_env(rank, a):
    def _f():
        env = MegaSnakeEnv(size=a.size, n_obstacles=a.obstacles, map_seed=a.map_seed,
                           sigma=a.sigma, flood_budget=a.budget)
        env = Monitor(env, info_keywords=("score", "pct_max"))
        env = ActionMasker(env, lambda e: e.unwrapped.action_masks())
        env.reset(seed=a.seed + rank)
        return env
    return _f


class ScoreCallback(BaseCallback):
    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep:
                self.logger.record_mean("snake/score", ep["score"])
                self.logger.record_mean("snake/pct_of_max", 100.0 * ep["pct_max"])
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--obstacles", type=int, default=512)
    ap.add_argument("--sigma", type=float, default=80.0)
    ap.add_argument("--map-seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--timesteps", type=int, default=20_000_000)
    ap.add_argument("--ckpt-freq", type=int, default=500_000)
    ap.add_argument("--eval-freq", type=int, default=250_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--logdir", default="runs")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--load", default=None, help="resume / curriculum: path to a .zip model")
    ap.add_argument("--dummy", action="store_true", help="DummyVecEnv instead of SubprocVecEnv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    Vec = DummyVecEnv if a.dummy else SubprocVecEnv
    venv = Vec([make_env(i, a) for i in range(a.n_envs)])
    eval_env = DummyVecEnv([make_env(10_000, a)])

    kw = dict(learning_rate=3e-4, n_steps=512, batch_size=2048, n_epochs=4,
              gamma=0.995, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2,
              policy_kwargs=dict(net_arch=dict(pi=[512, 256], vf=[512, 256])),
              tensorboard_log=a.logdir, device="auto", verbose=1, seed=a.seed)
    if a.load:
        model = MaskablePPO.load(a.load, env=venv, device="auto", tensorboard_log=a.logdir)
    else:
        model = MaskablePPO("MlpPolicy", venv, **kw)

    cbs = [
        CheckpointCallback(max(a.ckpt_freq // a.n_envs, 1), a.out, name_prefix="snake"),
        MaskableEvalCallback(eval_env, best_model_save_path=os.path.join(a.out, "best"),
                             log_path=os.path.join(a.logdir, "eval"),
                             eval_freq=max(a.eval_freq // a.n_envs, 1),
                             n_eval_episodes=3, deterministic=True),
        ScoreCallback(),
    ]
    model.learn(total_timesteps=a.timesteps, callback=cbs, progress_bar=False,
                reset_num_timesteps=not a.load)
    model.save(os.path.join(a.out, "final"))


if __name__ == "__main__":
    main()
