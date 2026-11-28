import numpy as np

from rl_market_maker.envs.market_making_env import MarketMakingEnv


def rollout(env, steps=50):
    env.reset()
    pnl = []
    for _ in range(steps):
        _, _, terminated, truncated, info = env.step(4)
        pnl.append(info["pnl"])
        if terminated or truncated:
            break
    return env.sim.sigma, pnl


def test_same_seed_same_episode():
    a = rollout(MarketMakingEnv(episode_steps=50, sim_kwargs={"seed": 0}, seed=0))
    b = rollout(MarketMakingEnv(episode_steps=50, sim_kwargs={"seed": 0}, seed=0))
    assert a == b


def test_later_episodes_differ():
    env = MarketMakingEnv(episode_steps=50, seed=0)
    first, second = rollout(env), rollout(env)
    assert first != second


def test_observation_shape():
    for use_vol, dim in [(False, 8), (True, 10)]:
        env = MarketMakingEnv(use_vol_features=use_vol, seed=1)
        obs, _ = env.reset()
        assert obs.shape == (dim,) and np.isfinite(obs).all()
