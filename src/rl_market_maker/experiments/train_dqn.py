"""
train_dqn.py
============
Entry-point to train the DQN market maker.

Usage:
  python -m rl_market_maker.experiments.train_dqn --config configs/dqn_default.yaml
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np

from rl_market_maker.envs.market_making_env import MarketMakingEnv
from rl_market_maker.integration.volatility_model import VolatilityModel
from rl_market_maker.policies.rl_dqn_agent import DQNMarketMaker
from rl_market_maker.utils.config import load_config


def make_env(cfg: dict, seed: int, use_vol: bool) -> MarketMakingEnv:
    """Factory so train and eval envs are built identically."""
    vol_model = VolatilityModel(default_vol=cfg["env"]["sim_kwargs"]["sigma"])
    return MarketMakingEnv(
        episode_steps     = cfg["env"]["episode_steps"],
        sim_kwargs        = {**cfg["env"]["sim_kwargs"], "seed": seed},
        as_kwargs         = cfg["env"]["as_kwargs"],
        use_vol_features  = use_vol,
        vol_model         = vol_model,
        inventory_limit   = cfg["env"]["inventory_limit"],
        inv_penalty_alpha = cfg["env"].get("inv_penalty_alpha", 0.001),
        inv_penalty_beta  = cfg["env"].get("inv_penalty_beta",  0.0005),
        seed              = seed,
    )


def main(config_path: str, no_vol: bool = False) -> None:
    cfg  = load_config(config_path)
    seed = cfg["training"]["seed"]
    use_vol = cfg["env"]["use_vol_features"] and not no_vol
    tag = "vol" if use_vol else "no_vol"
    save_dir = "data/processed/simulations"

    random.seed(seed)
    np.random.seed(seed)

    train_env = make_env(cfg, seed=seed,     use_vol=use_vol)
    eval_env  = make_env(cfg, seed=seed + 1, use_vol=use_vol)

    agent = DQNMarketMaker(
        env             = train_env,
        learning_rate   = cfg["agent"]["learning_rate"],
        buffer_size     = cfg["agent"]["buffer_size"],
        batch_size      = cfg["agent"]["batch_size"],
        gamma           = cfg["agent"]["gamma"],
        exploration_fraction   = cfg["agent"]["exploration_fraction"],
        exploration_final_eps  = cfg["agent"]["exploration_final_eps"],
        target_update_interval = cfg["agent"]["target_update_interval"],
        learning_starts        = cfg["agent"].get("learning_starts", 2000),
        tensorboard_log = f"{save_dir}/tb_logs",
        seed            = seed,
    )

    agent.train(
        total_timesteps = cfg["training"]["total_timesteps"],
        eval_env        = eval_env,
        eval_freq       = cfg["training"]["eval_freq"],
        save_dir        = save_dir,
    )
    # EvalCallback always writes best_model.zip; rename it to the name compare_policies loads.
    best = f"{save_dir}/best_model.zip"
    if os.path.exists(best):
        os.replace(best, f"{save_dir}/best_model_{tag}.zip")
    agent.save(f"{save_dir}/dqn_mm_{tag}_final")
    print(f"Training complete: {save_dir}/best_model_{tag}.zip, {save_dir}/dqn_mm_{tag}_final.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dqn_default.yaml")
    parser.add_argument("--no-vol", action="store_true",
                        help="train without the volatility features in the observation")
    args = parser.parse_args()
    main(args.config, args.no_vol)