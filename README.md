# Deep RL market maker on a synthetic limit order book

A DQN agent (Stable-Baselines3) that adjusts the spread and skew of Avellaneda-Stoikov quotes on a simulated single-asset limit order book, evaluated against the plain Avellaneda-Stoikov (AS) policy. Everything runs on synthetic data; no market data is needed.

![Pipeline from the synthetic order book to Avellaneda-Stoikov and two DQN agents, multi-seed evaluation and the reported result](docs/diagram.png)
*How it works, as of 17 Dec 2026. Source: [docs/diagram.html](docs/diagram.html).*

## Result

From `data/processed/simulations/compare_results.json`: one episode per seed (up to 300 steps; it ends early if inventory passes 10), 50 seeds, using the two tracked models. Values are means across seeds (PnL std is across seeds).

| Policy | PnL mean | PnL std | Sharpe | Sortino | Max drawdown | Inventory variance |
|---|---:|---:|---:|---:|---:|---:|
| AS | 6.20 | 103.55 | -0.45 | 0.44 | 79.54 | 9.24 |
| DQN, no vol feature | 3.65 | 194.36 | -0.42 | -0.07 | 128.35 | 7.05 |
| DQN, vol feature | -14.48 | 126.73 | -0.54 | -0.10 | 103.85 | 6.04 |

No policy is clearly better: the differences in mean PnL are a small fraction of the spread across seeds. The DQN agents hold a quarter to a third less inventory variance than AS, at the cost of larger drawdowns and a wider spread of outcomes. Both tracked models were trained for 200k steps with the current code. An earlier version of this README reported a DQN Sharpe of 1.95 against 0.10 for AS; that figure could not be traced to any file in the repository or reproduced, so it was dropped.

## How it works

- `envs/lob_simulator.py`: mid-price follows a GBM; market orders, background limit orders and cancellations arrive as Poisson processes. Each episode draws its volatility from five regimes (sigma 0.008 to 0.045), so the `sigma` in the config only sets the default for the vol feature and the AS quotes.
- `envs/market_making_env.py`: Gymnasium env. Observation: mid-price, spread, depth on both sides, inventory, cash, unrealised PnL, time left, plus two volatility features when enabled. Action: 9 discrete moves that widen or narrow the spread multiplier and shift the skew applied to the AS quotes. Reward: spread revenue minus quadratic and linear inventory penalties, clipped to [-50, 50].
- `policies/avellaneda_stoikov.py`: AS reservation price and half-spread, with a hard inventory cap.
- `policies/rl_dqn_agent.py`: thin wrapper around SB3's DQN (MLP 256x256).
- `experiments/train_dqn.py` and `experiments/compare_policies.py`: training and multi-seed evaluation.
- `dashboard/app.py`: Streamlit view of `compare_results.json`.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/Matteo404404/deep-rl-market-maker-lob.git
cd deep-rl-market-maker-lob
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

This pulls in PyTorch through Stable-Baselines3. Run all commands below from the repository root, since input and output paths are relative to it.

## Run

Evaluate the tracked models and rewrite `compare_results.json` (about 20 seconds on a CPU):

```bash
python -m rl_market_maker.experiments.compare_policies --seeds 50
```

Open the dashboard:

```bash
streamlit run dashboard/app.py
```

Train both DQN variants with `configs/dqn_default.yaml` (200k steps each):

```bash
python -m rl_market_maker.experiments.train_dqn --no-vol
python -m rl_market_maker.experiments.train_dqn
```

Each run writes `best_model_no_vol.zip` or `best_model_vol.zip` (best evaluation checkpoint, the file `compare_policies` loads), a `dqn_mm_*_final.zip`, periodic checkpoints and TensorBoard logs to `data/processed/simulations/`. Training overwrites the tracked models.

Tests:

```bash
pip install pytest
pytest
```

## Layout

```text
configs/dqn_default.yaml          env, agent and training settings
dashboard/app.py                  Streamlit dashboard
data/processed/simulations/       tracked models and compare_results.json
src/rl_market_maker/
  envs/                           LOB simulator and Gymnasium env
  integration/volatility_model.py constant volatility placeholder
  policies/                       AS policy and DQN wrapper
  experiments/                    train_dqn.py, compare_policies.py
  utils/                          config loading and metrics
tests/test_env.py                 seeding and observation tests
```

## Limits

- The "vol feature" is a placeholder. `VolatilityModel` returns the config `sigma` (0.02) as a constant, so the vol variant sees no information about the current regime, and after the first step the AS quotes use sigma 0.02 whatever the regime. An adapter for the GraphSAGE model from the Optiver project was never wired in and has been removed.
- Sharpe and Sortino are computed per episode on step-to-step PnL changes and scaled by sqrt(252). The scaling has no calendar meaning here; read them as relative scores.
- The simulator is stylised: no queue position, latency or fees, and the market maker's fills come only from the Poisson market-order flow.
- 50 evaluation episodes are enough to show that the policies overlap, not to rank them.

## License

MIT. See [LICENSE](LICENSE).
