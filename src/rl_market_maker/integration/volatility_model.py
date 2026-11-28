"""
volatility_model.py
===================
Volatility signal for the market-making env.

Only a constant placeholder is implemented: predict() returns default_vol.
"""
from __future__ import annotations


class VolatilityModel:
    def __init__(self, default_vol: float = 0.02) -> None:
        self.default_vol = default_vol

    def predict(self, lob_history: list[dict]) -> dict:
        return {"vol_forecast": self.default_vol, "systemic_score": 0.0}
