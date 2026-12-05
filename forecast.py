"""Previsão estatística: Monte Carlo sobre as probabilidades que evoluem no tempo."""
from __future__ import annotations

import numpy as np


def _sample(p: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """Amostra n índices de uma distribuição categórica (inversão da CDF)."""
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    return np.minimum((rng.random(n)[:, None] > cdf[None, :]).sum(axis=1), len(p) - 1)


def monte_carlo(populations, impacts, n_paths: int = 5000, kappa: float = 0.25,
                sigma: float = 0.8, persistence: float = 0.6, seed: int | None = None) -> dict:
    """Simula trajetórias de impacto.

    A cada mês o 'mundo' fica no mesmo cenário (prob. = persistence) ou sorteia outro segundo
    as populações do mês. O impacto x segue um processo de Ornstein-Uhlenbeck discreto:
        x_t = x_{t-1} + kappa * (impacto_do_cenário - x_{t-1}) + sigma * ruído
    (reverte para o impacto do cenário atual, com ruído).
    """
    rng = np.random.default_rng(seed)
    pops = np.asarray(populations, dtype=float)
    t1, k = pops.shape
    impacts = np.asarray(impacts, dtype=float)

    state = _sample(pops[0], rng, n_paths)
    x = np.zeros(n_paths)
    traj = np.empty((t1, n_paths))
    traj[0] = x
    for t in range(1, t1):
        redraw = rng.random(n_paths) > persistence
        state = np.where(redraw, _sample(pops[t], rng, n_paths), state)
        x = x + kappa * (impacts[state] - x) + sigma * rng.standard_normal(n_paths)
        x = np.clip(x, -10, 10)
        traj[t] = x

    q = np.percentile(traj, [10, 50, 90], axis=1)         # (3, T+1): faixa p10-p50-p90
    p_pos = float((traj[-1] > 0).mean())
    return {
        "impact_q": q,
        "p_positive": p_pos,
        "p_positive_se": float(np.sqrt(p_pos * (1 - p_pos) / n_paths)),
        "final_freq": np.bincount(state, minlength=k) / n_paths,
    }
