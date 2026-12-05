"""Orquestra: calibração (ML) -> estado quântico -> evolução -> Monte Carlo. Sem I/O, só cálculo."""
from __future__ import annotations

import numpy as np

import calibration
import forecast
import quantum
from llm import Analysis


def simulate(analysis: Analysis, horizon_months: int, g: float = 1.0, gamma: float = 0.25,
             dt: float = 0.15, n_paths: int = 5000, calibrator=None, seed: int | None = None) -> dict:
    sc = analysis.scenarios
    priors = np.array([s.prior for s in sc])
    support = np.array([s.support for s in sc])
    impacts = np.array([s.impact for s in sc])

    priors_cal = calibration.apply(calibrator, priors)                 # 1) ML
    psi0 = quantum.initial_state(priors_cal, support)                  # 2) superposição
    h = quantum.hamiltonian(priors_cal, np.array(analysis.compatibility), g=g)
    ev = quantum.evolve(psi0, h, steps=horizon_months, dt=dt, gamma=gamma)   # 3) interferência
    mc = forecast.monte_carlo(ev["populations"], impacts, n_paths=n_paths, seed=seed)  # 4) previsão

    return {
        "priors_cal": priors_cal.tolist(),
        "calibrated": calibrator is not None,
        "populations": ev["populations"].tolist(),
        "entropy": ev["entropy"].tolist(),
        "coherence": ev["coherence"].tolist(),
        "impact_q": mc["impact_q"].tolist(),
        "p_positive": mc["p_positive"],
        "p_positive_se": mc["p_positive_se"],
        "final_freq": mc["final_freq"].tolist(),
        "params": {"g": g, "gamma": gamma, "dt": dt, "n_paths": n_paths},
    }
