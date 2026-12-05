"""ML: calibração das probabilidades do LLM com o seu histórico real (regressão logística).

Fluxo: você registra se cada cenário ocorreu -> o sistema aprende o viés do LLM (ex.: excesso de
confiança) e corrige as próximas probabilidades. Sem dados suficientes, não altera nada.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

MIN_SAMPLES = 15
_EPS = 1e-3


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit(pairs: list[tuple[float, int]]):
    """Treina logit(p_prevista) -> P(ocorreu). Devolve None se não houver dados suficientes."""
    if len(pairs) < MIN_SAMPLES:
        return None
    p = np.array([a for a, _ in pairs], dtype=float)
    y = np.array([b for _, b in pairs], dtype=int)
    if len(set(y.tolist())) < 2:          # só um tipo de resultado: nada a aprender
        return None
    return LogisticRegression(C=1.0).fit(_logit(p), y)


def apply(model, priors) -> np.ndarray:
    """Aplica a calibração e renormaliza para somar 1."""
    p = np.asarray(priors, dtype=float)
    if model is None:
        return p / p.sum()
    q = model.predict_proba(_logit(p))[:, 1]
    return q / q.sum()


def brier(pairs: list[tuple[float, int]]) -> float | None:
    """Erro quadrático médio das previsões (0 = perfeito; 0.25 = chute de 50%)."""
    if not pairs:
        return None
    return float(np.mean([(p - y) ** 2 for p, y in pairs]))
