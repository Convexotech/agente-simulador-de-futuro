"""Modelo 'quantum-inspired' de cenários.

IMPORTANTE: não é computação quântica nem física real. Usamos o formalismo (amplitudes, fases,
interferência, regra de Born, decoerência) como ferramenta de modelagem para:
  - representar cenários como uma SUPERPOSIÇÃO (cada cenário tem amplitude complexa);
  - deixar cenários que se reforçam ou se excluem INTERFERIREM entre si;
  - fazer a incerteza crescer com o horizonte (decoerência).
"""
from __future__ import annotations

import numpy as np


def _normalize(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0.0, None)
    s = p.sum()
    return p / s if s > 0 else np.full(len(p), 1.0 / len(p))


def initial_state(priors, support, phase_scale: float = np.pi / 2) -> np.ndarray:
    """ψ0: amplitude = sqrt(p) (regra de Born: |a|² = p). A fase vem da evidência web."""
    p = _normalize(priors)
    phases = -phase_scale * np.asarray(support, dtype=float)
    psi = np.sqrt(p) * np.exp(1j * phases)
    return psi / np.linalg.norm(psi)


def hamiltonian(priors, compat, g: float = 1.0, eps: float = 0.3,
                baseline: float = 0.15) -> np.ndarray:
    """H = diag(energias) + g * (compatibilidade + acoplamento de base).

    - energia E_k = -ln(p_k): cenários improváveis são 'mais energéticos'.
    - compat > 0 acopla cenários que se reforçam; < 0 os que se excluem.
    - baseline: acoplamento fraco entre todos (os 'unknown unknowns').
    - g = 0 desliga a interferência: as probabilidades ficam iguais às a priori.
    """
    p = np.clip(_normalize(priors), 1e-6, 1.0)
    energy = -np.log(p)
    energy = eps * (energy - energy.mean())
    c = np.asarray(compat, dtype=float)
    c = (c + c.T) / 2                        # H precisa ser hermitiana (aqui: simétrica real)
    np.fill_diagonal(c, 0.0)
    k = len(p)
    base = baseline * (np.ones((k, k)) - np.eye(k))
    return np.diag(energy) + g * (c + base)


def shannon_bits(p: np.ndarray) -> float:
    """Entropia da distribuição de medição, em bits (máximo = log2 K)."""
    p = p[p > 1e-12]
    return float(-(p * np.log2(p)).sum())


def evolve(psi0: np.ndarray, h: np.ndarray, steps: int, dt: float = 0.15,
           gamma: float = 0.25) -> dict:
    """Evolui ρ passo a passo: ρ ← D(U ρ U†), com U = exp(-iH·dt) e D = decoerência.

    A decoerência multiplica os termos fora da diagonal por exp(-γ·dt): a 'memória de fase'
    se perde e a distribuição tende a espalhar -> mais incerteza em horizontes longos.
    """
    w, v = np.linalg.eigh(h)
    u = (v * np.exp(-1j * w * dt)) @ v.conj().T          # propagador unitário de 1 passo
    k = len(psi0)
    deph = np.full((k, k), np.exp(-gamma * dt))
    np.fill_diagonal(deph, 1.0)

    rho = np.outer(psi0, psi0.conj())                    # matriz densidade (estado puro)
    pops, entropy, coherence = [], [], []

    def record(r):
        p = np.clip(np.real(np.diag(r)), 0.0, None)      # regra de Born: P_k = ρ_kk
        p = p / p.sum()
        pops.append(p)
        entropy.append(shannon_bits(p))
        coherence.append(float(np.abs(r - np.diag(np.diag(r))).sum()))   # norma l1 fora da diagonal

    record(rho)
    for _ in range(steps):
        rho = u @ rho @ u.conj().T
        rho = rho * deph
        record(rho)

    return {"populations": np.array(pops), "entropy": np.array(entropy),
            "coherence": np.array(coherence)}
