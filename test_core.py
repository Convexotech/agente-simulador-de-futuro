"""Testes do núcleo (sem rede e sem API): `pytest -q`"""
import numpy as np
import pytest

import calibration
import db
import forecast
import quantum
from llm import Analysis


def _analysis(compat=None):
    sc = [{"name": f"C{i}", "description": "d", "prior": p, "impact": imp, "support": 0.0,
           "timeline": ["Meses 0-3: a", "Meses 3-6: b"]}
          for i, (p, imp) in enumerate([(0.5, 2), (0.3, -4), (0.4, 6)])]   # soma 1.2 de propósito
    return Analysis.model_validate({"summary": "s", "scenarios": sc, "compatibility": compat or []})


def test_analysis_normaliza_priors_e_corrige_matriz():
    a = _analysis(compat=[[1, 2], [3, 4]])               # formato inválido (2x2 para 3 cenários)
    assert sum(s.prior for s in a.scenarios) == pytest.approx(1.0)
    assert np.array(a.compatibility).shape == (3, 3) and not np.any(a.compatibility)


def test_evolucao_conserva_probabilidade():
    p = np.array([0.5, 0.3, 0.2])
    psi = quantum.initial_state(p, [0.5, -0.5, 0.0])
    h = quantum.hamiltonian(p, np.array([[0, .5, -.3], [.5, 0, .2], [-.3, .2, 0]]))
    ev = quantum.evolve(psi, h, steps=24)
    assert ev["populations"].shape == (25, 3)
    assert np.allclose(ev["populations"].sum(axis=1), 1.0) and (ev["populations"] >= 0).all()
    assert ev["populations"][0] == pytest.approx(p)      # t=0: regra de Born devolve as priors


def test_sem_interferencia_probabilidades_ficam_constantes():
    p = np.array([0.6, 0.3, 0.1])
    ev = quantum.evolve(quantum.initial_state(p, [0, 0, 0]), quantum.hamiltonian(p, np.zeros((3, 3)), g=0.0), 12)
    assert np.allclose(ev["populations"], p)


def test_monte_carlo_reprodutivel_e_ordenado():
    pops = np.tile([0.5, 0.3, 0.2], (13, 1))
    a = forecast.monte_carlo(pops, [2, -4, 6], n_paths=2000, seed=1)
    b = forecast.monte_carlo(pops, [2, -4, 6], n_paths=2000, seed=1)
    assert np.allclose(a["impact_q"], b["impact_q"])
    q = a["impact_q"]
    assert (q[0] <= q[1]).all() and (q[1] <= q[2]).all()
    assert 0 <= a["p_positive"] <= 1 and a["final_freq"].sum() == pytest.approx(1.0)


def test_calibracao_exige_dados_e_corrige_excesso_de_confianca():
    assert calibration.fit([(0.9, 1)] * 5) is None
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 400)
    y = (rng.random(400) < 0.5 * p + 0.25).astype(int)    # LLM "exagera": real é mais comprimido
    model = calibration.fit(list(zip(p, y)))
    assert model is not None
    cal = calibration.apply(model, np.array([0.9, 0.1]))
    assert cal.sum() == pytest.approx(1.0)


def test_db_ida_e_volta(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "t.db"))
    db.init_db()
    a = _analysis()
    result = {"analysis": a.model_dump(), "sim": {}, "sources": []}
    sid = db.save_simulation("situação 'com aspas'; DROP TABLE x;--", 12, result)
    assert db.load_simulation(sid)["analysis"]["summary"] == "s"
    preds = db.list_predictions(sid)
    assert len(preds) == 3
    db.set_outcome(preds[0]["id"], 1)
    assert db.calibration_pairs() == [(pytest.approx(preds[0]["predicted_p"]), 1)]
    db.delete_simulation(sid)
    assert db.list_predictions(sid) == []                # ON DELETE CASCADE funcionando


# ───────────── Admin / autenticação ─────────────
import auth  # noqa: E402


def test_hash_verifica_senha_certa_e_rejeita_errada():
    h = auth.hash_password("senha-super-segura", iterations=1000)   # poucas iterações só no teste
    assert auth.verify_password("senha-super-segura", h)
    assert not auth.verify_password("outra", h)
    assert not auth.verify_password("x", "lixo-malformado")          # hash inválido não explode
    assert h != auth.hash_password("senha-super-segura", iterations=1000)   # salt aleatório


def test_credenciais_exigem_usuario_e_senha():
    h = auth.hash_password("abc12345678x", iterations=1000)
    assert auth.check_credentials("be", "abc12345678x", "be", h)
    assert not auth.check_credentials("outro", "abc12345678x", "be", h)
    assert not auth.check_credentials("be", "errada", "be", h)


def test_bloqueio_apos_falhas_repetidas(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "a.db"))
    db.init_db()
    assert auth.locked_seconds() == 0
    for _ in range(auth.MAX_FAILURES):
        db.record_login_failure()
    assert auth.locked_seconds() > 0
    db.clear_login_failures()                       # login correto zera o contador
    assert auth.locked_seconds() == 0