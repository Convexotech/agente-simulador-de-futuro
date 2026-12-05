"""Persistência em SQLite3. Todas as consultas são parametrizadas (sem concatenar texto)."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager

DB_PATH = os.getenv("FUTURO_DB", "futuro.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS simulations (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now')),
    situation      TEXT NOT NULL,
    horizon_months INTEGER NOT NULL,
    result_json    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    simulation_id INTEGER NOT NULL REFERENCES simulations(id) ON DELETE CASCADE,
    scenario_name TEXT NOT NULL,
    predicted_p   REAL NOT NULL,   -- probabilidade a priori (antes da calibração)
    outcome       INTEGER          -- NULL = pendente | 1 = ocorreu | 0 = não ocorreu
);
CREATE TABLE IF NOT EXISTS login_failures (   -- usado pelo bloqueio de força bruta do /Admin
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL
);
"""


@contextmanager
def _conn():
    """Abre conexão, ativa FKs e garante commit/rollback + fechamento."""
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    with _conn() as c:
        c.executescript(_SCHEMA)


def save_simulation(situation: str, horizon: int, result: dict) -> int:
    """Salva a simulação e registra uma previsão pendente por cenário."""
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO simulations (situation, horizon_months, result_json) VALUES (?, ?, ?)",
            (situation, horizon, json.dumps(result, ensure_ascii=False)),
        )
        sim_id = cur.lastrowid
        c.executemany(
            "INSERT INTO predictions (simulation_id, scenario_name, predicted_p) VALUES (?, ?, ?)",
            [(sim_id, s["name"], float(s["prior"])) for s in result["analysis"]["scenarios"]],
        )
    return sim_id


def list_simulations(limit: int = 50) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT id, created_at, situation, horizon_months FROM simulations "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def load_simulation(sim_id: int) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT id, result_json FROM simulations WHERE id = ?", (sim_id,)).fetchone()
    if row is None:
        return None
    result = json.loads(row["result_json"])
    result["id"] = row["id"]
    return result


def list_predictions(sim_id: int) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT id, scenario_name, predicted_p, outcome FROM predictions "
            "WHERE simulation_id = ? ORDER BY id",
            (sim_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def set_outcome(pred_id: int, outcome: int | None) -> None:
    """outcome: 1 (ocorreu), 0 (não ocorreu) ou None (pendente)."""
    with _conn() as c:
        c.execute("UPDATE predictions SET outcome = ? WHERE id = ?", (outcome, pred_id))


def delete_simulation(sim_id: int) -> None:
    with _conn() as c:
        c.execute("DELETE FROM simulations WHERE id = ?", (sim_id,))


def calibration_pairs() -> list[tuple[float, int]]:
    """Pares (probabilidade prevista, resultado real) já resolvidos — dados de treino do ML."""
    with _conn() as c:
        rows = c.execute(
            "SELECT predicted_p, outcome FROM predictions WHERE outcome IS NOT NULL"
        ).fetchall()
    return [(r["predicted_p"], r["outcome"]) for r in rows]


# ───────────────────────────── Funções do painel admin ─────────────────────────────
def all_predictions() -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT p.id, p.simulation_id, s.created_at, p.scenario_name, p.predicted_p, p.outcome "
            "FROM predictions p JOIN simulations s ON s.id = p.simulation_id ORDER BY p.id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def stats() -> dict:
    with _conn() as c:
        n_sims = c.execute("SELECT COUNT(*) FROM simulations").fetchone()[0]
        n_preds = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        n_resolved = c.execute("SELECT COUNT(*) FROM predictions WHERE outcome IS NOT NULL").fetchone()[0]
    size = os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0
    return {"simulations": n_sims, "predictions": n_preds, "resolved": n_resolved, "db_bytes": size}


def delete_all_data() -> None:
    with _conn() as c:
        c.execute("DELETE FROM predictions")
        c.execute("DELETE FROM simulations")


def record_login_failure() -> None:
    with _conn() as c:
        c.execute("INSERT INTO login_failures (ts) VALUES (?)", (time.time(),))


def recent_login_failures(window_s: float) -> list[float]:
    """Timestamps (ordenados) das falhas dentro da janela; limpa as antigas."""
    cutoff = time.time() - window_s
    with _conn() as c:
        c.execute("DELETE FROM login_failures WHERE ts < ?", (cutoff,))
        rows = c.execute("SELECT ts FROM login_failures ORDER BY ts").fetchall()
    return [r["ts"] for r in rows]


def clear_login_failures() -> None:
    with _conn() as c:
        c.execute("DELETE FROM login_failures")