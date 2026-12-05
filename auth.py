"""Autenticação do painel admin.

- Senha NUNCA fica no código: só o hash (PBKDF2-HMAC-SHA256 + salt) vem de env/secrets.
- Comparações em tempo constante (hmac.compare_digest) e usuário+senha sempre verificados juntos,
  para não revelar qual dos dois errou.
- Bloqueio persistido no SQLite: sobrevive a F5/nova sessão (session_state sozinho seria burlável).
- Sessão expira por inatividade.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time

import db

_ALGO = "pbkdf2_sha256"
ITERATIONS = 600_000            # custo do hash: torna ataque de força bruta offline caro
MAX_FAILURES = 5                # tentativas erradas permitidas...
LOCK_WINDOW_S = 15 * 60         # ...dentro desta janela (depois, bloqueia até a janela esvaziar)
SESSION_TTL_S = 30 * 60         # inatividade máxima da sessão admin
DEFAULT_USER = "be"


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    """Gera 'pbkdf2_sha256$iterações$salt$hash' (base64 não contém '$')."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    b64 = lambda b: base64.b64encode(b).decode()
    return "$".join([_ALGO, str(iterations), b64(salt), b64(dk)])


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt_b64, dk_b64 = stored.split("$")
        if algo != _ALGO:
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(dk_b64)
        got = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, int(iters), dklen=len(expected))
        return hmac.compare_digest(got, expected)
    except (ValueError, TypeError):      # hash malformado = falha, nunca exceção para o usuário
        return False


def check_credentials(user: str, password: str, expected_user: str, stored_hash: str) -> bool:
    """Avalia usuário E senha sempre (sem curto-circuito) para não vazar qual errou."""
    user_ok = hmac.compare_digest(user.encode(), expected_user.encode())
    pass_ok = verify_password(password, stored_hash)
    return user_ok and pass_ok


def locked_seconds(now: float | None = None) -> int:
    """Segundos restantes de bloqueio (0 = liberado)."""
    now = now or time.time()
    fails = db.recent_login_failures(LOCK_WINDOW_S)
    if len(fails) < MAX_FAILURES:
        return 0
    return max(0, int(fails[-MAX_FAILURES] + LOCK_WINDOW_S - now) + 1)


def _setting(name: str, default: str = "") -> str:
    """Lê de variável de ambiente ou de .streamlit/secrets.toml."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def logout() -> None:
    import streamlit as st
    for k in ("admin_ok", "admin_ts"):
        st.session_state.pop(k, None)


def require_admin() -> None:
    """Chame no topo da página: mostra o login e interrompe a execução (st.stop) se não autenticado."""
    import streamlit as st

    expected_user = _setting("ADMIN_USER", DEFAULT_USER)
    stored_hash = _setting("ADMIN_PASSWORD_HASH")
    if not stored_hash:                                   # sem hash configurado = painel fechado
        st.error("Painel admin desativado: defina `ADMIN_PASSWORD_HASH`. "
                 "Gere com `python make_admin_hash.py`.")
        st.stop()

    # Sessão válida? (expiração deslizante por inatividade)
    if st.session_state.get("admin_ok") and time.time() - st.session_state.get("admin_ts", 0) < SESSION_TTL_S:
        st.session_state["admin_ts"] = time.time()
        return
    st.session_state["admin_ok"] = False

    st.title("🔐 Acesso restrito")
    wait = locked_seconds()
    if wait > 0:
        st.error(f"Muitas tentativas. Tente novamente em {wait // 60 + 1} min.")
        st.stop()

    with st.form("login"):
        user = st.text_input("Usuário")
        password = st.text_input("Senha", type="password")
        submitted = st.form_submit_button("Entrar")
    if submitted:
        if check_credentials(user, password, expected_user, stored_hash):
            db.clear_login_failures()
            st.session_state.update(admin_ok=True, admin_ts=time.time())
            st.rerun()
        db.record_login_failure()
        st.error("Usuário ou senha inválidos.")       # mensagem genérica de propósito
    st.stop()
