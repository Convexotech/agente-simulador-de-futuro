"""Painel administrativo (protegido por login).  Acessível pelo menu lateral do Streamlit."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Admin · Simulador de Futuro", page_icon="🔐", layout="wide")

import auth        # noqa: E402  (após set_page_config, que deve ser o 1º comando Streamlit)
import calibration  # noqa: E402
import db           # noqa: E402

db.init_db()
auth.require_admin()          # ← tudo abaixo só executa se autenticado

# ───────────────────────────── Cabeçalho ─────────────────────────────
st.title("🛠️ Painel administrativo")
if st.sidebar.button("Sair"):
    auth.logout()
    st.rerun()
st.sidebar.caption("Sessão expira após 30 min de inatividade.")

# ───────────────────────────── Métricas gerais ─────────────────────────────
stt = db.stats()
pairs = db.calibration_pairs()
brier = calibration.brier(pairs)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Simulações", stt["simulations"])
c2.metric("Previsões", stt["predictions"])
c3.metric("Resolvidas", stt["resolved"])
c4.metric("Brier score", f"{brier:.3f}" if brier is not None else "—")
c5.metric("Tamanho do banco", f"{stt['db_bytes'] / 1024:.0f} KB")

tab_sim, tab_pred, tab_cal, tab_db = st.tabs(
    ["🗂️ Simulações", "🎯 Previsões", "📐 Calibração", "💾 Banco de dados"])

# ───────────────────────────── Simulações ─────────────────────────────
with tab_sim:
    sims = db.list_simulations(limit=1000)
    if not sims:
        st.info("Sem simulações.")
    else:
        df = pd.DataFrame(sims).rename(columns={"id": "ID", "created_at": "Criada em (UTC)",
                                                "situation": "Situação", "horizon_months": "Meses"})
        st.dataframe(df, hide_index=True)
        sim_id = st.selectbox("Inspecionar / excluir", [x["id"] for x in sims],
                              format_func=lambda i: f"#{i}")
        res = db.load_simulation(sim_id)
        with st.expander("Resumo gerado pelo LLM", expanded=True):
            st.write(res["analysis"]["summary"])
        if st.button("🗑️ Excluir esta simulação", key="del_one"):
            db.delete_simulation(sim_id)
            st.rerun()

# ───────────────────────────── Previsões ─────────────────────────────
with tab_pred:
    preds = db.all_predictions()
    if not preds:
        st.info("Sem previsões.")
    else:
        dfp = pd.DataFrame(preds)
        dfp["status"] = dfp["outcome"].map({1: "ocorreu", 0: "não ocorreu"}).fillna("pendente")
        only = st.radio("Filtro", ["todas", "pendente", "ocorreu", "não ocorreu"], horizontal=True)
        view = dfp if only == "todas" else dfp[dfp["status"] == only]
        st.dataframe(view.drop(columns=["outcome"]), hide_index=True)
        st.download_button("⬇️ Exportar CSV", view.to_csv(index=False).encode("utf-8"),
                           "previsoes.csv", "text/csv")

# ───────────────────────────── Calibração ─────────────────────────────
with tab_cal:
    st.write(f"Calibrador ML: **{'ativo' if calibration.fit(pairs) else 'inativo'}** "
             f"({len(pairs)}/{calibration.MIN_SAMPLES} previsões resolvidas necessárias).")
    if pairs:
        d = pd.DataFrame(pairs, columns=["p", "y"])
        d["faixa"] = pd.cut(d["p"], [0, .2, .4, .6, .8, 1.0], include_lowest=True)
        rel = d.groupby("faixa", observed=True).agg(prevista=("p", "mean"), observada=("y", "mean"),
                                                    n=("y", "size")).reset_index()
        rel["faixa"] = rel["faixa"].astype(str)
        st.dataframe(rel, hide_index=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibração perfeita",
                                 line=dict(dash="dot")))
        fig.add_trace(go.Scatter(x=rel["prevista"], y=rel["observada"], mode="lines+markers",
                                 name="Seu histórico"))
        fig.update_layout(title="Curva de confiabilidade", xaxis_title="Probabilidade prevista",
                          yaxis_title="Frequência observada", height=380)
        st.plotly_chart(fig)
        st.caption("Acima da diagonal = o LLM subestima; abaixo = superestima (excesso de confiança).")

# ───────────────────────────── Banco de dados ─────────────────────────────
with tab_db:
    try:
        with open(db.DB_PATH, "rb") as f:
            st.download_button("⬇️ Baixar backup (.db)", f.read(), "futuro_backup.db",
                               "application/octet-stream")
    except FileNotFoundError:
        st.info("Arquivo do banco ainda não existe.")
    st.divider()
    st.markdown("**Zona de perigo**")
    confirm = st.text_input("Digite APAGAR para liberar a exclusão de todos os dados")
    if st.button("🧨 Apagar todas as simulações", disabled=confirm != "APAGAR"):
        db.delete_all_data()
        st.success("Dados apagados.")
        st.rerun()
