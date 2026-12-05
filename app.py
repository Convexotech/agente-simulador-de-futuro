"""Simulador de Futuro — interface Streamlit.  Rode com:  streamlit run app.py"""
from __future__ import annotations

import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from groq import Groq

import calibration
import db
import llm
import pipeline
import web_search

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_SITUATION_CHARS = 1500

st.set_page_config(page_title="Simulador de Futuro", page_icon="🔮", layout="wide")
db.init_db()


# ───────────────────────────── Sidebar (configurações) ─────────────────────────────
def sidebar() -> dict:
    st.sidebar.header("⚙️ Configurações")
    key = st.sidebar.text_input("Groq API key", type="password",
                                help="Ou defina GROQ_API_KEY no ambiente / .streamlit/secrets.toml")
    if not key:
        key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:      # sem secrets.toml
            key = ""
    model = st.sidebar.text_input("Modelo Groq", DEFAULT_MODEL,
                                  help="Confira os modelos ativos no console da Groq.")
    horizon = st.sidebar.slider("Horizonte (meses)", 3, 60, 24)
    use_web = st.sidebar.checkbox("🌐 Buscar evidências na web", value=True)
    with st.sidebar.expander("⚛️ Parâmetros quânticos / estatísticos"):
        g = st.slider("Interferência g", 0.0, 2.0, 1.0, 0.1,
                      help="0 = desliga interferência (probabilidades ficam nas a priori).")
        gamma = st.slider("Decoerência γ", 0.0, 1.0, 0.25, 0.05,
                          help="Maior = a incerteza cresce mais rápido com o tempo.")
        n_paths = st.select_slider("Trajetórias Monte Carlo", [1000, 5000, 10000, 20000], 5000)
    return {"api_key": key, "model": model, "horizon": horizon, "use_web": use_web,
            "g": g, "gamma": gamma, "n_paths": n_paths}


# ───────────────────────────── Execução da simulação ─────────────────────────────
def run_simulation(situation: str, cfg: dict) -> None:
    if not cfg["api_key"]:
        st.error("Informe a API key da Groq na barra lateral.")
        return
    client = Groq(api_key=cfg["api_key"], timeout=60.0, max_retries=2)
    with st.status("Simulando futuros...", expanded=True) as status:
        try:
            sources: list[dict] = []
            if cfg["use_web"]:
                st.write("🌐 Buscando evidências na web...")
                sources = web_search.collect_evidence(situation)
                st.write(f"→ {len(sources)} fontes encontradas")
            st.write("🧠 Gerando cenários com a Groq...")
            analysis = llm.analyze_situation(client, cfg["model"], situation, cfg["horizon"],
                                             web_search.format_evidence(sources))
            st.write("⚛️ Interferência quântica + Monte Carlo...")
            calibrator = calibration.fit(db.calibration_pairs())      # ML com seu histórico
            sim = pipeline.simulate(analysis, cfg["horizon"], g=cfg["g"], gamma=cfg["gamma"],
                                    n_paths=cfg["n_paths"], calibrator=calibrator)
            result = {"situation": situation, "horizon": cfg["horizon"],
                      "analysis": analysis.model_dump(), "sources": sources, "sim": sim}
            result["id"] = db.save_simulation(situation, cfg["horizon"], result)
            st.session_state["result"] = result
            status.update(label="Simulação concluída", state="complete", expanded=False)
        except Exception as exc:       # mostra o tipo do erro sem despejar stack trace na UI
            status.update(label="Falhou", state="error")
            st.error(f"Falha na simulação ({type(exc).__name__}): {exc}")


# ───────────────────────────── Visualização ─────────────────────────────
def render_result(r: dict) -> None:
    a, s = r["analysis"], r["sim"]
    names = [sc["name"] for sc in a["scenarios"]]
    pops = np.array(s["populations"])
    months = list(range(pops.shape[0]))
    final = pops[-1]
    top = int(final.argmax())
    ent = s["entropy"]

    st.subheader("Resumo")
    st.write(a["summary"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cenário dominante no horizonte", names[top], f"{final[top]:.0%}")
    c2.metric("P(impacto líquido > 0)", f"{s['p_positive']:.0%}", f"IC95% ± {1.96 * s['p_positive_se']:.1%}")
    c3.metric("Incerteza (bits)", f"{ent[-1]:.2f}", f"{ent[-1] - ent[0]:+.2f} vs hoje", delta_color="off")
    c4.metric("Impacto mediano no horizonte", f"{s['impact_q'][1][-1]:+.1f}")
    if s["calibrated"]:
        st.caption("✅ Probabilidades calibradas com o seu histórico (regressão logística).")

    t1, t2, t3, t4 = st.tabs(["🌳 Cenários", "⚛️ Evolução quântica", "📈 Previsão Monte Carlo", "🔗 Fontes"])

    with t1:
        for i, sc in enumerate(a["scenarios"]):
            head = (f"{sc['name']} — a priori {sc['prior']:.0%} → {final[i]:.0%} em {r['horizon']} meses "
                    f"· impacto {sc['impact']:+.0f}")
            with st.expander(head, expanded=(i == top)):
                st.write(sc["description"])
                st.markdown("**Desdobramento**")
                for step in sc["timeline"]:
                    st.markdown(f"- {step}")
                if sc["signals"]:
                    st.markdown("**Sinais para observar:** " + " · ".join(sc["signals"]))
        col_a, col_b = st.columns(2)
        col_a.markdown("**Incertezas-chave**\n\n" + "\n".join(f"- {x}" for x in a["key_uncertainties"]))
        col_b.markdown("**Vetores de mudança**\n\n" + "\n".join(f"- {x}" for x in a["drivers"]))

    with t2:
        fig = go.Figure()
        for i, n in enumerate(names):
            fig.add_trace(go.Scatter(x=months, y=pops[:, i], name=n, stackgroup="one", mode="lines"))
        fig.update_layout(title="Probabilidade de cada cenário ao longo do tempo (regra de Born)",
                          xaxis_title="Meses", yaxis=dict(tickformat=".0%", title="Probabilidade"),
                          height=400)
        st.plotly_chart(fig)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=months, y=ent, name="Incerteza (bits)"))
        fig2.add_trace(go.Scatter(x=months, y=s["coherence"], name="Coerência (interferência)"))
        fig2.update_layout(title="Incerteza cresce e a coerência decai (decoerência)",
                           xaxis_title="Meses", height=320)
        st.plotly_chart(fig2)
        st.caption("Modelo *quantum-inspired*: usa o formalismo (amplitudes, fases, interferência, "
                   "decoerência) como ferramenta de modelagem — não é física quântica real nem garantia de futuro.")

    with t3:
        q = np.array(s["impact_q"])
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=months, y=q[2], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig3.add_trace(go.Scatter(x=months, y=q[0], fill="tonexty", line=dict(width=0),
                                  name="Faixa p10–p90"))
        fig3.add_trace(go.Scatter(x=months, y=q[1], name="Mediana", line=dict(width=3)))
        fig3.add_hline(y=0, line_dash="dot")
        fig3.update_layout(title="Impacto líquido projetado (leque de incerteza)",
                           xaxis_title="Meses", yaxis_title="Impacto (-10 a +10)", height=400)
        st.plotly_chart(fig3)
        fig4 = go.Figure()
        fig4.add_trace(go.Bar(x=names, y=[sc["prior"] for sc in a["scenarios"]], name="A priori (LLM)"))
        fig4.add_trace(go.Bar(x=names, y=s["priors_cal"], name="Calibrada (ML)"))
        fig4.add_trace(go.Bar(x=names, y=final, name=f"Após {r['horizon']} meses"))
        fig4.update_layout(barmode="group", yaxis=dict(tickformat=".0%"), height=360,
                           title="Probabilidades: a priori → calibrada → horizonte")
        st.plotly_chart(fig4)

    with t4:
        if not r["sources"]:
            st.info("Nenhuma fonte externa foi usada nesta simulação.")
        for src in r["sources"]:
            st.markdown(f"- [{src['title'] or src['url']}]({src['url']})  \n  {src['snippet']}")


# ───────────────────────────── Histórico e calibração ─────────────────────────────
def history_tab() -> None:
    pairs = db.calibration_pairs()
    c1, c2, c3 = st.columns(3)
    c1.metric("Previsões resolvidas", len(pairs), f"mín. {calibration.MIN_SAMPLES} p/ calibrar", delta_color="off")
    b = calibration.brier(pairs)
    c2.metric("Brier score", f"{b:.3f}" if b is not None else "—", help="0 = perfeito; 0.25 = chute")
    c3.metric("Calibrador ML", "ativo" if calibration.fit(pairs) else "inativo")

    sims = db.list_simulations()
    if not sims:
        st.info("Nenhuma simulação salva ainda.")
        return
    labels = {x["id"]: f"#{x['id']} · {x['created_at'][:16]} · {x['situation'][:70]}" for x in sims}
    sim_id = st.selectbox("Simulação", list(labels), format_func=labels.get)
    st.markdown("**Registre o que realmente aconteceu** (alimenta a calibração):")
    options = {"pendente": None, "ocorreu": 1, "não ocorreu": 0}
    preds = db.list_predictions(sim_id)
    choices = {}
    for p in preds:
        current = {None: "pendente", 1: "ocorreu", 0: "não ocorreu"}[p["outcome"]]
        choices[p["id"]] = st.radio(f"{p['scenario_name']} (prev. {p['predicted_p']:.0%})",
                                    list(options), index=list(options).index(current),
                                    horizontal=True, key=f"out_{p['id']}")
    col_save, col_load, col_del = st.columns(3)
    if col_save.button("💾 Salvar resultados"):
        for pid, label in choices.items():
            db.set_outcome(pid, options[label])
        st.success("Resultados salvos.")
    if col_load.button("📂 Abrir na aba Simular"):
        st.session_state["result"] = db.load_simulation(sim_id)
        st.info("Carregada — volte para a aba Simular.")
    if col_del.button("🗑️ Excluir simulação"):
        db.delete_simulation(sim_id)
        st.rerun()


# ───────────────────────────── Página ─────────────────────────────
cfg = sidebar()
st.title("🔮 Simulador de Futuro")
st.caption("Descreva uma situação → o agente busca evidências, gera cenários (Groq), evolui as "
           "probabilidades com interferência quântica e projeta o impacto por Monte Carlo.")

tab_sim, tab_hist = st.tabs(["🔮 Simular", "📚 Histórico e calibração"])
with tab_sim:
    situation = st.text_area("Qual situação você quer simular?", height=130,
                             max_chars=MAX_SITUATION_CHARS,
                             placeholder="Ex.: Vou pedir demissão para abrir uma startup de IA com 6 meses de reserva financeira...")
    if st.button("🔮 Simular futuro", type="primary", disabled=not situation.strip()):
        run_simulation(situation.strip(), cfg)
    if "result" in st.session_state and st.session_state["result"]:
        render_result(st.session_state["result"])
with tab_hist:
    history_tab()
