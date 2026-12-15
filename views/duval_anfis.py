"""Halaman 2: Visualisasi Segitiga Duval 1, Aktivasi ANFIS, dan Fuzzy."""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from core.config import PRIMARY_CYAN
from core.visuals import (
    plot_duval_pln,
    plot_fuzzy_mf_4level,
    style_pln_chart,
)


def render_duval_anfis(result: dict):
    """Merender halaman Duval & ANFIS."""
    if result["is_empty_input"]:
        st.markdown("""
        <div class="empty-state-box">
            <div class="empty-state-title">Belum Ada Data Gas untuk Dipetakan</div>
            <div class="empty-state-sub">
                Masukkan konsentrasi gas terlarut (ppm) pada sidebar kiri atau pilih salah satu contoh data untuk melihat
                plot <span class="code-tag">DUVAL TRIANGLE 1</span>, rasio <span class="code-tag">IEC 60599</span>,
                aktivasi aturan ANFIS, dan kurva fuzzy.
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    r1_c1, r1_c2 = st.columns([1.15, 1])
    with r1_c1:
        st.plotly_chart(
            plot_duval_pln(result["p_ch4"], result["p_c2h4"], result["p_c2h2"]),
            use_container_width=True,
        )
        st.markdown(f"""
        <div class="ratio-strip">
            <span><b>%CH₄:</b> <span class="num-inter">{result['p_ch4']:.1f}%</span></span>
            <span><b>%C₂H₄:</b> <span class="num-inter">{result['p_c2h4']:.1f}%</span></span>
            <span><b>%C₂H₂:</b> <span class="num-inter">{result['p_c2h2']:.1f}%</span></span>
            <span><b>C₂H₂/C₂H₄:</b> <span class="num-inter">{result['r1']:.2f}</span></span>
            <span><b>CH₄/H₂:</b> <span class="num-inter">{result['r2']:.2f}</span></span>
            <span><b>C₂H₄/C₂H₆:</b> <span class="num-inter">{result['r3']:.2f}</span></span>
        </div>
        """, unsafe_allow_html=True)

    with r1_c2:
        anfis_weights = result["anfis_weights"]
        top_idx = np.argsort(anfis_weights)[::-1][:8]
        df_r = pd.DataFrame({
            "Rule": [f"Rule #{i+1}" for i in top_idx],
            "Bobot": (anfis_weights[top_idx] * 100.0).round(1),
        }).iloc[::-1]
        fig_anf = go.Figure(go.Bar(
            x=df_r["Bobot"],
            y=df_r["Rule"],
            orientation="h",
            marker_color=PRIMARY_CYAN,
            text=[f"{v:.1f}%" for v in df_r["Bobot"]],
            textposition="outside",
            textfont=dict(size=12, family="Inter"),
        ))
        style_pln_chart(fig_anf, f"Aktivasi Aturan ANFIS (Prediksi: {result['pred_anfis']})", height=265)
        fig_anf.update_yaxes(tickfont=dict(size=12, family="JetBrains Mono"))
        fig_anf.update_xaxes(range=[0, max(30, float(df_r["Bobot"].max()) * 1.25)])
        st.plotly_chart(fig_anf, use_container_width=True)

        sugeno_scores = result["sugeno_scores"]
        df_sug = pd.DataFrame({
            "Kategori": list(sugeno_scores.keys()),
            "Skor": [round(v, 2) for v in sugeno_scores.values()],
        })
        fig_sug = go.Figure(go.Bar(
            x=df_sug["Kategori"],
            y=df_sug["Skor"],
            marker_color=["#16a34a", "#eab308", "#f97316", "#dc2626"],
            text=[f"{v:.2f}" for v in df_sug["Skor"]],
            textposition="outside",
            textfont=dict(size=12, family="Inter"),
        ))
        style_pln_chart(fig_sug, "Skor Fuzzy Sugeno (4 Kategori)", height=225)
        fig_sug.update_yaxes(range=[0, 1.18])
        st.plotly_chart(fig_sug, use_container_width=True)

    st.write("")
    with st.expander("Lihat Kurva Fungsi Keanggotaan Fuzzy (TDCG & C₂H₂)", expanded=False):
        fig_t, fig_c = plot_fuzzy_mf_4level(result["tdcg_val"], result["gas"]["C2H2"])
        f1, f2 = st.columns(2)
        f1.plotly_chart(fig_t, use_container_width=True)
        f2.plotly_chart(fig_c, use_container_width=True)
