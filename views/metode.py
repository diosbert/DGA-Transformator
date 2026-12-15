"""Halaman 4: Tentang Metode & Evaluasi Performa Model AI."""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from core.config import (
    ACCENT_GOLD,
    PRIMARY_CYAN,
    PRIMARY_TEAL,
)
from core.visuals import style_pln_chart


def render_metode(engine):
    """Merender halaman Tentang Metode dalam 3 tab ringkas."""
    dash_data = engine.dash_data
    audit = dash_data["dataset_audit"]
    best_d = dash_data["best_model_detail"]

    a1, a2, a3, a4 = st.columns(4)
    a1.markdown(f'<div class="mini-card"><div class="mini-label">Data Bersih</div><div class="mini-val">{audit["final_clean_samples"]}</div><div class="mini-sub">Dari {audit["raw_rows"]} baris mentah</div></div>', unsafe_allow_html=True)
    a2.markdown(f'<div class="mini-card" style="border-top-color:#16a34a;"><div class="mini-label">Akurasi Uji</div><div class="mini-val">{best_d["accuracy"]*100:.2f}%</div><div class="mini-sub">95% CI [{best_d["bootstrap_ci_95"]["accuracy"][0]*100:.1f}–{best_d["bootstrap_ci_95"]["accuracy"][1]*100:.1f}%]</div></div>', unsafe_allow_html=True)
    a3.markdown(f'<div class="mini-card" style="border-top-color:{PRIMARY_TEAL};"><div class="mini-label">Macro-F1</div><div class="mini-val">{best_d["macro_f1"]*100:.2f}%</div><div class="mini-sub">Precision {best_d["macro_precision"]*100:.2f}%</div></div>', unsafe_allow_html=True)
    a4.markdown(f'<div class="mini-card" style="border-top-color:{ACCENT_GOLD};"><div class="mini-label">Set Uji / Latih</div><div class="mini-val">{audit["test_samples"]} / {audit["train_samples"]}</div><div class="mini-sub">{audit["unique_transformers"]} trafo unik</div></div>', unsafe_allow_html=True)

    st.write("")
    tab1, tab2, tab3 = st.tabs(["Perbandingan Model", "Confusion Matrix", "Faktor Penentu (AI)"])

    with tab1:
        df_lb = pd.DataFrame(dash_data["model_leaderboard"])
        df_lb_show = df_lb[["model", "test_acc", "test_macro_f1", "test_macro_prec", "test_macro_rec"]].copy()
        for col in ["test_acc", "test_macro_f1", "test_macro_prec", "test_macro_rec"]:
            df_lb_show[col] = (df_lb_show[col] * 100).round(2)
        df_lb_show.columns = ["Model", "Akurasi (%)", "Macro-F1 (%)", "Precision (%)", "Recall (%)"]

        l1, l2 = st.columns([1.1, 1])
        with l1:
            st.markdown('<div class="panel-header">Leaderboard Model (Test Set)</div>', unsafe_allow_html=True)
            st.dataframe(df_lb_show, use_container_width=True, hide_index=True, height=345)
        with l2:
            df_s_lb = df_lb.sort_values("test_macro_f1", ascending=True)
            fig_lb = go.Figure(go.Bar(
                x=df_s_lb["test_macro_f1"] * 100,
                y=df_s_lb["model"],
                orientation="h",
                marker_color=[PRIMARY_TEAL if m == "Ensemble_SoftVoting" else PRIMARY_CYAN for m in df_s_lb["model"]],
                text=[f"{v*100:.1f}%" for v in df_s_lb["test_macro_f1"]],
                textposition="outside",
                textfont=dict(size=12, family="Inter"),
            ))
            style_pln_chart(fig_lb, "Ranking Macro-F1 (%)", height=365)
            fig_lb.update_xaxes(range=[0, 114])
            st.plotly_chart(fig_lb, use_container_width=True)

        st.markdown('<div class="panel-header">Perbandingan Baseline Konvensional <span class="code-tag">IEC 60599</span> <span class="code-tag">DUVAL TRIANGLE 1</span></div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(dash_data["baseline_comparison"]), use_container_width=True, hide_index=True)

    with tab2:
        cm_sel = st.selectbox("Pilih Model", ["Ensemble_SoftVoting", "DecisionTree_CART", "ANFIS_Sugeno"])
        d_obj = best_d if cm_sel == "Ensemble_SoftVoting" else dash_data["other_models_detail"][cm_sel]

        cm1, cm2 = st.columns([1.05, 1])
        with cm1:
            fig_cm = px.imshow(
                np.array(d_obj["confusion_matrix"]["matrix"]),
                x=d_obj["confusion_matrix"]["labels"],
                y=d_obj["confusion_matrix"]["labels"],
                text_auto=True,
                color_continuous_scale=[[0, "#ffffff"], [0.5, PRIMARY_CYAN], [1, PRIMARY_TEAL]],
                labels=dict(x="Prediksi", y="Aktual"),
            )
            style_pln_chart(fig_cm, f"Confusion Matrix — {cm_sel}", height=360)
            fig_cm.update_xaxes(tickfont=dict(family="JetBrains Mono", size=12))
            fig_cm.update_yaxes(tickfont=dict(family="JetBrains Mono", size=12))
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, use_container_width=True)
        with cm2:
            st.markdown('<div class="panel-header">Metrik Per Kelas</div>', unsafe_allow_html=True)
            df_pc = pd.DataFrame(d_obj["per_class_metrics"])
            df_pc.columns = ["Kelas", "Precision", "Recall", "F1-Score", "Support"]
            st.dataframe(df_pc, use_container_width=True, hide_index=True, height=315)

        err_list = dash_data.get("error_analysis", [])
        with st.expander(f"Sampel Salah Klasifikasi ({len(err_list)}/{audit['test_samples']})", expanded=False):
            if err_list:
                st.dataframe(pd.DataFrame(err_list), use_container_width=True, hide_index=True)
            else:
                st.success("0 kesalahan pada data uji.")

    with tab3:
        fi1, fi2 = st.columns(2)
        df_fi = pd.DataFrame(dash_data["feature_importance"]).head(10).iloc[::-1]
        with fi1:
            fig_fi = go.Figure(go.Bar(
                x=df_fi["rf_importance"],
                y=df_fi["feature"],
                orientation="h",
                marker_color=PRIMARY_TEAL,
                text=[f"{v:.3f}" for v in df_fi["rf_importance"]],
                textposition="outside",
                textfont=dict(size=12, family="Inter"),
            ))
            style_pln_chart(fig_fi, "Top 10 Feature Importance", height=340)
            fig_fi.update_yaxes(tickfont=dict(size=12, family="JetBrains Mono"))
            st.plotly_chart(fig_fi, use_container_width=True)
        with fi2:
            df_sh = pd.DataFrame(dash_data["feature_importance"]).sort_values("shap_mean_abs", ascending=False).head(10).iloc[::-1]
            fig_sh = go.Figure(go.Bar(
                x=df_sh["shap_mean_abs"],
                y=df_sh["feature"],
                orientation="h",
                marker_color=PRIMARY_CYAN,
                text=[f"{v:.3f}" for v in df_sh["shap_mean_abs"]],
                textposition="outside",
                textfont=dict(size=12, family="Inter"),
            ))
            style_pln_chart(fig_sh, "Top 10 Global SHAP", height=340)
            fig_sh.update_yaxes(tickfont=dict(size=12, family="JetBrains Mono"))
            st.plotly_chart(fig_sh, use_container_width=True)
