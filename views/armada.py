"""Halaman 3: Analisis massal Armada Trafo."""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from core.config import (
    CONTOH_ARMADA,
    GAS5,
    GAS7,
    KELAS_TEGANGAN_CONFIG,
    PRIMARY_TEAL,
)
from core.visuals import (
    apply_status_style,
    style_pln_chart,
)


def render_armada(engine):
    """Merender halaman Armada Trafo (batch prediction & ekspor CSV)."""
    sumber = st.radio(
        "Sumber Data",
        ["5 Contoh Unit Trafo", "121 Sampel Uji", "Upload CSV"],
        horizontal=True,
        label_visibility="collapsed",
    )
    df_up = None

    if sumber == "5 Contoh Unit Trafo":
        df_up = pd.DataFrame([
            {
                "ID_Trafo": m["ID_Trafo"],
                "Lokasi": m["Lokasi"],
                "Kelas_Tegangan": m["Kelas_Tegangan"],
                **dict(zip(GAS7, engine.get_preset_tuple(m["preset"]))),
            }
            for m in CONTOH_ARMADA
        ])
    elif sumber == "121 Sampel Uji":
        df_prev = pd.DataFrame(engine.dash_data.get("test_fleet_preview", []))
        if not df_prev.empty:
            rng = np.random.default_rng(42)
            df_prev = df_prev.rename(columns={"transformer": "ID_Trafo"})
            df_prev.insert(
                1,
                "Kelas_Tegangan",
                rng.choice(list(KELAS_TEGANGAN_CONFIG.keys()), size=len(df_prev), p=[0.10, 0.15, 0.35, 0.25, 0.15]),
            )
            df_up = df_prev
    else:
        up = st.file_uploader(
            "Upload file CSV (kolom wajib: H2, CH4, C2H6, C2H4, C2H2; opsional: CO, CO2, ID_Trafo, Kelas_Tegangan)",
            type=["csv"],
        )
        if up is not None:
            df_up = pd.read_csv(up)

    if df_up is None:
        return

    df_up.columns = df_up.columns.str.strip()
    if not all(k in df_up.columns for k in GAS5):
        st.error("Kolom wajib CSV: H2, CH4, C2H6, C2H4, C2H2.")
        return

    df_w = engine.analyze_fleet(df_up)

    opsi_t = sorted(df_w["Kelas_Tegangan"].dropna().unique().tolist())
    sel_t = st.multiselect("Filter Kelas Tegangan", opsi_t, default=opsi_t)
    df_f = df_w[df_w["Kelas_Tegangan"].isin(sel_t)].copy()

    if df_f.empty:
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.markdown(f'<div class="mini-card" style="border-top-color:{PRIMARY_TEAL};"><div class="mini-label">Total Unit</div><div class="mini-val">{len(df_f)}</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="mini-card" style="border-top-color:#16a34a;"><div class="mini-label mono-code">NORMAL</div><div class="mini-val" style="color:#15803d;">{int((df_f["Status"]=="NORMAL").sum())}</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="mini-card" style="border-top-color:#eab308;"><div class="mini-label mono-code">WASPADA</div><div class="mini-val" style="color:#a16207;">{int((df_f["Status"]=="WASPADA").sum())}</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="mini-card" style="border-top-color:#f97316;"><div class="mini-label mono-code">GANGGUAN</div><div class="mini-val" style="color:#c2410c;">{int((df_f["Status"]=="GANGGUAN").sum())}</div></div>', unsafe_allow_html=True)
    m5.markdown(f'<div class="mini-card" style="border-top-color:#dc2626;"><div class="mini-label mono-code">KRITIS</div><div class="mini-val" style="color:#b91c1c;">{int((df_f["Status"]=="KRITIS").sum())}</div></div>', unsafe_allow_html=True)

    st.write("")
    ch1, ch2 = st.columns(2)
    with ch1:
        grp = df_f.groupby(["Kelas_Tegangan", "Status"]).size().reset_index(name="Jumlah")
        fig_t = px.bar(
            grp,
            x="Kelas_Tegangan",
            y="Jumlah",
            color="Status",
            barmode="group",
            text_auto=True,
            category_orders={"Status": ["NORMAL", "WASPADA", "GANGGUAN", "KRITIS"]},
            color_discrete_map={"NORMAL": "#16a34a", "WASPADA": "#eab308", "GANGGUAN": "#f97316", "KRITIS": "#dc2626"},
        )
        style_pln_chart(fig_t, "Status Kondisi per Kelas Tegangan", height=315)
        fig_t.update_layout(legend=dict(font=dict(family="JetBrains Mono", size=11)))
        st.plotly_chart(fig_t, use_container_width=True)
    with ch2:
        vc = df_f["Prediksi"].value_counts().reset_index()
        vc.columns = ["Kelas", "Jumlah"]
        fig_d = px.bar(vc, x="Kelas", y="Jumlah", text_auto=True, color_discrete_sequence=[PRIMARY_TEAL])
        style_pln_chart(fig_d, "Distribusi Jenis Gangguan", height=315)
        fig_d.update_xaxes(tickfont=dict(size=13, family="JetBrains Mono"))
        st.plotly_chart(fig_d, use_container_width=True)

    df_s = df_f.sort_values(["Risiko", "Fuzzy"], ascending=False)
    cols = [
        c for c in ["ID_Trafo", "Lokasi", "Kelas_Tegangan", "Status", "Prediksi", "Keyakinan (%)", "Risiko", "Prioritas", "TDCG"]
        if c in df_s.columns
    ]
    st.dataframe(apply_status_style(df_s[cols], "Status"), use_container_width=True, hide_index=True, height=320)
    st.download_button(
        "Unduh Laporan Armada (CSV)",
        data=df_s[cols].to_csv(index=False).encode("utf-8"),
        file_name="laporan_armada_dga.csv",
        mime="text/csv",
    )
