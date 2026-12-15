"""Halaman 1: Dashboard Utama analisis transformator tunggal."""

import html
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from core.config import (
    ACCENT_GOLD,
    GAS7,
    PRIMARY_CYAN,
    PRIMARY_TEAL,
    STATUS_COLOR,
)
from core.visuals import (
    render_consensus_table_html,
    render_ieee_table_html,
    style_pln_chart,
)


def render_dashboard(result: dict, engine, now_wib: str):
    """Merender halaman Dashboard Utama."""
    gas = result["gas"]

    if result["is_empty_input"]:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class="hero-card" style="border-left: 6px solid {PRIMARY_CYAN};">
                <div class="hero-pill"><span style="color:{ACCENT_GOLD};">●</span> MENUNGGU INPUT</div>
                <div class="hero-main">BELUM ADA DATA GAS</div>
                <div class="hero-action">{html.escape(result['cat_info']['action'])}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="white-card" style="border-top: 4px solid {PRIMARY_CYAN};">
                <div class="card-kicker">Total TDCG (6 Gas)</div>
                <div class="card-big-num">0.0 <span class="card-unit">ppm</span></div>
                <div class="card-meta">C₂H₂: <span class="num-inter"><b>0.0</b> ppm</span> &nbsp;•&nbsp; CO: <span class="num-inter"><b>0</b> ppm</span></div>
                <div class="micro-bar-bg"><div class="micro-bar-fill" style="width:0%; background:{PRIMARY_CYAN};"></div></div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="white-card" style="border-top: 4px solid {PRIMARY_TEAL};">
                <div class="card-kicker">Indeks Risiko Aset</div>
                <div class="card-big-num">0.0 <span class="card-unit">/ 100</span></div>
                <div class="card-meta">Menunggu data uji &nbsp;•&nbsp; Bobot <span class="num-inter"><b>{result['bobot_teg']:.2f}x</b></span></div>
                <div class="micro-bar-bg"><div class="micro-bar-fill" style="width:0%; background:{PRIMARY_TEAL};"></div></div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="empty-state-box">
            <div class="empty-state-title">Siap Menganalisis Sampel Minyak Transformator</div>
            <div class="empty-state-sub">
                Isi minimal satu konsentrasi gas terlarut (<span class="mono-code">H₂, CH₄, C₂H₆, C₂H₄, C₂H₂, CO, CO₂</span>) pada panel
                <b>Input 7 Gas Terlarut (ppm)</b> di sebelah kiri, atau pilih skenario pada menu <b>Muat Contoh Data</b>
                untuk menampilkan grafik probabilitas, konsensus model, dan ambang batas <span class="code-tag">IEEE C57.104</span>.
            </div>
        </div>
        """, unsafe_allow_html=True)
        _render_guide_expander()
        return

    u_col = result["u_col"]
    cat_info = result["cat_info"]
    tdcg_val = result["tdcg_val"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="hero-card" style="border-left: 6px solid {u_col['hex']};">
            <div class="hero-pill"><span style="color:{u_col['hex']};">●</span> {result['status_unit']} • {result['conf_ens']:.1f}%</div>
            <div class="hero-main">{html.escape(result['pred_ens'])} — {html.escape(cat_info['group'].upper())}</div>
            <div class="hero-action">{html.escape(cat_info['action'])}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        tdcg_pct = min(100, int(tdcg_val / 46.3))
        st.markdown(f"""
        <div class="white-card" style="border-top: 4px solid {PRIMARY_CYAN};">
            <div class="card-kicker">Total TDCG (6 Gas)</div>
            <div class="card-big-num">{tdcg_val:,.1f} <span class="card-unit">ppm</span></div>
            <div class="card-meta">C₂H₂: <span class="num-inter"><b>{gas['C2H2']:.1f}</b> ppm</span> &nbsp;•&nbsp; CO: <span class="num-inter"><b>{gas['CO']:.0f}</b> ppm</span></div>
            <div class="micro-bar-bg"><div class="micro-bar-fill" style="width:{max(6, tdcg_pct)}%; background:{PRIMARY_CYAN};"></div></div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="white-card" style="border-top: 4px solid {PRIMARY_TEAL};">
            <div class="card-kicker">Indeks Risiko Aset</div>
            <div class="card-big-num">{result['skor_risiko']:.1f} <span class="card-unit">/ 100</span></div>
            <div class="card-meta">{html.escape(result['prioritas'])} &nbsp;•&nbsp; Bobot <span class="num-inter"><b>{result['bobot_teg']:.2f}x</b></span></div>
            <div class="micro-bar-bg"><div class="micro-bar-fill" style="width:{max(6, int(result['skor_risiko']))}%; background:{PRIMARY_TEAL};"></div></div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    mode_chart = st.radio(
        "Tampilan Grafik",
        ["Probabilitas AI", "Profil 7 Gas (ppm)"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if mode_chart == "Probabilitas AI":
        df_p = pd.DataFrame({"Kelas": result["ens_classes"], "Prob": result["proba_ens"] * 100.0})
        colors_p = [u_col["hex"] if c == result["pred_ens"] else PRIMARY_CYAN for c in df_p["Kelas"]]
        fig_main = go.Figure(go.Bar(
            x=df_p["Kelas"],
            y=df_p["Prob"],
            marker_color=colors_p,
            text=[f"{v:.1f}%" for v in df_p["Prob"]],
            textposition="outside",
            textfont=dict(size=13, family="Inter"),
        ))
        style_pln_chart(fig_main, "Probabilitas Prediksi AI (%)", height=345)
        fig_main.update_xaxes(tickfont=dict(size=13, family="JetBrains Mono"))
        fig_main.update_yaxes(range=[0, 116])
    else:
        vals_g = [gas[g] for g in GAS7]
        bar_cols_g = []
        for g_name, g_v in zip(GAS7, vals_g):
            if g_name in engine.ieee_limits:
                lim = engine.ieee_limits[g_name]
                sk = (
                    "NORMAL" if g_v <= lim["cond1"]
                    else ("WASPADA" if g_v <= lim["cond2"] else ("GANGGUAN" if g_v <= lim["cond3"] else "KRITIS"))
                )
                bar_cols_g.append(STATUS_COLOR[sk]["hex"])
            else:
                bar_cols_g.append(PRIMARY_CYAN)
        fig_main = go.Figure(go.Bar(
            x=GAS7,
            y=vals_g,
            marker_color=bar_cols_g,
            text=[f"{v:.1f}" for v in vals_g],
            textposition="outside",
            textfont=dict(size=13, family="Inter"),
        ))
        style_pln_chart(fig_main, "Konsentrasi 7 Gas Terlarut (ppm)", height=345)
    st.plotly_chart(fig_main, use_container_width=True)

    b1, b2 = st.columns([1, 1.5])
    with b1:
        st.markdown('<div class="panel-header">Konsensus Model <span class="code-tag">IEC 60599</span></div>', unsafe_allow_html=True)
        cons_rows = [
            {"Metode": "Ensemble SoftVoting", "Hasil": result["pred_ens"], "Skor": f"{result['conf_ens']:.1f}%"},
            {"Metode": "Decision Tree CART",  "Hasil": result["pred_cart"], "Skor": f"{np.max(result['proba_cart'])*100:.1f}%"},
            {"Metode": "ANFIS Sugeno",        "Hasil": result["pred_anfis"], "Skor": f"{np.max(result['proba_anfis'])*100:.1f}%"},
            {"Metode": "Fuzzy Sugeno",        "Hasil": result["pred_sugeno"], "Skor": f"μ={result['sugeno_scores'][result['pred_sugeno']]:.2f}"},
            {"Metode": "Duval 1 / IEC Ratio", "Hasil": f"{result['pred_duval']} / {result['pred_iec']}", "Skor": "Baseline"},
        ]
        st.markdown(render_consensus_table_html(cons_rows), unsafe_allow_html=True)

    with b2:
        st.markdown('<div class="panel-header">Ambang Batas Gas <span class="code-tag">IEEE C57.104</span></div>', unsafe_allow_html=True)
        st.markdown(render_ieee_table_html(gas, engine.ieee_limits), unsafe_allow_html=True)

    df_export_single = pd.DataFrame([{
        "Waktu_Uji_WIB": now_wib,
        "ID_Trafo": result["unit_id"],
        "Lokasi": result["lokasi"],
        "Kapasitas": result["kapasitas"],
        "Kelas_Tegangan": result["kelas_teg"],
        "Status_Unit": result["status_unit"],
        "Diagnosis_AI": f"{result['pred_ens']} - {cat_info['group']}",
        "Keyakinan_AI_%": round(result["conf_ens"], 1),
        "TDCG_ppm": tdcg_val,
        "Indeks_Risiko": result["skor_risiko"],
        "Prioritas": result["prioritas"],
        "H2_ppm": gas["H2"], "CH4_ppm": gas["CH4"], "C2H6_ppm": gas["C2H6"],
        "C2H4_ppm": gas["C2H4"], "C2H2_ppm": gas["C2H2"], "CO_ppm": gas["CO"], "CO2_ppm": gas["CO2"],
        "Duval_1": result["pred_duval"], "IEC_60599": result["pred_iec"],
        "Rekomendasi": cat_info["action"],
    }])
    safe_uid = result["unit_id"].strip().replace(" ", "_") or "trafo"
    st.download_button(
        "Unduh Ringkasan Analisis (CSV)",
        data=df_export_single.to_csv(index=False).encode("utf-8"),
        file_name=f"hasil_dga_{safe_uid}.csv",
        mime="text/csv",
    )

    _render_guide_expander()


def _render_guide_expander():
    """Merender expander tertutup Panduan Membaca Hasil & Kode Gangguan di bawah Dashboard."""
    with st.expander("Panduan Membaca Hasil & Kode Gangguan", expanded=False):
        st.markdown("""
        <div class="guide-section-title">Kamus Kode Gangguan <span class="code-tag">IEC 60599</span></div>
        <div class="guide-grid">
            <div class="guide-item">
                <div class="guide-item-head"><span class="guide-code">NF</span><span class="guide-gas">Normal</span></div>
                <div class="guide-title">Normal / Tidak Ada Gangguan</div>
                <div class="guide-desc">Konsentrasi gas berada dalam batas operasi normal; tidak terdeteksi indikasi penuaan abnormal atau gangguan aktif.</div>
            </div>
            <div class="guide-item">
                <div class="guide-item-head"><span class="guide-code">PD</span><span class="guide-gas">Dominan: H₂</span></div>
                <div class="guide-title">Partial Discharge (Peluhan Sebagian)</div>
                <div class="guide-desc">Peluhan korona energi rendah pada rongga udara atau celah isolasi kertas-minyak akibat kelembapan atau gelembung gas.</div>
            </div>
            <div class="guide-item">
                <div class="guide-item-head"><span class="guide-code">D1</span><span class="guide-gas">Dominan: H₂, C₂H₂</span></div>
                <div class="guide-title">Low-Energy Discharge (Arcing Rendah)</div>
                <div class="guide-desc">Percikan api (sparking) energi rendah pada kontak sakelar tap, sambungan longgar, atau peluhan permukaan.</div>
            </div>
            <div class="guide-item">
                <div class="guide-item-head"><span class="guide-code">D2</span><span class="guide-gas">Dominan: C₂H₂, H₂</span></div>
                <div class="guide-title">High-Energy Discharge (Arcing Tinggi)</div>
                <div class="guide-desc">Busur api energi tinggi atau hubung singkat antar-belitan/inti yang berisiko merusak isolasi secara cepat.</div>
            </div>
            <div class="guide-item">
                <div class="guide-item-head"><span class="guide-code">T1</span><span class="guide-gas">Dominan: CH₄, C₂H₆</span></div>
                <div class="guide-title">Thermal Fault &lt; 300°C</div>
                <div class="guide-desc">Pemanasan berlebih suhu rendah, umumnya akibat beban berlebih atau sirkulasi pendinginan minyak kurang optimal.</div>
            </div>
            <div class="guide-item">
                <div class="guide-item-head"><span class="guide-code">T2</span><span class="guide-gas">Dominan: C₂H₄, CH₄</span></div>
                <div class="guide-title">Thermal Fault 300–700°C</div>
                <div class="guide-desc">Pemanasan suhu menengah pada sambungan konduktor, kontak tap changer, atau titik panas (hot-spot) lokal.</div>
            </div>
            <div class="guide-item">
                <div class="guide-item-head"><span class="guide-code">T3</span><span class="guide-gas">Dominan: C₂H₄</span></div>
                <div class="guide-title">Thermal Fault &gt; 700°C</div>
                <div class="guide-desc">Pemanasan ekstrem suhu tinggi pada inti besi, arus sirkulasi tangki, atau kerusakan parah sambungan konduktor.</div>
            </div>
        </div>

        <div class="guide-section-title">Arti 4 Status Kondisi <span class="code-tag">IEEE C57.104</span></div>
        <div class="guide-status-grid">
            <div class="guide-status-card" style="border-top:3px solid #16a34a;">
                <span class="table-status-badge st-normal">🟢 NORMAL</span>
                <div class="guide-desc" style="margin-top:6px;">Unit beroperasi aman. Lanjutkan jadwal sampling DGA rutin sesuai kelas tegangan.</div>
            </div>
            <div class="guide-status-card" style="border-top:3px solid #eab308;">
                <span class="table-status-badge st-waspada">🟡 WASPADA</span>
                <div class="guide-desc" style="margin-top:6px;">Mulai ada kenaikan gas atau indikasi termal ringan (<span class="mono-code">T1</span>). Perpendek interval uji untuk pantau tren.</div>
            </div>
            <div class="guide-status-card" style="border-top:3px solid #f97316;">
                <span class="table-status-badge st-gangguan">🟠 GANGGUAN</span>
                <div class="guide-desc" style="margin-top:6px;">Terdeteksi indikasi gangguan aktif (<span class="mono-code">PD, D1, T2</span>) atau akumulasi gas tinggi. Jadwalkan inspeksi &amp; uji ulang cepat.</div>
            </div>
            <div class="guide-status-card" style="border-top:3px solid #dc2626;">
                <span class="table-status-badge st-kritis">🔴 KRITIS</span>
                <div class="guide-desc" style="margin-top:6px;">Risiko kegagalan tinggi (<span class="mono-code">D2, T3</span> atau batas kritis terlampaui). Prioritaskan evaluasi pemadaman &amp; inspeksi internal.</div>
            </div>
        </div>

        <div class="guide-note">
            <b>Mengapa Status Unit bisa berbeda dari Total TDCG?</b>
            <b>Total TDCG</b> hanya mengukur <i>jumlah akumulasi</i> 6 gas mudah terbakar (<span class="mono-code">H₂, CH₄, C₂H₆, C₂H₄, C₂H₂, CO</span>),
            sedangkan <b>Diagnosis AI</b> membaca <i>pola rasio antar-gas</i>. Kemunculan asetilena (<span class="mono-code">C₂H₂</span>) meski masih beberapa ppm
            sudah menandakan busur api, sehingga status akhir unit selalu mengikuti kondisi terburuk agar potensi gangguan dini tidak terlewat.
        </div>

        <div class="guide-section-title">Ringkasan Parameter Dashboard</div>
        <div class="guide-grid" style="margin-bottom:4px;">
            <div class="guide-item">
                <div class="guide-title">Total TDCG (6 Gas)</div>
                <div class="guide-desc">Akumulasi total gas mudah terbakar dalam satuan <span class="mono-code">ppm</span> (tidak termasuk <span class="mono-code">CO₂</span>) untuk menilai volume degradasi minyak secara keseluruhan.</div>
            </div>
            <div class="guide-item">
                <div class="guide-title">Indeks Risiko Aset (0–100)</div>
                <div class="guide-desc">Skor keparahan gabungan (<span class="mono-code">TDCG</span> &amp; <span class="mono-code">C₂H₂</span>) yang dikalikan bobot kekritisan kelas tegangan (<span class="num-inter">0.85x–1.25x</span>) guna menyusun prioritas pemeliharaan.</div>
            </div>
            <div class="guide-item">
                <div class="guide-title">Konsensus Model</div>
                <div class="guide-desc">Pembanding hasil antara model utama (<b>Ensemble SoftVoting</b>) dengan <b>CART</b>, <b>ANFIS</b>, <b>Fuzzy Sugeno</b>, serta metode standar <b>Duval 1 / IEC 60599</b>.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
