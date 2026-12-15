"""Komponen visualisasi Plotly dan generator tabel HTML presisi 3 font."""

import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import skfuzzy as fuzz

from core.config import (
    ACCENT_GOLD,
    BORDER_GRAY,
    PRIMARY_CYAN,
    PRIMARY_TEAL,
    STATUS_COLOR,
)


def render_consensus_table_html(rows: list) -> str:
    """Render tabel Konsensus Model dalam HTML agar Roboto, Inter (tabular-nums), dan JetBrains Mono tampil presisi."""
    body_html = []
    for r in rows:
        metode = html.escape(str(r["Metode"]))
        hasil  = html.escape(str(r["Hasil"]))
        skor   = html.escape(str(r["Skor"]))
        body_html.append(
            f"<tr>"
            f"<td class='cell-label'>{metode}</td>"
            f"<td class='cell-code'>{hasil}</td>"
            f"<td class='cell-num'>{skor}</td>"
            f"</tr>"
        )
    return (
        "<div class='dga-table-wrap'>"
        "<table class='dga-table'>"
        "<thead><tr>"
        "<th>Metode</th>"
        "<th>Hasil</th>"
        "<th class='col-num'>Skor</th>"
        "</tr></thead>"
        f"<tbody>{''.join(body_html)}</tbody>"
        "</table></div>"
    )


def render_ieee_table_html(gas_vals: dict, ieee_limits: dict) -> str:
    """Render tabel Ambang Batas IEEE C57.104 dalam HTML dengan Inter tabular-nums dan badge JetBrains Mono."""
    body_html = []
    for g in ["H2", "CH4", "C2H6", "C2H4", "C2H2", "CO", "TDCG"]:
        lim, v = ieee_limits[g], float(gas_vals[g])
        if v <= lim["cond1"]:
            st_key = "NORMAL"
        elif v <= lim["cond2"]:
            st_key = "WASPADA"
        elif v <= lim["cond3"]:
            st_key = "GANGGUAN"
        else:
            st_key = "KRITIS"
        c = STATUS_COLOR[st_key]
        badge_html = (
            f"<span class='table-status-badge' "
            f"style='background:{c['bg']}; color:{c['text']}; border:1px solid {c['hex']};'>"
            f"{c['badge']}</span>"
        )
        body_html.append(
            f"<tr>"
            f"<td class='cell-code'>{g}</td>"
            f"<td class='cell-num'>{v:,.1f}</td>"
            f"<td class='cell-lim'>≤ {lim['cond1']}</td>"
            f"<td class='cell-lim'>≤ {lim['cond2']}</td>"
            f"<td class='cell-lim'>≤ {lim['cond3']}</td>"
            f"<td>{badge_html}</td>"
            f"</tr>"
        )
    return (
        "<div class='dga-table-wrap'>"
        "<table class='dga-table'>"
        "<thead><tr>"
        "<th>Gas</th>"
        "<th class='col-num'>Nilai (ppm)</th>"
        "<th class='col-num'>Normal</th>"
        "<th class='col-num'>Waspada</th>"
        "<th class='col-num'>Gangguan</th>"
        "<th>Status</th>"
        "</tr></thead>"
        f"<tbody>{''.join(body_html)}</tbody>"
        "</table></div>"
    )


def style_status_cell(val) -> str:
    s = str(val).upper()
    if "KRITIS" in s:
        c = STATUS_COLOR["KRITIS"]
    elif "GANGGUAN" in s:
        c = STATUS_COLOR["GANGGUAN"]
    elif "WASPADA" in s:
        c = STATUS_COLOR["WASPADA"]
    elif "NORMAL" in s:
        c = STATUS_COLOR["NORMAL"]
    else:
        return ""
    return (
        f"background-color: {c['bg']}; color: {c['text']}; "
        f"font-weight: 700; font-family: 'JetBrains Mono', monospace;"
    )


def apply_status_style(df: pd.DataFrame, col_name: str = "Status"):
    styler = df.style.set_properties(**{
        "font-family": "Inter, sans-serif",
        "font-variant-numeric": "tabular-nums",
    })
    if hasattr(styler, "map"):
        return styler.map(style_status_cell, subset=[col_name])
    return styler.applymap(style_status_cell, subset=[col_name])


def style_pln_chart(fig, title: str = "", height: int = 340):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=PRIMARY_TEAL, family="Roboto"), x=0.01),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color=PRIMARY_TEAL, family="Inter", size=13),
        height=height,
        margin=dict(l=36, r=24, t=50, b=36),
        xaxis=dict(gridcolor="#edf5f7", zerolinecolor=BORDER_GRAY, tickfont=dict(size=13, family="Inter")),
        yaxis=dict(gridcolor="#edf5f7", zerolinecolor=BORDER_GRAY, tickfont=dict(size=12, family="Inter")),
    )
    return fig


def plot_duval_pln(p_ch4: float, p_c2h4: float, p_c2h2: float):
    zonas = {
        "PD": ([(98, 2, 0), (100, 0, 0), (98, 0, 2)], "rgba(249, 115, 22, 0.45)"),
        "T1": ([(98, 2, 0), (80, 20, 0), (76, 20, 4), (96, 0, 4), (98, 0, 2)], "rgba(234, 179, 8, 0.40)"),
        "T2": ([(80, 20, 0), (50, 50, 0), (46, 50, 4), (76, 20, 4)], "rgba(249, 115, 22, 0.42)"),
        "T3": ([(50, 50, 0), (0, 100, 0), (0, 85, 15), (35, 50, 15)], "rgba(220, 38, 38, 0.42)"),
        "D1": ([(87, 0, 13), (64, 23, 13), (0, 23, 77), (0, 0, 100)], "rgba(20, 162, 186, 0.38)"),
        "D2": ([(64, 23, 13), (47, 40, 13), (31, 40, 29), (0, 71, 29), (0, 23, 77)], "rgba(220, 38, 38, 0.55)"),
        "DT": ([(96, 0, 4), (46, 50, 4), (35, 50, 15), (0, 85, 15), (0, 71, 29), (31, 40, 29), (47, 40, 13), (87, 0, 13)], "rgba(217, 217, 217, 0.55)"),
    }
    fig = go.Figure()
    for nama, (pts, warna) in zonas.items():
        pts_c = pts + [pts[0]]
        fig.add_trace(go.Scatterternary(
            a=[p[0] for p in pts_c], b=[p[1] for p in pts_c], c=[p[2] for p in pts_c],
            mode="lines", fill="toself", fillcolor=warna,
            line=dict(color=PRIMARY_TEAL, width=1.1), name=nama,
        ))
    if (p_ch4 + p_c2h4 + p_c2h2) > 0:
        fig.add_trace(go.Scatterternary(
            a=[p_ch4], b=[p_c2h4], c=[p_c2h2], mode="markers",
            marker=dict(size=14, color=ACCENT_GOLD, symbol="diamond", line=dict(width=2.2, color=PRIMARY_TEAL)),
            name="Sampel",
        ))
    fig.update_layout(
        paper_bgcolor="#ffffff",
        font=dict(color=PRIMARY_TEAL, family="Inter", size=13),
        ternary=dict(
            sum=100,
            bgcolor="#f8fcfd",
            aaxis=dict(title="% CH4", min=0, linewidth=1.6, linecolor=PRIMARY_TEAL, gridcolor="#dcebef", tickfont=dict(family="Inter")),
            baxis=dict(title="% C2H4", min=0, linewidth=1.6, linecolor=PRIMARY_TEAL, gridcolor="#dcebef", tickfont=dict(family="Inter")),
            caxis=dict(title="% C2H2", min=0, linewidth=1.6, linecolor=PRIMARY_TEAL, gridcolor="#dcebef", tickfont=dict(family="Inter")),
        ),
        height=420,
        margin=dict(l=30, r=30, t=48, b=24),
        title=dict(text="DUVAL TRIANGLE 1 (IEC 60599)", font=dict(size=15, color=PRIMARY_TEAL, family="JetBrains Mono")),
        legend=dict(
            bgcolor="rgba(255,255,255,0.90)",
            bordercolor=BORDER_GRAY,
            borderwidth=1,
            font=dict(family="JetBrains Mono", size=12),
        ),
    )
    return fig


def plot_fuzzy_mf_4level(tdcg_val: float, c2h2_val: float):
    x_t = np.arange(0, 5501, 20)
    fig_t = go.Figure()
    fig_t.add_trace(go.Scatter(x=x_t, y=fuzz.trapmf(x_t, [0, 0, 500, 900]),         name="Normal",   line=dict(color="#16a34a", width=2.2), fill="tozeroy", fillcolor="rgba(22,163,74,0.12)"))
    fig_t.add_trace(go.Scatter(x=x_t, y=fuzz.trimf(x_t,  [600, 1350, 2200]),       name="Waspada",  line=dict(color="#eab308", width=2.2), fill="tozeroy", fillcolor="rgba(234,179,8,0.14)"))
    fig_t.add_trace(go.Scatter(x=x_t, y=fuzz.trimf(x_t,  [1700, 3200, 4700]),      name="Gangguan", line=dict(color="#f97316", width=2.2), fill="tozeroy", fillcolor="rgba(249,115,22,0.14)"))
    fig_t.add_trace(go.Scatter(x=x_t, y=fuzz.trapmf(x_t, [4000, 4700, 5500, 5500]), name="Kritis",   line=dict(color="#dc2626", width=2.2), fill="tozeroy", fillcolor="rgba(220,38,38,0.12)"))
    fig_t.add_vline(
        x=float(np.clip(tdcg_val, 0, 5500)),
        line_width=2.2,
        line_dash="dash",
        line_color=PRIMARY_TEAL,
        annotation_text=f"{tdcg_val:.0f} ppm",
        annotation_font=dict(color=PRIMARY_TEAL, family="Inter"),
    )
    style_pln_chart(fig_t, "Kurva Fuzzy 4 Kondisi: TDCG (ppm)", height=280)
    fig_t.update_yaxes(range=[0, 1.12])

    x_c = np.arange(0, 101, 1)
    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=x_c, y=fuzz.trapmf(x_c, [0, 0, 1, 3.5]),      name="Normal",   line=dict(color="#16a34a", width=2.2), fill="tozeroy", fillcolor="rgba(22,163,74,0.12)"))
    fig_c.add_trace(go.Scatter(x=x_c, y=fuzz.trimf(x_c,  [1.5, 6, 12]),        name="Waspada",  line=dict(color="#eab308", width=2.2), fill="tozeroy", fillcolor="rgba(234,179,8,0.14)"))
    fig_c.add_trace(go.Scatter(x=x_c, y=fuzz.trimf(x_c,  [9, 22, 38]),         name="Gangguan", line=dict(color="#f97316", width=2.2), fill="tozeroy", fillcolor="rgba(249,115,22,0.14)"))
    fig_c.add_trace(go.Scatter(x=x_c, y=fuzz.trapmf(x_c, [30, 40, 100, 100]),  name="Kritis",   line=dict(color="#dc2626", width=2.2), fill="tozeroy", fillcolor="rgba(220,38,38,0.12)"))
    fig_c.add_vline(
        x=float(np.clip(c2h2_val, 0, 100)),
        line_width=2.2,
        line_dash="dash",
        line_color=PRIMARY_TEAL,
        annotation_text=f"{c2h2_val:.1f} ppm",
        annotation_font=dict(color=PRIMARY_TEAL, family="Inter"),
    )
    style_pln_chart(fig_c, "Kurva Fuzzy 4 Kondisi: C₂H₂ (ppm)", height=280)
    fig_c.update_yaxes(range=[0, 1.12])
    return fig_t, fig_c
