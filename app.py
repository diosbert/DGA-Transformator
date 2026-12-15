"""Entry point utama aplikasi web DGA Trafo Analyzer."""

import os
import html
from datetime import datetime, timezone, timedelta
import streamlit as st

from core.config import KELAS_TEGANGAN_CONFIG, ST_CSS_MAP
from core.inference import DGAInferenceEngine
from views.dashboard import render_dashboard
from views.duval_anfis import render_duval_anfis
from views.armada import render_armada
from views.metode import render_metode

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="DGA Trafo Analyzer | Analisis Minyak Transformator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_styles():
    """Memuat CSS kustom dari assets/styles.css."""
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "styles.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_sidebar(engine: DGAInferenceEngine):
    """Merender navigasi sidebar dan form input 7 gas DGA."""
    with st.sidebar:
        st.markdown("""
        <div class="app-brand">
            <div class="app-brand-icon">⚡</div>
            <div>
                <div class="app-brand-title">DGA Trafo Analyzer</div>
                <div class="app-brand-sub">Analisis Minyak Transformator</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="nav-section-label">Menu</div>', unsafe_allow_html=True)
        menu = st.radio(
            "Navigasi",
            ["Dashboard", "Duval & ANFIS", "Armada Trafo", "Tentang Metode"],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="nav-section-label">Data Uji Gas DGA</div>', unsafe_allow_html=True)

        presets = {
            "Contoh: NF — Normal": engine.get_preset_tuple("NF"),
            "Contoh: PD — Partial Discharge": engine.get_preset_tuple("PD"),
            "Contoh: D1 — Arcing Rendah": engine.get_preset_tuple("D1"),
            "Contoh: D2 — Arcing Tinggi": engine.get_preset_tuple("D2"),
            "Contoh: T1 — Thermal <300°C": engine.get_preset_tuple("T1"),
            "Contoh: T2 — Thermal 300–700°C": engine.get_preset_tuple("T2"),
            "Contoh: T3 — Thermal >700°C": engine.get_preset_tuple("T3"),
            "Kosongkan (Input Manual)": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        }
        pilihan_preset = st.selectbox("Muat Contoh Data", list(presets.keys()), index=0)
        g_def = presets[pilihan_preset]

        kelas_teg = st.selectbox("Kelas Tegangan", list(KELAS_TEGANGAN_CONFIG.keys()), index=2)

        with st.expander("Input 7 Gas Terlarut (ppm)", expanded=True):
            c1, c2 = st.columns(2)
            h2   = c1.number_input("H₂ (ppm)",   min_value=0.0, value=float(g_def[0]), step=5.0,  key=f"h2_{pilihan_preset}")
            ch4  = c2.number_input("CH₄ (ppm)",  min_value=0.0, value=float(g_def[1]), step=5.0,  key=f"ch4_{pilihan_preset}")
            c2h6 = c1.number_input("C₂H₆ (ppm)", min_value=0.0, value=float(g_def[2]), step=2.0,  key=f"c2h6_{pilihan_preset}")
            c2h4 = c2.number_input("C₂H₄ (ppm)", min_value=0.0, value=float(g_def[3]), step=5.0,  key=f"c2h4_{pilihan_preset}")
            c2h2 = c1.number_input("C₂H₂ (ppm)", min_value=0.0, value=float(g_def[4]), step=1.0,  key=f"c2h2_{pilihan_preset}")
            co   = c2.number_input("CO (ppm)",   min_value=0.0, value=float(g_def[5]), step=10.0, key=f"co_{pilihan_preset}")
            co2  = st.number_input("CO₂ (ppm)",  min_value=0.0, value=float(g_def[6]), step=50.0, key=f"co2_{pilihan_preset}")

        with st.expander("Identitas Unit (Opsional)", expanded=False):
            unit_id   = st.text_input("ID Transformator", value="TRAFO-01")
            lokasi    = st.text_input("Lokasi / Gardu", value="Gardu Induk")
            kapasitas = st.text_input("Kapasitas", value="60 MVA")

    gas_inputs = {"H2": h2, "CH4": ch4, "C2H6": c2h6, "C2H4": c2h4, "C2H2": c2h2, "CO": co, "CO2": co2}
    unit_meta  = {"unit_id": unit_id, "lokasi": lokasi, "kapasitas": kapasitas}
    return menu, gas_inputs, kelas_teg, unit_meta


def render_topbar(menu: str, result: dict, now_wib: str):
    """Merender header kontekstual sesuai halaman aktif."""
    if menu in ["Dashboard", "Duval & ANFIS"]:
        sub_parts = [p.strip() for p in [result["unit_id"], result["lokasi"], result["kapasitas"]] if p.strip()]
        sub_text = html.escape(" • ".join(sub_parts) if sub_parts else "Analisis Sampel Tunggal")
        status_css = "st-standby" if result["is_empty_input"] else ST_CSS_MAP[result["status_unit"]]
        st.markdown(f"""
        <div class="topbar">
            <div>
                <div class="page-title">{menu}</div>
                <p class="page-sub">{sub_text}</p>
            </div>
            <div class="top-pills">
                <span class="pill-time">WAKTU UJI • {now_wib}</span>
                <span class="pill-neutral">⚡ {html.escape(result['kelas_teg'])}</span>
                <span class="pill-status {status_css}">● {result['status_unit']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    elif menu == "Armada Trafo":
        st.markdown(f"""
        <div class="topbar">
            <div>
                <div class="page-title">Armada Trafo</div>
                <p class="page-sub">Analisis massal multi-transformator berbasis unggahan CSV atau data sampel</p>
            </div>
            <div class="top-pills">
                <span class="pill-time">WAKTU ANALISIS • {now_wib}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="topbar">
            <div>
                <div class="page-title">Tentang Metode</div>
                <p class="page-sub">Ringkasan standar diagnostik <span class="code-tag">IEC 60599</span> &amp; <span class="code-tag">IEEE C57.104</span> serta evaluasi performa model AI</p>
            </div>
        </div>
        """, unsafe_allow_html=True)


def main():
    load_styles()
    engine = DGAInferenceEngine.from_cached_assets()
    menu, gas_inputs, kelas_teg, unit_meta = render_sidebar(engine)
    now_wib = datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y %H:%M WIB")
    result = engine.analyze_single(gas_inputs, kelas_teg, unit_meta)

    render_topbar(menu, result, now_wib)

    if menu == "Dashboard":
        render_dashboard(result, engine, now_wib)
    elif menu == "Duval & ANFIS":
        render_duval_anfis(result)
    elif menu == "Armada Trafo":
        render_armada(engine)
    else:
        render_metode(engine)



if __name__ == "__main__":
    main()
