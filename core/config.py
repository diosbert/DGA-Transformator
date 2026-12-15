"""Konfigurasi konstanta warna, status kondisi, kelas tegangan, dan contoh armada."""

PRIMARY_TEAL = "#125d72"
PRIMARY_CYAN = "#14a2ba"
SURFACE_ICE  = "#e7f6f9"
ACCENT_GOLD  = "#efe62f"
BORDER_GRAY  = "#d9e4e8"

STATUS_COLOR = {
    "NORMAL":   {"hex": "#16a34a", "bg": "#dcfce7", "text": "#15803d", "badge": "🟢 NORMAL"},
    "WASPADA":  {"hex": "#eab308", "bg": "#fef9c3", "text": "#a16207", "badge": "🟡 WASPADA"},
    "GANGGUAN": {"hex": "#f97316", "bg": "#ffedd5", "text": "#c2410c", "badge": "🟠 GANGGUAN"},
    "KRITIS":   {"hex": "#dc2626", "bg": "#fee2e2", "text": "#b91c1c", "badge": "🔴 KRITIS"},
}

ST_CSS_MAP = {
    "NORMAL": "st-normal",
    "WASPADA": "st-waspada",
    "GANGGUAN": "st-gangguan",
    "KRITIS": "st-kritis",
}

GAS5 = ["H2", "CH4", "C2H6", "C2H4", "C2H2"]
GAS7 = GAS5 + ["CO", "CO2"]

KELAS_TEGANGAN_CONFIG = {
    "500/150 kV (TET)": {"bobot": 1.25, "kekritisan": "Sangat Tinggi", "interval": "3 bln"},
    "275/150 kV (TET)": {"bobot": 1.20, "kekritisan": "Sangat Tinggi", "interval": "3–6 bln"},
    "150/20 kV (TT)":   {"bobot": 1.10, "kekritisan": "Tinggi",        "interval": "6 bln"},
    "70/20 kV (TT)":    {"bobot": 1.00, "kekritisan": "Menengah",      "interval": "6–12 bln"},
    "20 kV/400 V (TM)": {"bobot": 0.85, "kekritisan": "Standar",       "interval": "12 bln"},
}

CONTOH_ARMADA = [
    {"ID_Trafo": "TR-500-01", "Lokasi": "Gardu Induk A", "Kelas_Tegangan": "500/150 kV (TET)", "preset": "D2"},
    {"ID_Trafo": "TR-275-02", "Lokasi": "Gardu Induk B", "Kelas_Tegangan": "275/150 kV (TET)", "preset": "T3"},
    {"ID_Trafo": "TR-150-03", "Lokasi": "Gardu Induk C", "Kelas_Tegangan": "150/20 kV (TT)",   "preset": "NF"},
    {"ID_Trafo": "TR-070-04", "Lokasi": "Gardu Induk D", "Kelas_Tegangan": "70/20 kV (TT)",    "preset": "D1"},
    {"ID_Trafo": "TR-020-05", "Lokasi": "Penyulang 04",  "Kelas_Tegangan": "20 kV/400 V (TM)", "preset": "T1"},
]
