"""Mesin inferensi hybrid DGA (Ensemble, CART, ANFIS, Fuzzy Mamdani/Sugeno, Duval 1, IEC 60599)."""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from core.config import (
    GAS5,
    GAS7,
    KELAS_TEGANGAN_CONFIG,
    PRIMARY_CYAN,
    PRIMARY_TEAL,
    STATUS_COLOR,
    SURFACE_ICE,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_path(filename: str) -> str:
    """Cari file di direktori kerja saat ini atau direktori root proyek."""
    if os.path.exists(filename):
        return filename
    candidate = os.path.join(BASE_DIR, filename)
    if os.path.exists(candidate):
        return candidate
    return filename


@st.cache_resource
def load_assets():
    """Memuat JSON metadata, model portabel JSON, dan model Ensemble joblib (jika kompatibel)."""
    dash_path = _resolve_path("dashboard_data.json")
    port_path = _resolve_path("model_portable_json.json")
    missing = [name for name, p in [("dashboard_data.json", dash_path), ("model_portable_json.json", port_path)] if not os.path.exists(p)]
    if missing:
        st.error(
            f"File data tidak ditemukan: {', '.join(missing)}. "
            "Pastikan seluruh file proyek berada di folder yang sama."
        )
        st.stop()

    with open(dash_path, "r", encoding="utf-8") as f:
        dash_data = json.load(f)
    with open(port_path, "r", encoding="utf-8") as f:
        portable = json.load(f)

    ens_model, le_obj = None, None
    ens_path = _resolve_path("model_ensemble_softvoting.joblib")
    le_path = _resolve_path("label_encoder_iec.joblib")
    if os.path.exists(ens_path) and os.path.exists(le_path):
        try:
            ens_model = joblib.load(ens_path)
            le_obj = joblib.load(le_path)
        except Exception:
            ens_model, le_obj = None, None
    return dash_data, portable, ens_model, le_obj


@st.cache_resource
def build_fuzzy_mamdani_4level():
    """Sistem Fuzzy Logic Mamdani 4 Kondisi (Normal, Waspada, Gangguan, Kritis) berbasis IEEE C57.104."""
    tdcg_u = ctrl.Antecedent(np.arange(0, 5501, 10), "TDCG")
    c2h2_u = ctrl.Antecedent(np.arange(0, 101, 1), "C2H2")
    sev_u  = ctrl.Consequent(np.arange(0, 101, 1), "Keparahan")

    tdcg_u["normal"]   = fuzz.trapmf(tdcg_u.universe, [0, 0, 500, 900])
    tdcg_u["waspada"]  = fuzz.trimf(tdcg_u.universe,  [600, 1350, 2200])
    tdcg_u["gangguan"] = fuzz.trimf(tdcg_u.universe,  [1700, 3200, 4700])
    tdcg_u["kritis"]   = fuzz.trapmf(tdcg_u.universe, [4000, 4700, 5500, 5500])

    c2h2_u["normal"]   = fuzz.trapmf(c2h2_u.universe, [0, 0, 1, 3.5])
    c2h2_u["waspada"]  = fuzz.trimf(c2h2_u.universe,  [1.5, 6, 12])
    c2h2_u["gangguan"] = fuzz.trimf(c2h2_u.universe,  [9, 22, 38])
    c2h2_u["kritis"]   = fuzz.trapmf(c2h2_u.universe, [30, 40, 100, 100])

    sev_u["normal"]   = fuzz.trapmf(sev_u.universe, [0, 0, 15, 30])
    sev_u["waspada"]  = fuzz.trimf(sev_u.universe,  [22, 42, 60])
    sev_u["gangguan"] = fuzz.trimf(sev_u.universe,  [50, 68, 82])
    sev_u["kritis"]   = fuzz.trapmf(sev_u.universe, [75, 86, 100, 100])

    rules = [
        ctrl.Rule(tdcg_u["normal"]   & c2h2_u["normal"],   sev_u["normal"]),
        ctrl.Rule(tdcg_u["normal"]   & c2h2_u["waspada"],  sev_u["waspada"]),
        ctrl.Rule(tdcg_u["normal"]   & c2h2_u["gangguan"], sev_u["gangguan"]),
        ctrl.Rule(tdcg_u["normal"]   & c2h2_u["kritis"],   sev_u["kritis"]),

        ctrl.Rule(tdcg_u["waspada"]  & c2h2_u["normal"],   sev_u["waspada"]),
        ctrl.Rule(tdcg_u["waspada"]  & c2h2_u["waspada"],  sev_u["waspada"]),
        ctrl.Rule(tdcg_u["waspada"]  & c2h2_u["gangguan"], sev_u["gangguan"]),
        ctrl.Rule(tdcg_u["waspada"]  & c2h2_u["kritis"],   sev_u["kritis"]),

        ctrl.Rule(tdcg_u["gangguan"] & c2h2_u["normal"],   sev_u["gangguan"]),
        ctrl.Rule(tdcg_u["gangguan"] & c2h2_u["waspada"],  sev_u["gangguan"]),
        ctrl.Rule(tdcg_u["gangguan"] & c2h2_u["gangguan"], sev_u["gangguan"]),
        ctrl.Rule(tdcg_u["gangguan"] & c2h2_u["kritis"],   sev_u["kritis"]),

        ctrl.Rule(tdcg_u["kritis"],                        sev_u["kritis"]),
    ]
    return ctrl.ControlSystem(rules)


class DGAInferenceEngine:
    """Kelas utama yang membungkus seluruh logika analisis DGA dan prediksi model."""

    def __init__(self, dash_data, portable_models, ensemble_model, label_enc, fuzzy_ctrl):
        self.dash_data = dash_data
        self.portable_models = portable_models
        self.ensemble_model = ensemble_model
        self.label_enc = label_enc
        self.fuzzy_ctrl = fuzzy_ctrl

        self.feature_names = portable_models["feature_names"]
        self.classes = portable_models["classes"]
        self.fault_catalog = dash_data["project_info"]["fault_catalog"]
        self.ieee_limits = dash_data["ieee_c57_104_limits"]
        self.preset_demos = dash_data.get("preset_demos", {})

    @classmethod
    def from_cached_assets(cls):
        """Inisialisasi engine langsung dari aset yang sudah di-cache Streamlit."""
        dash_data, portable, ens_model, le_obj = load_assets()
        fuzzy_ctrl = build_fuzzy_mamdani_4level()
        return cls(dash_data, portable, ens_model, le_obj, fuzzy_ctrl)

    def get_preset_tuple(self, code: str):
        d = self.preset_demos.get(code)
        if d:
            return (d["H2"], d["CH4"], d["C2H6"], d["C2H4"], d["C2H2"], d["CO"], d["CO2"])
        return (10.0, 5.0, 2.0, 4.0, 0.0, 120.0, 1200.0)

    def engineer_dga_features(self, df: pd.DataFrame) -> pd.DataFrame:
        eps = 1e-5
        X = pd.DataFrame(index=df.index)
        for c in GAS7:
            X[f"log_{c}"] = np.log1p(df[c])
        tot_hc = df["H2"] + df["CH4"] + df["C2H6"] + df["C2H4"] + df["C2H2"] + eps
        for c in GAS5:
            X[f"rel_{c}"] = 100.0 * df[c] / tot_hc
        X["log_r_CH4_H2"]    = np.log1p(df["CH4"]  / (df["H2"]   + eps))
        X["log_r_C2H2_C2H4"] = np.log1p(df["C2H2"] / (df["C2H4"] + eps))
        X["log_r_C2H4_C2H6"] = np.log1p(df["C2H4"] / (df["C2H6"] + eps))
        tot_duv = df["CH4"] + df["C2H4"] + df["C2H2"] + eps
        X["duval_CH4"]  = 100.0 * df["CH4"]  / tot_duv
        X["duval_C2H4"] = 100.0 * df["C2H4"] / tot_duv
        X["duval_C2H2"] = 100.0 * df["C2H2"] / tot_duv
        X["log_CO2_CO"] = np.log1p(df["CO2"] / (df["CO"] + eps))
        X["log_TDCG"]   = np.log1p(df["TDCG"])
        return X[self.feature_names]

    @staticmethod
    def duval_triangle_1(ch4: float, c2h4: float, c2h2: float):
        tot = ch4 + c2h4 + c2h2
        if tot <= 0:
            return "NF", 0.0, 0.0, 0.0
        p_ch4, p_c2h4, p_c2h2 = 100.0 * ch4 / tot, 100.0 * c2h4 / tot, 100.0 * c2h2 / tot
        if p_ch4 >= 98.0:
            lbl = "PD"
        elif p_c2h2 < 4.0 and p_c2h4 < 20.0:
            lbl = "T1"
        elif p_c2h2 < 4.0 and 20.0 <= p_c2h4 < 50.0:
            lbl = "T2"
        elif p_c2h2 < 15.0 and p_c2h4 >= 50.0:
            lbl = "T3"
        elif p_c2h2 >= 13.0 and p_c2h4 < 23.0:
            lbl = "D1"
        elif (p_c2h2 >= 29.0 and p_c2h4 >= 23.0) or (13.0 <= p_c2h2 < 29.0 and 23.0 <= p_c2h4 < 40.0):
            lbl = "D2"
        else:
            lbl = "DT"
        return lbl, p_ch4, p_c2h4, p_c2h2

    @staticmethod
    def iec_60599_ratio(h2: float, ch4: float, c2h6: float, c2h4: float, c2h2: float):
        # Cegah salah klasifikasi menjadi PD ketika seluruh gas hidrokarbon & H2 bernilai 0
        if (h2 + ch4 + c2h6 + c2h4 + c2h2) <= 0:
            return "NF", 0.0, 0.0, 0.0
        eps = 1e-6
        r1, r2, r3 = c2h2 / (c2h4 + eps), ch4 / (h2 + eps), c2h4 / (c2h6 + eps)
        if r2 < 0.1 and r3 < 0.2 and (r1 < 0.1 or c2h2 == 0):
            lbl = "PD"
        elif r1 > 1.0 and 0.1 <= r2 <= 0.5 and r3 > 1.0:
            lbl = "D1"
        elif 0.6 <= r1 <= 2.5 and 0.1 <= r2 <= 1.0 and r3 > 2.0:
            lbl = "D2"
        elif r1 < 0.1 and r2 > 1.0 and r3 < 1.0:
            lbl = "T1"
        elif r1 < 0.1 and r2 > 1.0 and 1.0 <= r3 <= 4.0:
            lbl = "T2"
        elif r1 < 0.2 and r2 > 1.0 and r3 > 4.0:
            lbl = "T3"
        else:
            lbl = "UNDEF"
        return lbl, r1, r2, r3

    @staticmethod
    def skor_ke_status4(skor: float) -> str:
        if skor < 30:
            return "NORMAL"
        elif skor < 55:
            return "WASPADA"
        elif skor < 75:
            return "GANGGUAN"
        return "KRITIS"

    def eval_fuzzy_mamdani(self, tdcg_val: float, c2h2_val: float):
        sim = ctrl.ControlSystemSimulation(self.fuzzy_ctrl)
        sim.input["TDCG"] = np.clip(tdcg_val, 0, 5500)
        sim.input["C2H2"] = np.clip(c2h2_val, 0, 100)
        sim.compute()
        skor = round(float(sim.output["Keparahan"]), 2)
        return skor, self.skor_ke_status4(skor)

    @staticmethod
    def eval_fuzzy_sugeno_macro(tdcg_val, c2h2_val, p_ch4, p_c2h4, p_c2h2):
        mu_norm = float(
            fuzz.trapmf(np.array([tdcg_val]), [0, 0, 500, 800])[0]
            * fuzz.trapmf(np.array([c2h2_val]), [0, 0, 1, 3])[0]
        )
        mu_arc = float(fuzz.trapmf(np.array([p_c2h2]), [10, 15, 100, 100])[0] * (1.0 - mu_norm))
        mu_pd  = float(fuzz.trapmf(np.array([p_ch4]),  [95, 98, 100, 100])[0] * (1.0 - mu_norm))
        mu_ovh = float(
            fuzz.trapmf(np.array([p_c2h4]), [15, 25, 100, 100])[0]
            * fuzz.trapmf(np.array([p_c2h2]), [0, 0, 10, 15])[0]
            * (1.0 - mu_norm)
        )
        scores = {"Normal": mu_norm, "Overheating": mu_ovh, "Partial Discharge": mu_pd, "Arcing": mu_arc}
        return max(scores, key=scores.get), scores

    def predict_cart_from_json(self, X_df: pd.DataFrame):
        cfg = self.portable_models["decision_tree_cart"]
        z_vals = (X_df[self.feature_names].values[0] - np.array(cfg["scaler_mean"])) / np.array(cfg["scaler_scale"])
        feat_z = dict(zip(self.feature_names, z_vals))
        node = cfg["tree"]
        while node["type"] == "split":
            f, th = node["feature"], node["threshold"]
            node = node["left"] if feat_z[f] <= th else node["right"]
        probs = np.array([node["probabilities"].get(c, 0.0) for c in self.classes], dtype=float)
        return node["prediction"], probs

    def predict_anfis_from_json(self, X_df: pd.DataFrame):
        cfg = self.portable_models["anfis_sugeno"]
        X_s = (X_df[self.feature_names].values - np.array(cfg["scaler_mean"])) / np.array(cfg["scaler_scale"])
        mu, sigma = np.array(cfg["mu"]), np.array(cfg["sigma"])
        cw, cb = np.array(cfg["consequent_w"]), np.array(cfg["consequent_b"])
        log_w = (-0.5 * ((X_s[:, None, :] - mu[None, :, :]) / sigma[None, :, :]) ** 2).sum(axis=2)
        log_w -= log_w.max(axis=1, keepdims=True)
        w_norm = np.exp(log_w) / np.exp(log_w).sum(axis=1, keepdims=True)
        logits = np.einsum("br,brc->bc", w_norm, np.einsum("bf,rfc->brc", X_s, cw) + cb[None, :, :])
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return self.classes[int(np.argmax(probs[0]))], probs[0], w_norm[0]

    def hitung_risiko(self, skor_fuzzy: float, kelas_teg: str):
        cfg = KELAS_TEGANGAN_CONFIG.get(kelas_teg, {"bobot": 1.0, "kekritisan": "Menengah", "interval": "6 bln"})
        risiko = min(100.0, round(skor_fuzzy * cfg["bobot"], 1))
        st_r = self.skor_ke_status4(risiko)
        prio_map = {
            "KRITIS":   "Prioritas 1 (Darurat)",
            "GANGGUAN": "Prioritas 2 (Inspeksi Cepat)",
            "WASPADA":  "Prioritas 3 (Pantau Ketat)",
            "NORMAL":   f"Rutin ({cfg['interval']})",
        }
        return risiko, prio_map[st_r], cfg["bobot"], st_r

    @staticmethod
    def tentukan_status_unit(status_fuzzy: str, pred_ens: str, skor_risiko: float) -> str:
        if status_fuzzy == "KRITIS" or pred_ens in ["D2", "T3"] or skor_risiko >= 75:
            return "KRITIS"
        elif status_fuzzy == "GANGGUAN" or pred_ens in ["D1", "T2", "PD"] or skor_risiko >= 55:
            return "GANGGUAN"
        elif status_fuzzy == "WASPADA" or pred_ens == "T1" or skor_risiko >= 30:
            return "WASPADA"
        return "NORMAL"

    def analyze_single(self, gas_inputs: dict, kelas_teg: str, unit_meta: dict) -> dict:
        """Menjalankan seluruh pipeline inferensi untuk 1 unit transformator."""
        h2   = float(gas_inputs["H2"])
        ch4  = float(gas_inputs["CH4"])
        c2h6 = float(gas_inputs["C2H6"])
        c2h4 = float(gas_inputs["C2H4"])
        c2h2 = float(gas_inputs["C2H2"])
        co   = float(gas_inputs["CO"])
        co2  = float(gas_inputs["CO2"])

        total_all_gas = h2 + ch4 + c2h6 + c2h4 + c2h2 + co + co2
        is_empty_input = total_all_gas <= 0.0
        tdcg_val = round(h2 + ch4 + c2h6 + c2h4 + c2h2 + co, 1)

        base_result = {
            "is_empty_input": is_empty_input,
            "gas": {"H2": h2, "CH4": ch4, "C2H6": c2h6, "C2H4": c2h4, "C2H2": c2h2, "CO": co, "CO2": co2, "TDCG": tdcg_val},
            "tdcg_val": tdcg_val,
            "kelas_teg": kelas_teg,
            "unit_id": unit_meta.get("unit_id", "TRAFO-01"),
            "lokasi": unit_meta.get("lokasi", "Gardu Induk"),
            "kapasitas": unit_meta.get("kapasitas", "60 MVA"),
        }

        if is_empty_input:
            cfg_teg = KELAS_TEGANGAN_CONFIG.get(kelas_teg, {"bobot": 1.0})
            base_result.update({
                "bobot_teg": cfg_teg["bobot"],
                "skor_fuzzy": 0.0,
                "status_fuzzy": "NORMAL",
                "skor_risiko": 0.0,
                "prioritas": "Menunggu data uji",
                "pred_duval": "NF",
                "p_ch4": 0.0, "p_c2h4": 0.0, "p_c2h2": 0.0,
                "pred_iec": "NF",
                "r1": 0.0, "r2": 0.0, "r3": 0.0,
                "pred_sugeno": "Normal",
                "sugeno_scores": {"Normal": 0.0, "Overheating": 0.0, "Partial Discharge": 0.0, "Arcing": 0.0},
                "pred_cart": "NF", "proba_cart": np.zeros(len(self.classes)),
                "pred_anfis": "NF", "proba_anfis": np.zeros(len(self.classes)), "anfis_weights": np.zeros(1),
                "proba_ens": np.zeros(len(self.classes)),
                "pred_ens": "STANDBY",
                "conf_ens": 0.0,
                "ens_classes": self.classes,
                "status_unit": "MENUNGGU INPUT",
                "u_col": {"hex": PRIMARY_CYAN, "bg": SURFACE_ICE, "text": PRIMARY_TEAL},
                "cat_info": {
                    "group": "BELUM ADA DATA",
                    "name": "Standby",
                    "action": "Masukkan nilai konsentrasi gas (ppm) pada sidebar kiri atau pilih contoh data untuk memulai analisis.",
                },
            })
            return base_result

        sample_df = pd.DataFrame([base_result["gas"]])
        X_feat = self.engineer_dga_features(sample_df)

        skor_fuzzy, status_fuzzy = self.eval_fuzzy_mamdani(tdcg_val, c2h2)
        skor_risiko, prioritas, bobot_teg, _ = self.hitung_risiko(skor_fuzzy, kelas_teg)
        pred_duval, p_ch4, p_c2h4, p_c2h2 = self.duval_triangle_1(ch4, c2h4, c2h2)
        pred_iec, r1, r2, r3 = self.iec_60599_ratio(h2, ch4, c2h6, c2h4, c2h2)
        pred_sugeno, sugeno_scores = self.eval_fuzzy_sugeno_macro(tdcg_val, c2h2, p_ch4, p_c2h4, p_c2h2)
        pred_cart, proba_cart = self.predict_cart_from_json(X_feat)
        pred_anfis, proba_anfis, anfis_weights = self.predict_anfis_from_json(X_feat)

        if self.ensemble_model is not None and self.label_enc is not None:
            proba_ens = self.ensemble_model.predict_proba(X_feat)[0]
            pred_ens = str(self.label_enc.inverse_transform([int(np.argmax(proba_ens))])[0])
            conf_ens = float(np.max(proba_ens) * 100.0)
            ens_classes = [str(c) for c in self.label_enc.classes_]
        else:
            proba_ens = proba_cart
            pred_ens = pred_cart
            conf_ens = float(np.max(proba_cart) * 100.0)
            ens_classes = self.classes

        status_unit = self.tentukan_status_unit(status_fuzzy, pred_ens, skor_risiko)
        u_col = STATUS_COLOR[status_unit]
        cat_info = self.fault_catalog.get(
            pred_ens,
            {"group": pred_ens, "name": pred_ens, "action": "Periksa kondisi unit transformator."},
        )

        base_result.update({
            "bobot_teg": bobot_teg,
            "skor_fuzzy": skor_fuzzy,
            "status_fuzzy": status_fuzzy,
            "skor_risiko": skor_risiko,
            "prioritas": prioritas,
            "pred_duval": pred_duval,
            "p_ch4": p_ch4, "p_c2h4": p_c2h4, "p_c2h2": p_c2h2,
            "pred_iec": pred_iec,
            "r1": r1, "r2": r2, "r3": r3,
            "pred_sugeno": pred_sugeno,
            "sugeno_scores": sugeno_scores,
            "pred_cart": pred_cart, "proba_cart": proba_cart,
            "pred_anfis": pred_anfis, "proba_anfis": proba_anfis, "anfis_weights": anfis_weights,
            "proba_ens": proba_ens,
            "pred_ens": pred_ens,
            "conf_ens": conf_ens,
            "ens_classes": ens_classes,
            "status_unit": status_unit,
            "u_col": u_col,
            "cat_info": cat_info,
        })
        return base_result

    def analyze_fleet(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Menjalankan inferensi batch untuk analisis armada multi-transformator."""
        df_w = df_raw.copy().head(500).reset_index(drop=True)
        for c_opt in ["CO", "CO2"]:
            if c_opt not in df_w.columns:
                df_w[c_opt] = 0.0
        for c in GAS7:
            df_w[c] = pd.to_numeric(df_w[c], errors="coerce")
        df_w = df_w.dropna(subset=GAS7).reset_index(drop=True)
        df_w["TDCG"] = df_w[GAS5 + ["CO"]].sum(axis=1)

        if "ID_Trafo" not in df_w.columns:
            df_w.insert(0, "ID_Trafo", [f"TR-{i+1:03d}" for i in range(len(df_w))])
        if "Kelas_Tegangan" not in df_w.columns:
            df_w.insert(1, "Kelas_Tegangan", "150/20 kV (TT)")

        X_b = self.engineer_dga_features(df_w)
        if self.ensemble_model is not None and self.label_enc is not None:
            pb = self.ensemble_model.predict_proba(X_b)
            preds_b = self.label_enc.inverse_transform(np.argmax(pb, axis=1))
            confs_b = np.max(pb, axis=1) * 100.0
        else:
            rc = [self.predict_cart_from_json(X_b.iloc[[i]]) for i in range(len(X_b))]
            preds_b = [x[0] for x in rc]
            confs_b = [float(np.max(x[1]) * 100.0) for x in rc]

        fz = [self.eval_fuzzy_mamdani(r.TDCG, r.C2H2) for r in df_w.itertuples()]
        df_w["Fuzzy"] = [x[0] for x in fz]
        fuzzy_st = [x[1] for x in fz]
        rs = [self.hitung_risiko(s, t) for s, t in zip(df_w["Fuzzy"], df_w["Kelas_Tegangan"])]
        df_w["Risiko"] = [x[0] for x in rs]
        df_w["Prioritas"] = [x[1] for x in rs]
        df_w["Prediksi"] = preds_b
        df_w["Status"] = [
            self.tentukan_status_unit(fs, pr, rk)
            for fs, pr, rk in zip(fuzzy_st, preds_b, df_w["Risiko"])
        ]
        df_w["Keyakinan (%)"] = np.round(confs_b, 1)
        return df_w
