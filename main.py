#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
linreg_analyse.py
Doel: Lineaire regressie met minimale configuratie en duidelijke output.
- Leest .xlsx met features + target (we veronderstellen: geen missings/outliers).
- Genereert zonodig dummydata met numeriek + categorisch.
- Auto-one-hot encoding (drop_first) voor categorische kolommen.
- Split train/test, fit OLS (statsmodels), metrics & plots.
- Extra: VIF (multicollineariteit) en correlatiematrix (CSV + heatmap).

Install:
    pip install pandas numpy openpyxl matplotlib statsmodels scikit-learn
"""

# ==========================
# === CONFIGURATIE HIER ===
# ==========================
CONFIG = {
    # 1) Data-invoer
    "GENERATE_DUMMY_IF_NO_INPUT": True,   # maak dummy .xlsx als INPUT_XLSX ontbreekt
    "INPUT_XLSX": "mijn_regressie.xlsx",  # Excel met features + target
    "INPUT_SHEET": 0,                     # 0 of bladnaam
    "TARGET_COLUMN": "y",                 # doelvariabele
    # Welke features gebruiken? Laat [] om "alle kolommen behalve target" te nemen
    "FEATURE_COLUMNS": [],

    # 2) Categorische kolommen
    #   - "auto" => alle object/boolean kolommen behandelen als categorisch
    #   - of expliciete lijst, bv ["region","channel","is_member"]
    "CATEGORICAL_COLS": "auto",

    # 3) Train/test + output
    "TRAIN_TEST_SPLIT_RATIO": 0.8,        # 1.0 = alles train (geen testmetrics)
    "OUTPUT_BASENAME": "linreg_resultaten",

    # 4) Dummydata-instellingen (alleen gebruikt bij dummy generatie)
    #    DUMMY_ROWS: aantal rijen in de te maken dummyset
    #    DUMMY_RNG_SEED: random seed voor reproduceerbare dummydata
    "DUMMY_ROWS": 300,
    "DUMMY_RNG_SEED": 42,
}

# ==========================
# ======= CODE BELOW =======
# ==========================
import os
import warnings
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=UserWarning)

def info(msg): print(f"[INFO] {msg}")
def warn(msg): print(f"[WAARSCHUWING] {msg}")
def err(msg):  print(f"[FOUT] {msg}")

# ---------- Data ----------
def generate_dummy_xlsx(path: str, rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Maak mix van numerieke en categorische features + target y en schrijf naar Excel."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, size=rows)
    income = rng.normal(45000, 12000, size=rows).clip(18000, None)
    x1 = rng.normal(0, 1, size=rows)
    x2 = rng.normal(10, 3, size=rows)

    regions = rng.choice(["North", "South", "East", "West"], size=rows, p=[0.28, 0.24, 0.24, 0.24])
    channel = rng.choice(["Online", "Store"], size=rows, p=[0.6, 0.4])
    is_member = rng.choice([0, 1], size=rows, p=[0.55, 0.45])  # int/binary (behandelen als categorisch indien opgegeven)

    # Waarheidsmodel (lineair) + ruis
    y = (
        3.0
        + 0.5 * age
        + 0.002 * income
        + 1.8 * x1
        - 0.9 * x2
        + 2.0 * (channel == "Online").astype(int)
        - 1.5 * (regions == "South").astype(int)
        + 1.2 * is_member
        + rng.normal(0, 8, size=rows)
    )

    df = pd.DataFrame({
        "age": age,
        "income": income,
        "x1": x1,
        "x2": x2,
        "region": regions,
        "channel": channel,
        "is_member": is_member,
        "y": y
    })
    df.to_excel(path, index=False)
    info(f"Dummydata aangemaakt: {path} (r={rows})")
    return df

def load_or_make_data(cfg: dict) -> pd.DataFrame:
    path = cfg["INPUT_XLSX"]
    if os.path.exists(path):
        df = pd.read_excel(path, sheet_name=cfg["INPUT_SHEET"], engine="openpyxl")
        info(f"Data geladen uit '{path}' (sheet: {cfg['INPUT_SHEET']}). Rijen: {len(df)}")
        return df
    if cfg["GENERATE_DUMMY_IF_NO_INPUT"]:
        warn(f"Invoerbestand '{path}' niet gevonden. Dummydata wordt gemaakt.")
        return generate_dummy_xlsx("dummy_regressie.xlsx", rows=cfg["DUMMY_ROWS"], seed=cfg["DUMMY_RNG_SEED"])
    err(f"Invoerbestand '{path}' niet gevonden en dummy-generatie staat uit.")
    raise FileNotFoundError(path)

# ---------- Voorbereiding ----------
def choose_features(df: pd.DataFrame, target: str, features: List[str]) -> List[str]:
    if features:
        return features
    return [c for c in df.columns if c != target]

def detect_categorical(df: pd.DataFrame, specified, features: List[str]) -> List[str]:
    if isinstance(specified, list) and specified:
        return [c for c in specified if c in features]
    if isinstance(specified, str) and specified.lower() == "auto":
        return [c for c in features if df[c].dtype == "object" or str(df[c].dtype) == "bool"]
    return []

def one_hot_encode(X: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
    if not categorical_cols:
        return X.copy()
    return pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=float)

def train_test_split_df(X: pd.DataFrame, y: pd.Series, ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if ratio >= 1.0:
        return X, pd.DataFrame(columns=X.columns), y, pd.Series(dtype=float)
    cut = int(len(X) * ratio)
    if cut < 1:
        cut = max(1, len(X)-1)
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

# ---------- Model & evaluatie ----------
def fit_ols(X_train: pd.DataFrame, y_train: pd.Series):
    Xc = sm.add_constant(X_train, has_constant="add")
    model = sm.OLS(y_train, Xc).fit()
    return model

def metrics_and_preds(model, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    if len(X) == 0 or len(y) == 0:
        return {"R2": np.nan, "MAE": np.nan, "RMSE": np.nan}
    Xc = sm.add_constant(X, has_constant="add")
    yhat = model.predict(Xc)
    return {
        "R2": r2_score(y, yhat),
        "MAE": mean_absolute_error(y, yhat),
        "RMSE": mean_squared_error(y, yhat, squared=False)
    }

# ---------- Exports ----------
def export_coefficients(model, feature_names: List[str], out_csv: str):
    params = model.params
    conf = model.conf_int()
    pvals = model.pvalues
    se = model.bse
    df = pd.DataFrame({
        "term": params.index,
        "coef": params.values,
        "std_err": se.values,
        "p_value": pvals.values,
        "ci_low": conf[0].values,
        "ci_high": conf[1].values
    })
    df.to_csv(out_csv, index=False)
    info(f"Opgeslagen: {out_csv}")

def export_predictions(model, X_all: pd.DataFrame, y_all: pd.Series, out_csv: str):
    Xc = sm.add_constant(X_all, has_constant="add")
    preds = model.predict(Xc)
    out = pd.DataFrame({"y_true": y_all.values, "y_pred": preds.values}, index=y_all.index).reset_index(drop=True)
    out.to_csv(out_csv, index=False)
    info(f"Opgeslagen: {out_csv}")

def make_residual_plots(model, X_all: pd.DataFrame, y_all: pd.Series, out_png_resid: str, out_png_qq: str):
    Xc = sm.add_constant(X_all, has_constant="add")
    yhat = model.predict(Xc)
    resid = y_all - yhat

    # Residuals vs Fitted
    plt.figure(figsize=(9,6))
    plt.scatter(yhat, resid, alpha=0.6)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals")
    plt.title("Residuals vs Fitted")
    plt.tight_layout()
    plt.savefig(out_png_resid, dpi=200)
    plt.close()
    info(f"Opgeslagen: {out_png_resid}")

    # QQ-plot
    fig = sm.qqplot(resid, line="45", fit=True)
    plt.title("QQ-plot residuals")
    plt.tight_layout()
    plt.savefig(out_png_qq, dpi=200)
    plt.close()
    info(f"Opgeslagen: {out_png_qq}")

def save_metrics_txt(out_path: str, train_metrics: Dict[str, float], test_metrics: Dict[str, float], model_summary_str: str):
    lines = ["=== LINEAR REGRESSION METRICS ==="]
    lines += [f"Train {k}: {v:.4f}" if v==v else f"Train {k}: NaN" for k,v in train_metrics.items()]
    if test_metrics:
        lines += [f"Test {k}: {v:.4f}" if v==v else f"Test {k}: NaN" for k,v in test_metrics.items()]
    lines.append("\n=== MODEL SUMMARY (statsmodels) ===")
    lines.append(model_summary_str)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    info(f"Opgeslagen: {out_path}")

# ---------- VIF & Correlatie ----------
def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    VIF per feature (na one-hot). Constante NIET meegeven; alleen ‘echte’ features.
    Tip: VIF>10 vaak zorgelijk; 5–10 aandachtspunt.
    """
    X_ = X.copy().astype(float)
    vif_vals = []
    for i, col in enumerate(X_.columns):
        try:
            vif_vals.append(variance_inflation_factor(X_.values, i))
        except Exception:
            vif_vals.append(np.nan)
    return pd.DataFrame({"feature": X_.columns, "VIF": vif_vals}).sort_values("VIF", ascending=False)

def export_correlation(X: pd.DataFrame, out_csv: str, out_png: str):
    """
    Correlatiematrix (Pearson) + heatmap opslaan. Werkt op de numerieke matrix na one-hot.
    """
    corr = X.corr(numeric_only=True)
    corr.to_csv(out_csv, index=True)

    plt.figure(figsize=(10, 8))
    im = plt.imshow(corr.values, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(ticks=range(len(corr.columns)), labels=corr.columns, rotation=90)
    plt.yticks(ticks=range(len(corr.index)), labels=corr.index)
    plt.title("Correlatiematrix (Pearson)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    info(f"Opgeslagen: {out_csv}")
    info(f"Opgeslagen: {out_png}")

# ---------- MAIN ----------
def main():
    cfg = CONFIG.copy()

    # 1) Data
    df = load_or_make_data(cfg)
    target = cfg["TARGET_COLUMN"]
    if target not in df.columns:
        err(f"TARGET_COLUMN '{target}' niet gevonden. Beschikbare kolommen: {list(df.columns)}")
        return
    features = choose_features(df, target, cfg["FEATURE_COLUMNS"])
    if not features:
        err("Geen features geselecteerd.")
        return

    # 2) Categorisch + one-hot
    cat_cols = detect_categorical(df, cfg["CATEGORICAL_COLS"], features)
    X = df[features].copy()
    # booleans naar object zodat get_dummies ze als categorisch ziet als opgegeven
    for c in cat_cols:
        if X[c].dtype != "object":
            X[c] = X[c].astype("object")
    X = one_hot_encode(X, cat_cols)
    y = df[target].astype(float)

    base = cfg["OUTPUT_BASENAME"]

    # === VIF & Correlatiematrix (op volledige feature-matrix, vóór split) ===
    vif_df = compute_vif(X)
    vif_df.to_csv(f"{base}_vif.csv", index=False)
    info(f"Opgeslagen: {base}_vif.csv")

    export_correlation(
        X,
        out_csv=f"{base}_corr.csv",
        out_png=f"{base}_corr_heatmap.png"
    )

    # 3) Train/test
    X_train, X_test, y_train, y_test = train_test_split_df(X, y, cfg["TRAIN_TEST_SPLIT_RATIO"])

    # 4) Fit
    model = fit_ols(X_train, y_train)

    # 5) Metrics
    train_m = metrics_and_preds(model, X_train, y_train)
    test_m = metrics_and_preds(model, X_test, y_test) if len(X_test)>0 else {}
    info(f"Train R2={train_m['R2']:.4f}  MAE={train_m['MAE']:.4f}  RMSE={train_m['RMSE']:.4f}")
    if test_m:
        info(f"Test  R2={test_m['R2']:.4f}  MAE={test_m['MAE']:.4f}  RMSE={test_m['RMSE']:.4f}")

    # 6) Exports
    export_coefficients(model, list(X.columns), f"{base}_coefficients.csv")
    export_predictions(model, X, y, f"{base}_predictions.csv")
    make_residual_plots(model, X, y, f"{base}_residuals.png", f"{base}_qqplot.png")
    save_metrics_txt(f"{base}_metrics.txt", train_m, test_m, model.summary().as_text())

    info("Klaar.")

if __name__ == "__main__":
    main()
