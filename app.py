"""
XAI for Just-In-Time Defect Prediction — Streamlit Frontend
Two-model edition: Heavy (Random Forest) vs Swift (Logistic Regression)
Run with: streamlit run app.py
"""

import os, json, warnings, requests
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap, joblib
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
    precision_score, recall_score, brier_score_loss
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="JIT Defect Predictor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&display=swap');

:root {
    --bg:       #080d14;
    --surface:  #0f1824;
    --surf2:    #162030;
    --border:   #1a3352;
    --heavy:    #00d4ff;
    --swift:    #a78bfa;
    --danger:   #f87171;
    --success:  #34d399;
    --warn:     #fbbf24;
    --text:     #dde6f0;
    --muted:    #4a6282;
    --mono:     'Space Mono', monospace;
    --sans:     'DM Sans', sans-serif;
}

html, body, [class*="css"]  { font-family: var(--sans); background: var(--bg); color: var(--text); }
.stApp                      { background: var(--bg); }

.app-header {
    background: linear-gradient(135deg, #0a1628 0%, #12062a 60%, #071220 100%);
    border: 1px solid var(--border); border-radius: 18px;
    padding: 2.4rem 3rem 2rem; margin-bottom: 1.8rem;
    position: relative; overflow: hidden;
}
.app-header::before {
    content:''; position:absolute; top:-80px; right:-80px; width:280px; height:280px;
    background:radial-gradient(circle,rgba(0,212,255,.10) 0%,transparent 68%); pointer-events:none;
}
.app-header::after {
    content:''; position:absolute; bottom:-60px; left:20%; width:220px; height:220px;
    background:radial-gradient(circle,rgba(167,139,250,.08) 0%,transparent 68%); pointer-events:none;
}
.app-title { font-family:var(--mono); font-size:2rem; font-weight:700;
             color:var(--heavy); letter-spacing:-.03em; margin:0 0 .25rem; }
.app-sub   { font-size:.95rem; color:var(--muted); font-weight:300; letter-spacing:.04em; }
.badge-row { margin-top:.9rem; display:flex; gap:.45rem; flex-wrap:wrap; }
.badge   { background:rgba(0,212,255,.07); border:1px solid rgba(0,212,255,.2);
           color:var(--heavy); padding:.18rem .65rem; border-radius:999px;
           font-size:.68rem; font-family:var(--mono); letter-spacing:.06em; }
.badge-v { background:rgba(167,139,250,.07); border:1px solid rgba(167,139,250,.2); color:var(--swift); }

.model-cards { display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin-bottom:1.4rem; }
.model-card  { background:var(--surface); border:2px solid var(--border);
               border-radius:14px; padding:1.3rem 1.5rem; position:relative; overflow:hidden; }
.active-heavy { border-color:var(--heavy); box-shadow:0 0 18px rgba(0,212,255,.15); }
.active-swift { border-color:var(--swift); box-shadow:0 0 18px rgba(167,139,250,.15); }
.mc-icon { font-size:1.5rem; margin-bottom:.5rem; }
.mc-name { font-family:var(--mono); font-size:.85rem; font-weight:700; margin-bottom:.25rem; }
.mc-heavy { color:var(--heavy); } .mc-swift { color:var(--swift); }
.mc-desc { font-size:.78rem; color:var(--muted); line-height:1.5; }
.mc-tag { position:absolute; top:.7rem; right:.8rem; font-family:var(--mono); font-size:.6rem;
          letter-spacing:.1em; padding:.15rem .5rem; border-radius:4px; }
.mc-tag-heavy { background:rgba(0,212,255,.1); color:var(--heavy); }
.mc-tag-swift { background:rgba(167,139,250,.1); color:var(--swift); }

.cmp-card { background:var(--surface); border:1px solid var(--border);
            border-radius:12px; padding:1.2rem 1.4rem; position:relative; overflow:hidden; }
.cmp-card::before { content:''; position:absolute; top:0; left:0; right:0; height:2.5px; }
.cmp-heavy::before { background:linear-gradient(90deg,var(--heavy),#0ea5e9); }
.cmp-swift::before { background:linear-gradient(90deg,var(--swift),#ec4899); }
.cmp-head { font-family:var(--mono); font-size:.62rem; letter-spacing:.15em;
            color:var(--muted); text-transform:uppercase; margin-bottom:.8rem; }
.cmp-metric-row { display:flex; justify-content:space-between; align-items:center; margin-bottom:.45rem; }
.cmp-metric-label { font-size:.78rem; color:var(--muted); }
.cmp-metric-val { font-family:var(--mono); font-size:.9rem; font-weight:700; }
.val-heavy { color:var(--heavy); } .val-swift { color:var(--swift); }

.risk-box { background:var(--surface); border:2px solid var(--border);
            border-radius:16px; padding:1.8rem; text-align:center; position:relative; overflow:hidden; }
.risk-box-high { border-color:var(--danger); }
.risk-box-high::before { content:''; position:absolute; inset:0;
    background:radial-gradient(ellipse at 50% 0%,rgba(248,113,113,.08),transparent 60%); pointer-events:none; }
.risk-box-low { border-color:var(--success); }
.risk-box-low::before { content:''; position:absolute; inset:0;
    background:radial-gradient(ellipse at 50% 0%,rgba(52,211,153,.08),transparent 60%); pointer-events:none; }
.risk-tag { font-family:var(--mono); font-size:.6rem; letter-spacing:.2em;
            color:var(--muted); text-transform:uppercase; margin-bottom:.4rem; }
.risk-pct { font-family:var(--mono); font-size:3.8rem; font-weight:700; line-height:1; }
.risk-pct-high { color:var(--danger); } .risk-pct-low { color:var(--success); }
.risk-verdict  { font-size:1rem; font-weight:600; letter-spacing:.1em; margin-top:.4rem; }
.risk-model-tag { font-size:.7rem; color:var(--muted); margin-top:.4rem; font-family:var(--mono); }

.contrib-row  { display:flex; align-items:center; gap:.55rem; margin-bottom:.42rem; }
.contrib-feat { font-family:var(--mono); font-size:.72rem; color:var(--text);
                width:148px; flex-shrink:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.contrib-wrap { flex:1; height:5px; background:var(--surf2); border-radius:999px; overflow:hidden; }
.bar-pos { height:100%; border-radius:999px; background:linear-gradient(90deg,var(--danger),#fb923c); }
.bar-neg { height:100%; border-radius:999px; background:linear-gradient(90deg,#38bdf8,var(--success)); }
.contrib-num { font-family:var(--mono); font-size:.7rem; width:60px; text-align:right; }
.num-pos { color:var(--danger); } .num-neg { color:var(--success); }

.rec      { display:flex; align-items:flex-start; gap:.5rem; background:rgba(251,191,36,.06);
            border:1px solid rgba(251,191,36,.22); border-radius:8px;
            padding:.55rem .9rem; font-size:.81rem; color:var(--warn); margin-bottom:.45rem; }
.rec-safe { background:rgba(52,211,153,.06); border-color:rgba(52,211,153,.22); color:var(--success); }

.sh { font-family:var(--mono); font-size:.62rem; letter-spacing:.22em; color:var(--muted);
      text-transform:uppercase; border-bottom:1px solid var(--border);
      padding-bottom:.5rem; margin-bottom:1.1rem; }

.info-box { background:rgba(0,212,255,.05); border:1px solid rgba(0,212,255,.18);
            border-radius:10px; padding:.9rem 1.1rem; font-size:.82rem;
            color:var(--text); margin-bottom:.9rem; }
.warn-box { background:rgba(251,191,36,.06); border:1px solid rgba(251,191,36,.22);
            border-radius:10px; padding:.75rem 1.1rem; font-size:.8rem; color:var(--warn); }

[data-testid="stSidebar"] { background:var(--surface) !important; border-right:1px solid var(--border); }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p { color:var(--text) !important; }

.stNumberInput > div > div > input,
.stTextInput  > div > div > input {
    background:var(--surf2) !important; border:1px solid var(--border) !important;
    color:var(--text) !important; border-radius:8px; font-family:var(--mono); }

.stButton > button {
    background:linear-gradient(135deg,#1d4ed8,#7c3aed) !important;
    color:#fff !important; border:none !important; border-radius:10px !important;
    font-family:var(--mono) !important; font-size:.78rem !important;
    letter-spacing:.08em !important; padding:.6rem 1.4rem !important;
    transition:all .2s !important; width:100%; }
.stButton > button:hover { transform:translateY(-1px) !important;
    box-shadow:0 6px 22px rgba(124,58,237,.38) !important; }

.stTabs [data-baseweb="tab-list"] { background:var(--surface); border-radius:10px;
    border:1px solid var(--border); padding:4px; gap:2px; }
.stTabs [data-baseweb="tab"] { font-family:var(--mono); font-size:.68rem; letter-spacing:.08em;
    color:var(--muted); background:transparent; border-radius:6px; padding:.45rem .9rem; }
.stTabs [aria-selected="true"] { background:var(--border) !important; color:var(--heavy) !important; }

div[data-testid="metric-container"] { background:var(--surface); border:1px solid var(--border);
    border-radius:10px; padding:.9rem; }
div[data-testid="metric-container"] label { color:var(--muted) !important;
    font-family:var(--mono); font-size:.62rem; }
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color:var(--heavy) !important; font-family:var(--mono); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR = "./models"  
SEED      = 42
HEAVY_KEY = "la_baseline_rf"
SWIFT_KEY = "la_baseline_rf_robust_shap"

FEATURE_DESC = {
    "la":"Lines Added","ld":"Lines Deleted","nf":"Files Changed",
    "nd":"Dirs Changed","ns":"Subsystems Changed","ent":"Entropy (Spread)",
    "ndev":"# Developers","age":"Avg File Age (days)","nuc":"Unique Changes",
    "aexp":"Author Exp","arexp":"Author Recent Exp","asexp":"Author Subsys Exp",
    "churn":"Code Churn","la_ld_ratio":"Add/Del Ratio","log_la":"log(Lines Added)",
    "log_ld":"log(Lines Deleted)","log_nf":"log(Files Changed)",
    "log_ndev":"log(# Devs)","log_age":"log(File Age)","log_nuc":"log(Uniq Changes)",
    "ent_x_nf":"Entropy × Files","ndev_x_ent":"Ndev × Entropy",
    "ndev_per_file":"Devs / File","files_per_dir":"Files / Dir",
}
FEATURE_RANGES = {
    "la":(0,2000,10),"ld":(0,2000,5),"nf":(1,100,3),
    "nd":(1,50,1),"ns":(1,20,1),"ent":(0.0,5.0,0.5),
    "ndev":(1,30,1),"age":(0,3000,90),"nuc":(1,200,5),
    "aexp":(0.0,5.0,1.0),"arexp":(0.0,5.0,0.5),"asexp":(0.0,5.0,0.5),
}
DARK = dict(bg="#080d14",surface="#0f1824",border="#1a3352",
            heavy="#00d4ff",swift="#a78bfa",danger="#f87171",
            success="#34d399",warn="#fbbf24",text="#dde6f0",muted="#4a6282")

# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
def _base_clf(model):
    if hasattr(model, "named_steps"):
        return list(model.named_steps.values())[-1]
    return model

#@st.cache_resource
def load_models(model_dir):
    heavy_path = os.path.join(model_dir, f"{HEAVY_KEY}.joblib")
    swift_path = os.path.join(model_dir, f"{SWIFT_KEY}.joblib")
    feat_path  = os.path.join(model_dir, "final_feats.json")
    expl_path  = os.path.join(model_dir, "shap_explainer.joblib")

    if all(os.path.exists(p) for p in [heavy_path, swift_path, feat_path]):
        heavy = joblib.load(heavy_path)
        swift = joblib.load(swift_path)
        with open(feat_path) as f:
            feats = json.load(f)
        h_exp = joblib.load(expl_path) if os.path.exists(expl_path) \
                else shap.TreeExplainer(_base_clf(heavy))
        s_base = _base_clf(swift)
        X_bg   = np.zeros((1, len(feats)))
        try:
            s_exp = shap.LinearExplainer(s_base, X_bg,
                                         feature_perturbation="interventional")
        except Exception:
            s_exp = shap.Explainer(s_base, X_bg)
        return heavy, swift, h_exp, s_exp, feats, False

    # ── Demo fallback ────────────────────────────────────────────────────────
    """np.random.seed(SEED)
    n = 1400
    feats = ["la","ld","nf","nd","ns","ent","ndev","age","nuc","aexp","arexp","asexp"]
    X = np.abs(np.random.randn(n, len(feats)))
    y = ((X[:,0]*0.4 + X[:,2]*0.5 + X[:,5]*0.3 - X[:,9]*0.6
          + np.random.randn(n)*0.5) > 1.0).astype(int)

    heavy = RandomForestClassifier(n_estimators=80, max_features="sqrt",
                                   class_weight="balanced", random_state=SEED)
    heavy.fit(X, y)

    swift = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0,
                                   class_weight="balanced", random_state=SEED))
    ])
    swift.fit(X, y)

    h_exp = shap.TreeExplainer(heavy)
    s_exp = shap.LinearExplainer(
        swift.named_steps["clf"],
        swift.named_steps["scaler"].transform(X[:50]),
        feature_perturbation="interventional"
    )
    return heavy, swift, h_exp, s_exp, feats, True"""


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def engineer(raw: dict, feat_names: list) -> np.ndarray:
    la   = raw.get("la", 0);  ld  = raw.get("ld", 0)
    nf   = max(raw.get("nf", 1), 1)
    nd   = max(raw.get("nd", 1), 1)
    ndev = raw.get("ndev", 1); ent = raw.get("ent", float(np.log1p(nf)))
    full = {
        **raw,
        "churn":la+ld, "la_ld_ratio":la/(la+ld+1e-6),
        "ndev_per_file":ndev/(nf+1e-6), "files_per_dir":nf/nd,
        "log_la":np.log1p(la),  "log_ld":np.log1p(ld),  "log_nf":np.log1p(nf),
        "log_ndev":np.log1p(ndev), "log_age":np.log1p(raw.get("age",30)),
        "log_nuc":np.log1p(raw.get("nuc",nf)),
        "ent_x_nf":ent*nf, "ndev_x_ent":ndev*ent,
    }
    return np.array([full.get(f, 0.0) for f in feat_names])


# ─────────────────────────────────────────────────────────────────────────────
# SHAP HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def shap_2d(raw_sv, n_feats, class_idx=1):
    if isinstance(raw_sv, list):
        arr = np.array(raw_sv[class_idx] if len(raw_sv) > class_idx else raw_sv[-1])
    else:
        arr = np.array(getattr(raw_sv, "values", raw_sv))

    arr = np.squeeze(arr)

    # ✅ FIX: handle (n_features, n_classes)
    if arr.ndim == 2 and arr.shape[0] == n_feats:
        return arr.T  # transpose to (n_classes, n_features)

    if arr.ndim == 2 and arr.shape[1] == n_feats:
        return arr

    if arr.ndim == 3 and arr.shape[2] == n_feats:
        ci = class_idx if arr.shape[1] > class_idx else -1
        return arr[:, ci, :]

    if arr.ndim == 3 and arr.shape[1] == n_feats:
        ci = class_idx if arr.shape[2] > class_idx else -1
        return arr[:, :, ci]

    if arr.ndim == 1 and arr.size == n_feats:
        return arr.reshape(1, -1)

    raise ValueError(f"Cannot parse SHAP shape {arr.shape}")


def shap_1d(explainer, x_vec, n_feats):
    raw = explainer.shap_values(x_vec.reshape(1, -1))
    return shap_2d(raw, n_feats)[0]


def get_base_ev(explainer):
    ev = explainer.expected_value
    if isinstance(ev, (list, tuple, np.ndarray)):
        return float(ev[1] if len(ev) > 1 else ev[0])
    return float(ev)


# ─────────────────────────────────────────────────────────────────────────────
# GITHUB FETCH
# ─────────────────────────────────────────────────────────────────────────────
def fetch_commit(url, token=None):
    parts = url.strip("/").split("/")
    user, repo, sha = parts[3], parts[4], parts[-1]
    headers = {"Authorization": f"token {token}"} if token else {}
    r = requests.get(f"https://api.github.com/repos/{user}/{repo}/commits/{sha}",
                     headers=headers, timeout=10)
    if r.status_code != 200:
        raise ValueError(f"GitHub API {r.status_code}: {r.text[:200]}")
    return r.json()


def commit_to_raw(cjson):
    files = cjson.get("files", [])
    la = sum(f.get("additions", 0) for f in files)
    ld = sum(f.get("deletions",  0) for f in files)
    nf = len(files)
    nd = max(1, len({"/".join(f["filename"].split("/")[:-1]) for f in files}))
    ns = len({f["filename"].split("/")[0] for f in files})
    return {"la":la,"ld":ld,"nf":nf,"nd":nd,"ns":ns,
            "ent":float(np.log1p(nf)),"ndev":1,"age":30.0,
            "nuc":nf,"aexp":1.0,"arexp":0.5,"asexp":0.5}


# ─────────────────────────────────────────────────────────────────────────────
# TEST DATA
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def get_test_data(feat_names, demo_mode):
    if not demo_mode:
        xp = os.path.join(MODEL_DIR, "X_test.npy")
        yp = os.path.join(MODEL_DIR, "y_test.npy")
        if os.path.exists(xp) and os.path.exists(yp):
            return np.load(xp)[:600], np.load(yp)[:600]
    np.random.seed(SEED)
    n = 600; k = len(feat_names)
    X = np.abs(np.random.randn(n, k))
    y = ((X[:,0]*0.4 + X[:,2]*0.5 + X[:,5]*0.3
          - X[:,min(9,k-1)]*0.6 + np.random.randn(n)*0.5) > 1.0).astype(int)
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# PLOT HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _fig(w=9, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(DARK["bg"])
    ax.set_facecolor(DARK["surface"])
    for sp in ax.spines.values(): sp.set_edgecolor(DARK["border"])
    ax.tick_params(colors=DARK["muted"])
    ax.xaxis.label.set_color(DARK["muted"])
    ax.yaxis.label.set_color(DARK["muted"])
    ax.title.set_color(DARK["text"])
    return fig, ax


def plot_waterfall(sv, ev, feat_names, x_vec, color, title):
    contribs = sorted(zip(feat_names, sv, x_vec), key=lambda t: abs(t[1]), reverse=True)[:10]
    labels = [FEATURE_DESC.get(f, f) for f, _, _ in contribs]
    values = [v for _, v, _ in contribs]
    cumul  = np.cumsum([ev] + values)
    bar_colors = [color if v > 0 else "#38bdf8" for v in values]

    fig, ax = _fig(9, 5)
    for i, (lbl, val, col, start) in enumerate(zip(labels, values, bar_colors, cumul[:-1])):
        ax.barh(i, val, left=start, color=col, alpha=0.82, height=0.58)
        ax.text(start + val + 0.001, i, f"{val:+.4f}", va="center",
                color=col, fontsize=7.5, fontfamily="monospace")
    ax.axvline(ev, color=DARK["muted"], linestyle="--", lw=0.8, alpha=0.55)
    ax.axvline(cumul[-1], color=color, linestyle="-", lw=1.3, alpha=0.85)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("SHAP contribution")
    ax.set_title(title, fontsize=9.5, pad=10)
    ax.grid(axis="x", color=DARK["border"], alpha=0.35, lw=0.5)
    plt.tight_layout(pad=1.2)
    return fig


def plot_shap_bar_dual(sv_heavy, sv_swift, feat_names):
    mh  = np.abs(sv_heavy).mean(axis=0)
    ms  = np.abs(sv_swift).mean(axis=0)
    idx = np.argsort(mh)[-12:]
    feats = [FEATURE_DESC.get(feat_names[i], feat_names[i]) for i in idx]
    y = np.arange(len(idx)); w = 0.38
    fig, ax = _fig(10, 6)
    ax.barh(y - w/2, mh[idx], w, label="Heavy (RF)",  color=DARK["heavy"], alpha=0.82)
    ax.barh(y + w/2, ms[idx], w, label="Swift (LR)", color=DARK["swift"], alpha=0.82)
    ax.set_yticks(y); ax.set_yticklabels(feats, fontsize=8)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Global Feature Importance — Heavy vs Swift", fontsize=10)
    ax.legend(fontsize=8, facecolor=DARK["surface"], edgecolor=DARK["border"], labelcolor=DARK["text"])
    ax.grid(axis="x", color=DARK["border"], alpha=0.3, lw=0.5)
    plt.tight_layout(pad=1.2)
    return fig


def plot_roc_dual(h_probs, s_probs, y_true):
    fig, ax = _fig(7, 5)
    for probs, col, label in [
        (h_probs, DARK["heavy"], "Heavy (RF)"),
        (s_probs, DARK["swift"], "Swift (LR)")
    ]:
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{label} — AUC {auc:.3f}", alpha=0.9)
    ax.plot([0,1],[0,1], color=DARK["muted"], lw=0.8, linestyle="--", alpha=0.4)
    ax.fill_between([0,1],[0,1], alpha=0.03, color=DARK["muted"])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Both Models", fontsize=10)
    ax.legend(fontsize=8.5, facecolor=DARK["surface"], edgecolor=DARK["border"], labelcolor=DARK["text"])
    ax.grid(color=DARK["border"], alpha=0.25, lw=0.5)
    plt.tight_layout(pad=1.2)
    return fig


def plot_confusion(y_true, y_pred, color, title):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = _fig(4.5, 3.8)
    sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                cmap=sns.light_palette(color, as_cmap=True),
                linewidths=1, linecolor=DARK["bg"],
                annot_kws={"size":14, "weight":"bold", "color":DARK["bg"]})
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=9.5)
    ax.set_xticklabels(["Clean","Buggy"], color=DARK["muted"])
    ax.set_yticklabels(["Clean","Buggy"], color=DARK["muted"], rotation=0)
    plt.tight_layout(pad=1.1)
    return fig


def plot_threshold_dual(h_probs, s_probs, y_true, cur_t):
    thresholds = np.arange(0.05, 0.96, 0.025)
    h_f1, s_f1 = [], []
    for t in thresholds:
        h_f1.append(f1_score(y_true, (h_probs>=t).astype(int), zero_division=0))
        s_f1.append(f1_score(y_true, (s_probs>=t).astype(int), zero_division=0))
    fig, ax = _fig(9, 4)
    ax.plot(thresholds, h_f1, color=DARK["heavy"], lw=2,  label="Heavy (RF) F1")
    ax.plot(thresholds, s_f1, color=DARK["swift"], lw=2,  label="Swift (LR) F1", linestyle="--")
    ax.axvline(cur_t, color=DARK["danger"], lw=1, linestyle=":", alpha=0.8, label=f"τ = {cur_t:.2f}")
    ax.set_xlabel("Decision Threshold"); ax.set_ylabel("F1 Score")
    ax.set_title("F1 vs Threshold — Both Models", fontsize=10)
    ax.legend(fontsize=8, facecolor=DARK["surface"], edgecolor=DARK["border"], labelcolor=DARK["text"])
    ax.grid(color=DARK["border"], alpha=0.3, lw=0.5)
    plt.tight_layout(pad=1.2)
    return fig


def plot_beeswarm(sv2d, X_df, feat_names, color, title, max_feats=10):
    mean_abs = np.abs(sv2d).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[-max_feats:][::-1]
    fig, ax  = _fig(9, 5.5)
    cmap = plt.cm.RdYlBu_r
    for pi, fi in enumerate(top_idx):
        sv_col = sv2d[:, fi]
        fv     = X_df.iloc[:, fi].values
        fv_n   = (fv - fv.min()) / (np.ptp(fv) + 1e-9)
        jit    = np.random.RandomState(fi).uniform(-0.26, 0.26, len(sv_col))
        ax.scatter(sv_col, [pi + jit[i] for i in range(len(sv_col))],
                   c=fv_n, cmap=cmap, alpha=0.42, s=6, linewidths=0)
    ax.set_yticks(range(len(top_idx)))
    ax.set_yticklabels([FEATURE_DESC.get(feat_names[i], feat_names[i]) for i in top_idx], fontsize=8)
    ax.axvline(0, color=DARK["muted"], lw=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("SHAP value")
    ax.set_title(title, fontsize=9.5)
    ax.grid(axis="x", color=DARK["border"], alpha=0.3, lw=0.5)
    plt.tight_layout(pad=1.2)
    return fig


def plot_perturbation_dual(h_model, s_model, X, y, feat_names, threshold):
    h_base = f1_score(y, (h_model.predict_proba(X)[:,1]>=threshold).astype(int), zero_division=0)
    s_base = f1_score(y, (s_model.predict_proba(X)[:,1]>=threshold).astype(int), zero_division=0)
    h_d, s_d = {}, {}
    for i, feat in enumerate(feat_names):
        Xp = X.copy(); Xp[:, i] = 0.0
        h_d[feat] = h_base - f1_score(y,(h_model.predict_proba(Xp)[:,1]>=threshold).astype(int),zero_division=0)
        s_d[feat] = s_base - f1_score(y,(s_model.predict_proba(Xp)[:,1]>=threshold).astype(int),zero_division=0)
    order = sorted(feat_names, key=lambda f: h_d[f], reverse=True)
    yp = np.arange(len(order)); w = 0.38
    fig, ax = _fig(9, 6)
    ax.barh(yp - w/2, [h_d[f] for f in order], w, color=DARK["heavy"], alpha=0.82, label="Heavy (RF)")
    ax.barh(yp + w/2, [s_d[f] for f in order], w, color=DARK["swift"], alpha=0.82, label="Swift (LR)")
    ax.set_yticks(yp); ax.set_yticklabels([FEATURE_DESC.get(f, f) for f in order], fontsize=8)
    ax.axvline(0, color=DARK["muted"], lw=0.8)
    ax.set_xlabel("F1 Drop when Feature Zeroed Out")
    ax.set_title("Feature Perturbation Sensitivity", fontsize=10)
    ax.legend(fontsize=8, facecolor=DARK["surface"], edgecolor=DARK["border"], labelcolor=DARK["text"])
    ax.grid(axis="x", color=DARK["border"], alpha=0.3, lw=0.5)
    plt.tight_layout(pad=1.2)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL SHAP (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def global_shap(_h_exp, _s_exp, X, feat_names):
    rng = np.random.RandomState(SEED)
    idx = rng.choice(X.shape[0], min(180, X.shape[0]), replace=False)
    Xs  = X[idx]
    sv_h = shap_2d(_h_exp.shap_values(Xs), len(feat_names))
    sv_s = shap_2d(_s_exp.shap_values(Xs), len(feat_names))
    return sv_h, sv_s, Xs


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    heavy, swift, h_exp, s_exp, FEATS, demo_mode = load_models(MODEL_DIR)
    n_feats = len(FEATS)
    X_test, y_test = get_test_data(FEATS, demo_mode)

    # ── HEADER ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="app-header">
        <div class="app-title">🔬 JIT Defect Predictor</div>
        <div class="app-sub">Explainable AI · Just-In-Time Software Defect Prediction</div>
        <div class="badge-row">
            <span class="badge">ApacheJIT Dataset</span>
            <span class="badge">SHAP Explainability</span>
            <span class="badge badge-v">Heavy Model — Random Forest</span>
            <span class="badge badge-v">Swift Model — Logistic Regression</span>
            <span class="badge">Live GitHub Analysis</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if demo_mode:
        st.markdown("""<div class="warn-box">
            ⚠️ <b>Demo Mode</b> — No saved models found. Running on synthetic data.
            Set <code>MODEL_DIR</code> to your <code>DA_III_models</code> folder.
        </div><br>""", unsafe_allow_html=True)

    # ── SIDEBAR ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        active_model = st.radio(
            "Active model for prediction",
            ["🏋️  Heavy — Random Forest", "⚡  Swift — Logistic Regression"],
        )
        use_heavy = "Heavy" in active_model
        threshold = st.slider("Decision Threshold (τ)", 0.10, 0.90, 0.50, 0.05)
        st.markdown("---")
        st.markdown("### 📥 Input Mode")
        input_mode = st.radio("", ["Manual Features", "GitHub URL", "Demo Presets"],
                              label_visibility="collapsed")
        st.markdown("---")
        st.markdown("### 📘 Feature Guide")
        with st.expander("Expand"):
            for k, v in list(FEATURE_DESC.items())[:14]:
                st.markdown(f"**`{k}`** — {v}")

    # ── MODEL CARDS with live scores ──────────────────────────────────────────
    h_probs_t = heavy.predict_proba(X_test)[:, 1]
    s_probs_t = swift.predict_proba(X_test)[:, 1]
    h_f1  = f1_score(y_test,  (h_probs_t>=threshold).astype(int), zero_division=0)
    s_f1  = f1_score(y_test,  (s_probs_t>=threshold).astype(int), zero_division=0)
    h_auc = roc_auc_score(y_test, h_probs_t)
    s_auc = roc_auc_score(y_test, s_probs_t)

    h_active = "active-heavy" if use_heavy  else ""
    s_active = "active-swift" if not use_heavy else ""

    st.markdown(f"""
    <div class="model-cards">
      <div class="model-card {h_active}">
        <span class="mc-tag mc-tag-heavy">{"ACTIVE" if use_heavy else "IDLE"}</span>
        <div class="mc-icon">🏋️</div>
        <div class="mc-name mc-heavy">Heavy Model</div>
        <div class="mc-desc">
          Random Forest &nbsp;·&nbsp; balanced class weights<br>
          <b style="color:#00d4ff">F1 {h_f1:.4f} &nbsp;·&nbsp; AUC {h_auc:.4f}</b>
        </div>
      </div>
      <div class="model-card {s_active}">
        <span class="mc-tag mc-tag-swift">{"ACTIVE" if not use_heavy else "IDLE"}</span>
        <div class="mc-icon">⚡</div>
        <div class="mc-name mc-swift">Swift Model</div>
        <div class="mc-desc">
          Logistic Regression &nbsp;·&nbsp; L2 regularisation<br>
          <b style="color:#a78bfa">F1 {s_f1:.4f} &nbsp;·&nbsp; AUC {s_auc:.4f}</b>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── INPUT PANEL ───────────────────────────────────────────────────────────
    raw_input    = {}
    github_files = []

    if input_mode == "Manual Features":
        st.markdown('<div class="sh">COMMIT FEATURE INPUT</div>', unsafe_allow_html=True)
        manual_feats = [f for f in FEATS if f in FEATURE_RANGES]
        with st.expander("📝 Enter commit metrics", expanded=True):
            cols = st.columns(4)
            for i, feat in enumerate(manual_feats):
                lo, hi, default = FEATURE_RANGES[feat]
                raw_input[feat] = cols[i % 4].number_input(
                    FEATURE_DESC.get(feat, feat),
                    min_value=float(lo), max_value=float(hi),
                    value=float(default),
                    step=1.0 if isinstance(default, int) else 0.1,
                    key=f"inp_{feat}"
                )
        analyze = st.button("🚀 Run Both Models")

    elif input_mode == "GitHub URL":
        st.markdown('<div class="sh">LIVE GITHUB COMMIT ANALYSIS</div>', unsafe_allow_html=True)
        st.markdown("""<div class="info-box">
            Paste any public GitHub commit URL. Metrics are auto-extracted via the
            GitHub API and fed into both models simultaneously.
        </div>""", unsafe_allow_html=True)
        url   = st.text_input("GitHub Commit URL",
                              value="https://github.com/rahulps1000/CineSynth/commit/c2409656d6ddc65ab6c1656fd11d57e5fc6220b2")
        token = st.text_input("GitHub Token (optional)", type="password")
        analyze   = st.button("🔍 Fetch & Analyze")
        raw_input = None

    else:
        st.markdown('<div class="sh">DEMO PRESETS</div>', unsafe_allow_html=True)
        preset = st.selectbox("Preset commit", [
            "High-Risk — Large Sprawling Commit",
            "Medium-Risk — Multi-File Refactor",
            "Low-Risk — Small Bug Fix",
            "Low-Risk — Single File Tweak",
        ])
        presets = {
            "High-Risk — Large Sprawling Commit":  {"la":200,"ld":90,"nf":18,"nd":7,"ns":5,"ent":2.8,"ndev":4,"age":120,"nuc":18,"aexp":0.4,"arexp":0.2,"asexp":0.1},
            "Medium-Risk — Multi-File Refactor":   {"la":80,"ld":60,"nf":8,"nd":4,"ns":3,"ent":1.8,"ndev":2,"age":200,"nuc":8,"aexp":1.2,"arexp":0.8,"asexp":0.6},
            "Low-Risk — Small Bug Fix":            {"la":8,"ld":4,"nf":2,"nd":1,"ns":1,"ent":0.5,"ndev":1,"age":600,"nuc":2,"aexp":2.5,"arexp":1.5,"asexp":1.2},
            "Low-Risk — Single File Tweak":        {"la":3,"ld":2,"nf":1,"nd":1,"ns":1,"ent":0.1,"ndev":1,"age":900,"nuc":1,"aexp":3.0,"arexp":2.0,"asexp":2.0},
        }
        raw_input = presets[preset]
        analyze   = st.button("🚀 Run Both Models")

    # ── PREDICTION ────────────────────────────────────────────────────────────
    if analyze:
        with st.spinner("Inference + SHAP on both models..."):
            try:
                if input_mode == "GitHub URL":
                    cjson        = fetch_commit(url, token if token else None)
                    raw_input    = commit_to_raw(cjson)
                    github_files = [f["filename"] for f in cjson.get("files", [])]
                    st.success(f"✅ Fetched — {len(github_files)} file(s) changed")

                x_vec = engineer(raw_input, FEATS)
                x_2d  = x_vec.reshape(1, -1)

                h_prob = float(heavy.predict_proba(x_2d)[0][1])
                s_prob = float(swift.predict_proba(x_2d)[0][1])
                h_pred = 1 if h_prob >= threshold else 0
                s_pred = 1 if s_prob >= threshold else 0

                # Active-model SHAP
                cur_exp   = h_exp  if use_heavy else s_exp
                cur_ev    = get_base_ev(cur_exp)
                cur_prob  = h_prob if use_heavy else s_prob
                cur_pred  = h_pred if use_heavy else s_pred
                cur_color = DARK["heavy"] if use_heavy else DARK["swift"]
                cur_name  = "Heavy (RF)" if use_heavy else "Swift (LR)"
                sv        = shap_1d(cur_exp, x_vec, n_feats)
                contribs  = sorted(zip(FEATS, sv, x_vec), key=lambda t: abs(t[1]), reverse=True)

                # ── Side-by-side risk boxes ───────────────────────────────────
                st.markdown("---")
                st.markdown('<div class="sh">PREDICTION RESULTS</div>', unsafe_allow_html=True)
                col_h, col_s = st.columns(2)
                for col, prob, pred, label in [
                    (col_h, h_prob, h_pred, "Heavy (RF)"),
                    (col_s, s_prob, s_pred, "Swift (LR)"),
                ]:
                    risk_cls = "risk-box-high" if pred else "risk-box-low"
                    pct_cls  = "risk-pct-high" if pred else "risk-pct-low"
                    verdict  = "⚠️ BUGGY" if pred else "✅ CLEAN"
                    vcol     = DARK["danger"] if pred else DARK["success"]
                    with col:
                        st.markdown(f"""
                        <div class="risk-box {risk_cls}">
                            <div class="risk-tag">Bug Probability</div>
                            <div class="risk-pct {pct_cls}">{prob*100:.1f}%</div>
                            <div class="risk-verdict" style="color:{vcol}">{verdict}</div>
                            <div class="risk-model-tag">{label} · τ = {threshold:.2f}</div>
                        </div>""", unsafe_allow_html=True)

                # Agreement banner
                if h_pred == s_pred:
                    agree_col = DARK["success"] if h_pred == 0 else DARK["danger"]
                    agree_txt = "✦ Both models agree — " + ("CLEAN" if h_pred == 0 else "BUGGY")
                else:
                    agree_col, agree_txt = DARK["warn"], "⚡ Models disagree — manual review recommended"
                st.markdown(f"""<div style="text-align:center;margin:.8rem 0;
                    font-family:'Space Mono',monospace;font-size:.75rem;color:{agree_col}">
                    {agree_txt}</div>""", unsafe_allow_html=True)

                # ── SHAP drivers + recommendations ────────────────────────────
                col_sv, col_rec = st.columns([3, 2])
                with col_sv:
                    st.markdown(f'<div class="sh">SHAP DRIVERS — {cur_name}</div>',
                                unsafe_allow_html=True)
                    max_sv = max(abs(s) for _, s, _ in contribs[:8]) + 1e-9
                    for feat, s, val in contribs[:8]:
                        desc = FEATURE_DESC.get(feat, feat)
                        pct  = abs(s) / max_sv * 100
                        is_p = s > 0
                        st.markdown(f"""
                        <div class="contrib-row">
                          <div class="contrib-feat" title="{feat}">{desc}</div>
                          <div class="contrib-wrap">
                            <div class="{'bar-pos' if is_p else 'bar-neg'}" style="width:{pct:.1f}%"></div>
                          </div>
                          <div class="contrib-num {'num-pos' if is_p else 'num-neg'}">
                            {'↑' if is_p else '↓'}{abs(s):.4f}
                          </div>
                        </div>""", unsafe_allow_html=True)

                with col_rec:
                    st.markdown('<div class="sh">RECOMMENDATIONS</div>', unsafe_allow_html=True)
                    risk_feats = {f for f, s, _ in contribs if s > 0.005}
                    if cur_pred:
                        recs = []
                        if "nf"   in risk_feats or "log_nf"  in risk_feats: recs.append("Split into smaller, focused commits")
                        if "ent"  in risk_feats or "ent_x_nf" in risk_feats: recs.append("High spread — modular review needed")
                        if "ndev" in risk_feats or "ndev_per_file" in risk_feats: recs.append("Multiple devs — sync before merge")
                        if "la"   in risk_feats or "log_la"  in risk_feats: recs.append("Large addition — thorough review")
                        recs.append("🚩 Flag for additional review before merge")
                        for r in recs:
                            st.markdown(f'<div class="rec">⚠️ {r}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="rec rec-safe">✅ Looks clean — standard review applies.</div>',
                                    unsafe_allow_html=True)

                # Files list (GitHub only)
                if github_files:
                    with st.expander(f"📂 Files changed ({len(github_files)})"):
                        for f in github_files[:30]: st.markdown(f"`{f}`")

                # Full feature + SHAP table
                with st.expander("📊 Full feature values + SHAP"):
                    df_display = pd.DataFrame({
                        "Feature": FEATS,
                        "Description": [FEATURE_DESC.get(f, f) for f in FEATS],
                        "Value": [round(float(x_vec[i]), 4) for i in range(n_feats)],
                        "SHAP": [round(float(sv[i]), 5)  for i in range(n_feats)],
                    })
                    st.dataframe(
                        df_display.style.background_gradient(subset=["SHAP"], cmap="RdYlGn"),
                        use_container_width=True
                    )

                # Waterfall
                st.markdown('<div class="sh" style="margin-top:1.4rem">LOCAL SHAP WATERFALL</div>',
                            unsafe_allow_html=True)
                fig_wf = plot_waterfall(
                    sv, cur_ev, FEATS, x_vec, cur_color,
                    f"SHAP Waterfall · {cur_name} · {'Buggy' if cur_pred else 'Clean'} ({cur_prob*100:.1f}%)"
                )
                st.pyplot(fig_wf, use_container_width=True)
                plt.close(fig_wf)

            except Exception as e:
                st.error(f"Error: {e}")

    # ── GLOBAL ANALYSIS TABS ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="sh">GLOBAL ANALYSIS</div>', unsafe_allow_html=True)

    with st.spinner("Computing global SHAP for both models..."):
        sv_h, sv_s, X_sh = global_shap(h_exp, s_exp, X_test, FEATS)
    X_sh_df = pd.DataFrame(X_sh, columns=FEATS)

    tabs = st.tabs([
        "📊 Importance",
        "🌀 Beeswarm",
        "🎯 ROC & Confusion",
        "📈 Threshold F1",
        "🔥 Perturbation",
        "📐 Model Comparison",
    ])

    with tabs[0]:
        st.pyplot(plot_shap_bar_dual(sv_h, sv_s, FEATS), use_container_width=True)

    with tabs[1]:
        t_bee = st.radio("Model", ["Heavy (RF)", "Swift (LR)"],
                         horizontal=True, key="bee_sel")
        sv_sel  = sv_h if "Heavy" in t_bee else sv_s
        col_sel = DARK["heavy"] if "Heavy" in t_bee else DARK["swift"]
        st.pyplot(plot_beeswarm(sv_sel, X_sh_df, FEATS, col_sel,
                                f"Beeswarm — {t_bee}"), use_container_width=True)
        st.markdown("""<div class="info-box">
            Each dot = one commit. X position = SHAP contribution (right → more buggy).
            Color: red = high feature value, blue = low.
        </div>""", unsafe_allow_html=True)

    with tabs[2]:
        h_p = heavy.predict_proba(X_test)[:, 1]
        s_p = swift.predict_proba(X_test)[:, 1]
        col_roc, col_cm_h, col_cm_s = st.columns([2, 1, 1])
        with col_roc:
            st.pyplot(plot_roc_dual(h_p, s_p, y_test), use_container_width=True)
        with col_cm_h:
            st.pyplot(plot_confusion(y_test, (h_p>=threshold).astype(int),
                                     DARK["heavy"], "Heavy (RF)"), use_container_width=True)
        with col_cm_s:
            st.pyplot(plot_confusion(y_test, (s_p>=threshold).astype(int),
                                     DARK["swift"], "Swift (LR)"), use_container_width=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Heavy F1",  f"{f1_score(y_test,(h_p>=threshold).astype(int),zero_division=0):.4f}")
        m2.metric("Heavy AUC", f"{roc_auc_score(y_test,h_p):.4f}")
        m3.metric("Swift F1",  f"{f1_score(y_test,(s_p>=threshold).astype(int),zero_division=0):.4f}")
        m4.metric("Swift AUC", f"{roc_auc_score(y_test,s_p):.4f}")

    with tabs[3]:
        h_p = heavy.predict_proba(X_test)[:, 1]
        s_p = swift.predict_proba(X_test)[:, 1]
        st.pyplot(plot_threshold_dual(h_p, s_p, y_test, threshold), use_container_width=True)

    with tabs[4]:
        with st.spinner("Running perturbation analysis on both models..."):
            st.pyplot(
                plot_perturbation_dual(heavy, swift, X_test, y_test, FEATS, threshold),
                use_container_width=True
            )

    with tabs[5]:
        h_p  = heavy.predict_proba(X_test)[:, 1]
        s_p  = swift.predict_proba(X_test)[:, 1]
        h_pd = (h_p >= threshold).astype(int)
        s_pd = (s_p >= threshold).astype(int)
        metrics_list = ["F1", "AUC", "Precision", "Recall", "Brier"]
        h_vals = [
            f1_score(y_test, h_pd, zero_division=0),
            roc_auc_score(y_test, h_p),
            precision_score(y_test, h_pd, zero_division=0),
            recall_score(y_test, h_pd, zero_division=0),
            brier_score_loss(y_test, h_p),
        ]
        s_vals = [
            f1_score(y_test, s_pd, zero_division=0),
            roc_auc_score(y_test, s_p),
            precision_score(y_test, s_pd, zero_division=0),
            recall_score(y_test, s_pd, zero_division=0),
            brier_score_loss(y_test, s_p),
        ]
        col_h2, col_s2 = st.columns(2)
        for col, vals, label, cls, col_name in [
            (col_h2, h_vals, "Heavy — Random Forest",      "cmp-card cmp-heavy", "val-heavy"),
            (col_s2, s_vals, "Swift — Logistic Regression", "cmp-card cmp-swift", "val-swift"),
        ]:
            with col:
                rows = "".join(
                    f'<div class="cmp-metric-row">'
                    f'<span class="cmp-metric-label">{m}</span>'
                    f'<span class="cmp-metric-val {col_name}">{v:.4f}</span>'
                    f'</div>'
                    for m, v in zip(metrics_list, vals)
                )
                st.markdown(f'<div class="{cls}"><div class="cmp-head">{label}</div>{rows}</div>',
                            unsafe_allow_html=True)

        st.markdown("---")
        winners = []
        for m, h, s in zip(metrics_list, h_vals, s_vals):
            lower_is_better = m == "Brier"
            heavy_wins = (h < s) if lower_is_better else (h > s)
            winners.append("🏋️ Heavy" if heavy_wins else "⚡ Swift")
        comp_df = pd.DataFrame({
            "Metric": metrics_list,
            "Heavy (RF)": [round(v, 4) for v in h_vals],
            "Swift (LR)": [round(v, 4) for v in s_vals],
            "Winner":     winners,
        })
        st.dataframe(comp_df, use_container_width=True)

    # ── FOOTER ───────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center;color:#4a6282;font-size:.7rem;
         font-family:'Space Mono',monospace;padding:.8rem 0">
        JIT Defect Predictor &nbsp;·&nbsp; Heavy (RF) + Swift (LR)
        &nbsp;·&nbsp; SHAP Explainability &nbsp;·&nbsp; ApacheJIT
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
