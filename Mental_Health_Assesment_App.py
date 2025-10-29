
# 0) Setup UI and close any stale apps
!pip -q install gradio==4.44.0
import gradio as gr
gr.close_all()

# 1) Imports & light config
import os, re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score, accuracy_score

warnings.filterwarnings("ignore")

# ---- Configuration ----
CSV_PATH     = "Student_Mental_health.csv"
LABEL_COLS   = ["depression", "anxiety", "panic_attack"]
NUMERIC_COLS = ["age"]
AGE_RANGE    = (16, 60)

RENAME_MAP = {
    "Choose your gender": "gender",
    "Age": "age",
    "What is your course?": "course",
    "Your current year of Study": "year_of_study",
    "What is your CGPA?": "cgpa",
    "Marital status": "marital_status",
    "Do you have Depression?": "depression",
    "Do you have Anxiety?": "anxiety",
    "Do you have Panic attack?": "panic_attack",
    "Did you seek any specialist for a treatment?": "sought_specialist",
}

ALLOWED = {
    "gender": None,
    "year_of_study": None,
    "cgpa": ["0.00 - 1.99","2.00 - 2.49","2.50 - 2.99","3.00 - 3.49","3.50 - 4.00"],
    "marital_status": ["Yes","No"],
    "sought_specialist": ["Yes","No"],
}

# ---------- helpers ----------
def _norm_year(v: str) -> str:
    m = re.search(r'(\d)', str(v or ""), flags=re.I)
    return f"Year {m.group(1)}" if m else "Year 1"

def _unique_order(seq):
    seen = set(); out = []
    for x in seq:
        if x not in seen:
            seen.add(x); out.append(x)
    return out

# ---------- data loading ----------
def _ensure_csv_present(path: str):
    if not os.path.exists(path):
        try:
            from google.colab import files
            print(f"📄 Please upload {path}")
            files.upload()
        except Exception:
            pass
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found after upload.")

def load_dataset(path: str) -> pd.DataFrame:
    _ensure_csv_present(path)
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=RENAME_MAP)
    df = df.replace({"?": np.nan})
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = df[c].astype(str).str.strip()
    for c in LABEL_COLS:
        df[c] = (
            df[c].astype(str).str.strip().str.lower()
              .map({"yes":1,"no":0}).fillna(0).astype(int)
        )
    return df

def infer_allowed(df: pd.DataFrame):
    allowed = dict(ALLOWED)
    if allowed.get("gender") is None and "gender" in df.columns:
        vals = (df["gender"].dropna().astype(str).str.strip().str.title().tolist())
        vals = _unique_order([v for v in ["Male","Female","Other"] if v in vals]) or ["Male","Female"]
        allowed["gender"] = vals
    if allowed.get("year_of_study") is None and "year_of_study" in df.columns:
        yrs = [_norm_year(x) for x in df["year_of_study"].dropna().tolist()]
        yrs = _unique_order([y for y in [f"Year {i}" for i in range(1,5)] if y in yrs]) or [f"Year {i}" for i in range(1,5)]
        allowed["year_of_study"] = yrs
    return allowed

# ---------- validation ----------
def validate_inputs(d, allowed):
    required = ["gender","age","course","year_of_study","cgpa","marital_status","sought_specialist"]
    miss = [k for k in required if k not in d]
    if miss: raise ValueError(f"Missing fields: {miss}")

    lo, hi = AGE_RANGE
    try:
        age = int(d["age"])
    except:
        raise ValueError("age must be an integer.")
    if not (lo <= age <= hi): raise ValueError(f"age must be in [{lo},{hi}]")
    d["age"] = age

    d["course"] = (str(d["course"]) or "").strip() or "Engineering"
    d["year_of_study"] = _norm_year(d["year_of_study"])
    for k in ["gender","year_of_study","cgpa","marital_status","sought_specialist"]:
        d[k] = str(d[k]).strip()
        opts = allowed.get(k)
        if opts and d[k] not in opts:
            raise ValueError(f"{k} must be one of {opts}; got {d[k]}")
    return d

def probability_to_band(p: float) -> str:
    if p < 0.33: return "Low"
    if p < 0.66: return "Medium"
    return "High"

# ---------- train model ----------
df = load_dataset(CSV_PATH)
ALLOWED_INFERRED = infer_allowed(df)
drop_cols = ["Timestamp"] + LABEL_COLS
feature_cols = [c for c in df.columns if c not in drop_cols]
X, y = df[feature_cols], df[LABEL_COLS]

stratify_col = y["depression"] if y["depression"].nunique() > 1 else None
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=stratify_col)

numeric = [c for c in feature_cols if c in NUMERIC_COLS]
categorical = [c for c in feature_cols if c not in numeric]
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), categorical)
])
clf = MultiOutputClassifier(LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=300, random_state=42))
model = Pipeline([("prep", pre), ("clf", clf)])
model.fit(Xtr, ytr)

# ---------- helpers ----------
def predict_probabilities(model, row_dict):
    row = pd.DataFrame([row_dict])
    Xp = model.named_steps["prep"].transform(row)
    proba_list = model.named_steps["clf"].predict_proba(Xp)
    probs = [float(pp[:,1][0]) for pp in proba_list]
    return {"depression": probs[0], "anxiety": probs[1], "panic_attack": probs[2]}

def _default(opts, prefer=None):
    return prefer if (prefer in opts) else (opts[0] if opts else None)

def _risk_badge(band: str) -> str:
    color = {"Low":"#16a34a","Medium":"#f59e0b","High":"#dc2626"}.get(band, "#475569")
    return f"<span class='badge' style='background:{color};color:#fff;padding:4px 12px;border-radius:999px'>{band}</span>"

def _conf_bar(prob: float, band: str) -> str:
    pct = max(0, min(100, int(round(prob*100))))
    color = {"Low":"#16a34a","Medium":"#f59e0b","High":"#dc2626"}[band]
    return (
        "<div class='pct-wrap'>"
        f"  <div class='progress-track' style='border-color:{color}'>"
        f"    <div style='height:100%;width:{pct}%;background:{color};transition:width .3s ease'></div>"
        "  </div>"
        f"  <span class='pct-pill' style='background:{color};color:#fff'>{pct}%</span>"
        "</div>"
    )

def _plot_probs(prob_map):
    fig, ax = plt.subplots(figsize=(5.0,3.0))
    names, vals = list(prob_map.keys()), [prob_map[k] for k in prob_map]
    ax.bar(names, vals, color=["#16a34a","#f59e0b","#dc2626"])
    ax.set_ylim(0,1); ax.set_ylabel("Probability (0–1)")
    for i,v in enumerate(vals):
        ax.text(i, min(0.97, v+0.03), f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig

def predict_ui(gender, age, course, year, cgpa, marital, specialist):
    try:
        data = validate_inputs({
            "gender": gender, "age": age, "course": course,
            "year_of_study": year, "cgpa": cgpa,
            "marital_status": marital, "sought_specialist": specialist
        }, ALLOWED_INFERRED)
        probs = predict_probabilities(model, data)
        rows, prob_map = [], {}
        for label, key in [("Depression","depression"), ("Anxiety","anxiety"), ("Panic Attack","panic_attack")]:
            p = probs[key]; b = probability_to_band(p)
            rows.append(
                f"<tr><td class='cell-strong'>{label}</td>"
                f"<td style='text-align:center'>{_risk_badge(b)}</td>"
                f"<td style='width:65%'>{_conf_bar(p,b)}</td>"
                f"<td class='num' style='text-align:right'>{p:.2f}</td></tr>"
            )
            prob_map[label] = p
        html = (
            "<div class='result-card'>"
            "<div class='title'>Results</div>"
            "<table><thead><tr><th style='text-align:left'>Condition</th>"
            "<th>Band</th><th>Confidence</th><th style='text-align:right'>Prob</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
            "<div class='result-note'><em>Educational prototype — not a medical device.</em></div></div>"
        )
        fig = _plot_probs(prob_map)
        return html, fig, ""
    except Exception as e:
        return "<div>❌ Could not compute results.</div>", None, f"❌ {type(e).__name__}: {e}"

# ---------- UI ----------
with gr.Blocks(
    title="Student Mental Health — Oxford Demo Edition",
    theme=gr.themes.Soft(),
    css="""
:root {
  --card-bg:#ffffff;
  --text:#0b1220;
  --muted:#4b5563;
  --track:#e5e7eb;
  --border:#6b7280;
  --thead-bg:#f3f4f6;
  --row-alt:#fafafa;
  --accent:#2563eb;
}
@media (prefers-color-scheme: dark) {
  :root {
    --card-bg:#0b1220;
    --text:#f8fafc;
    --muted:#cbd5e1;
    --track:#1e293b;
    --border:#475569;
    --thead-bg:#1f2937;
    --row-alt:#111827;
    --accent:#60a5fa;
  }
}
.result-card {
  border:2px solid var(--border);
  border-radius:14px;
  padding:16px;
  background:var(--card-bg);
  color:var(--text);
}
.result-card .title {
  font-weight:900;
  margin-bottom:14px;
  font-size:20px;
  color:var(--accent);
}
.result-card table {
  width:100%;
  border-collapse:separate;
  border-spacing:0;
}
.result-card thead th {
  background:var(--thead-bg);
  color:var(--text);
  font-weight:800;
  font-size:15px;
  border-bottom:2px solid var(--border);
  padding:12px 10px;
  text-align:left;
}
.result-card tbody td {
  padding:12px 10px;
  border-bottom:1px solid var(--border);
  font-size:15px;
  color:var(--text);
}
.result-card tbody tr:nth-child(odd) { background:var(--row-alt); }
.result-note {
  margin-top:10px;
  color:var(--muted);
  font-size:12px;
  font-style:italic;
}
.cell-strong {
  font-weight:700;
  color:var(--text)!important;
}
.num {
  font-variant-numeric:tabular-nums;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
  color:var(--text)!important;
}
.pct-wrap {
  display:flex;
  align-items:center;
  gap:10px;
}
.progress-track {
  height:16px;
  width:100%;
  background:var(--track);
  border-radius:999px;
  border:2px solid var(--border);
  overflow:hidden;
}
.pct-pill {
  min-width:48px;
  text-align:center;
  padding:3px 10px;
  border-radius:999px;
  font-weight:800;
  font-size:12px;
  color:#fff;
}
.badge {
  font-weight:800;
}

"""
) as demo:
    gr.Markdown("## 🧠 Student Mental Health Predictor — By Akshit Parmar")
    gr.Markdown("_Predicts **Depression / Anxiety / Panic Attack** risks._")

    with gr.Row():
        with gr.Column(scale=1, min_width=360):
            gender = gr.Dropdown(ALLOWED_INFERRED["gender"], label="Gender")
            age    = gr.Slider(16, 60, value=20, step=1, label="Age")
            course = gr.Textbox(value="Engineering", label="Course")
            year   = gr.Dropdown(ALLOWED_INFERRED["year_of_study"], value="Year 2", label="Year of Study")
            cgpa   = gr.Dropdown(ALLOWED["cgpa"], value="3.00 - 3.49", label="CGPA Range")
            marital= gr.Dropdown(ALLOWED["marital_status"], value="No", label="Marital Status")
            spec   = gr.Dropdown(ALLOWED["sought_specialist"], value="No", label="Sought Specialist")
            btn_predict = gr.Button("Predict", variant="primary")

        with gr.Column(scale=1, min_width=420):
            out_html = gr.HTML()
            out_plot = gr.Plot()
            out_err  = gr.Markdown()

    btn_predict.click(predict_ui,
                      [gender, age, course, year, cgpa, marital, spec],
                      [out_html, out_plot, out_err])

demo.launch(share=True, inbrowser=True, debug=True)
