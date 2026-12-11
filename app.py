from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------------
# APP CONFIGURATION
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "coconut_GTMAC_CCD_30runs.csv"
FEATURES = ["pH", "Adsorbent_dose_g_per_100mL", "Initial_fluoride_mg_L", "Contact_time_min"]
TARGET = "Observed_removal_percent"

st.set_page_config(page_title="FluoroLab | Adsorption Intelligence", page_icon="🧪", layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------
# VISUAL STYLE
# ------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f8fc; }
[data-testid="stSidebar"] { background: #10243a; }
[data-testid="stSidebar"] * { color: #eef5fb !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 4px; }
.hero { background: linear-gradient(120deg,#10243a 0%,#164e63 58%,#0f766e 100%); padding: 30px 34px; border-radius: 20px; color: white; margin-bottom: 22px; }
.hero h1 { font-family: 'Manrope',sans-serif; font-size: 2.1rem; line-height: 1.15; margin: 0 0 8px 0; color: white; }
.hero p { color: #d7e9f0; font-size: 1rem; margin: 0; }
.eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 700; color: #75d6c5; margin-bottom: 10px; }
.section-title { font-family: 'Manrope',sans-serif; color: #10243a; font-size: 1.35rem; font-weight: 800; margin: 12px 0 4px 0; }
.muted { color: #64748b; font-size: .91rem; }
.info-card { background: white; border: 1px solid #e4ebf2; border-radius: 15px; padding: 18px 20px; min-height: 112px; box-shadow: 0 3px 14px rgba(16,36,58,.035); }
.info-card .label { color: #64748b; font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.info-card .value { color: #10243a; font-family: 'Manrope',sans-serif; font-size: 1.65rem; font-weight: 800; margin-top: 5px; }
.info-card .sub { color: #718096; font-size: .78rem; margin-top: 2px; }
.notice { background: #fff8e8; border: 1px solid #f5d99b; color: #704d12; border-radius: 12px; padding: 14px 16px; font-size: .9rem; }
.success-note { background: #eaf8f4; border: 1px solid #b7e6d8; color: #155e52; border-radius: 12px; padding: 14px 16px; font-size: .9rem; }
div.stButton > button[kind="primary"] { background: #0f766e; border: 0; border-radius: 10px; font-weight: 700; padding: .65rem 1.2rem; }
div.stButton > button[kind="primary"]:hover { background: #115e59; }
hr { border-color: #e4ebf2; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# DATA + MODEL
# ------------------------------------------------------------
@st.cache_data

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def build_models():
    return {
        "Polynomial Ridge (degree 2)": make_pipeline(PolynomialFeatures(degree=2, include_bias=False), StandardScaler(), Ridge(alpha=1.0)),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, max_depth=4, min_samples_leaf=2, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=2, random_state=42),
        "Support Vector Regression": make_pipeline(StandardScaler(), SVR(C=10, epsilon=2.0, kernel="rbf")),
    }


@st.cache_resource

def train_and_evaluate():
    data = load_data()
    X, y = data[FEATURES], data[TARGET]
    rows, cv_preds, fitted = [], {}, {}
    loo = LeaveOneOut()
    for name, model in build_models().items():
        pred = cross_val_predict(model, X, y, cv=loo)
        cv_preds[name] = pred
        rows.append({"Model": name, "LOOCV MAE": mean_absolute_error(y, pred), "LOOCV RMSE": mean_squared_error(y, pred) ** 0.5, "LOOCV R²": r2_score(y, pred)})
        model.fit(X, y)
        fitted[name] = model
    metrics = pd.DataFrame(rows).sort_values("LOOCV MAE").reset_index(drop=True)
    best_name = metrics.iloc[0]["Model"]
    return metrics, fitted, cv_preds, best_name


def metric_card(label, value, sub=""):
    st.markdown(f'<div class="info-card"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def hero(kicker, title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

try:
    data = load_data()
    metrics, fitted_models, cv_predictions, best_model_name = train_and_evaluate()
except Exception as exc:
    st.error(f"Could not load or train the model: {exc}")
    st.stop()

best_model = fitted_models[best_model_name]

# ------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("<div style='font-family:Manrope;font-size:1.35rem;font-weight:800;color:white'>🧪 FluoroLab</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#9fb8c9;font-size:.78rem;margin:3px 0 22px 0'>ADSORPTION INTELLIGENCE PLATFORM</div>", unsafe_allow_html=True)
    page = st.radio("NAVIGATION", [
        "Overview", "Predict removal", "Smart Optimiser", "Material library",
        "Material comparison", "Explainable AI", "Adsorption visualiser",
        "Explore dataset", "Model performance"
    ], label_visibility="visible")
    st.markdown("---")
    st.markdown("<div style='font-size:.75rem;color:#9fb8c9'>CURRENT MODEL SCOPE</div>", unsafe_allow_html=True)
    st.markdown("**GTMAC-modified coconut fibre**")
    st.caption("30 CCD observations · 4 process inputs")
    st.markdown("---")
    st.caption("Research prototype · Verify predictions experimentally")

# ------------------------------------------------------------
# OVERVIEW
# ------------------------------------------------------------
if page == "Overview":
    hero("RESEARCH DASHBOARD  /  FLUORIDE ADSORPTION", "Understand. Predict. Optimise.", "An interactive machine-learning workspace for exploring fluoride removal by functionalised biomass adsorbents.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Training observations", f"{len(data)}", "Coconut-fibre CCD runs")
    with c2: metric_card("Input variables", "4", "Process conditions")
    with c3: metric_card("Best model", best_model_name.replace(" (degree 2)", ""), "Selected by lowest LOOCV MAE")
    with c4: metric_card("Removal range", f"{data[TARGET].min():.1f}–{data[TARGET].max():.1f}%", "Observed in training data")
    st.markdown("<div class='section-title'>Your research workspace</div>", unsafe_allow_html=True)
    st.markdown("<div class='muted'>Move from experimental data to model evaluation and prediction.</div>", unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        st.markdown("""
        <div class="info-card"><div class="label">01 · Prediction studio</div><div class="value">Test conditions</div><div class="sub">Enter pH, dosage, fluoride concentration and contact time to estimate removal for the supported material.</div></div>
        <br><div class="info-card"><div class="label">02 · Data explorer</div><div class="value">Find patterns</div><div class="sub">Inspect the 30 experimental observations and visualise how process variables relate to removal.</div></div>
        """, unsafe_allow_html=True)
    with b:
        st.markdown("""
        <div class="info-card"><div class="label">03 · Model evaluation</div><div class="value">Compare algorithms</div><div class="sub">Review Leave-One-Out cross-validation metrics and actual-versus-predicted performance.</div></div>
        <br><div class="info-card"><div class="label">04 · Material library</div><div class="value">Capture chemistry</div><div class="sub">Organise biomass composition and surface descriptors for future material-aware model development.</div></div>
        """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='notice'><b>Important model boundary:</b> The current model was trained only on GTMAC-modified coconut fibre using four process variables. Cellulose, hemicellulose, lignin, pectin, ash and surface properties are not yet model inputs. Predictions for other materials are therefore not supported.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# PREDICTION
# ------------------------------------------------------------
elif page == "Predict removal":
    hero("PREDICTION STUDIO", "Estimate fluoride removal", "Adjust the experimental conditions and explore the model response.")
    st.markdown("<div class='success-note'><b>Supported material:</b> GTMAC-modified coconut fibre. The model prediction is restricted to the experimental ranges shown below.</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>1. Select your adsorbent</div>", unsafe_allow_html=True)
    material = st.selectbox("Adsorbent material", ["GTMAC-modified coconut fibre", "Other biomass / adsorbent (research entry only)"])
    if material != "GTMAC-modified coconut fibre":
        st.warning("A material-specific prediction cannot be generated for this selection. The training data contain only GTMAC-modified coconut fibre. You can still record descriptors in the Material library section.")
    st.markdown("<div class='section-title'>2. Process conditions</div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        ph = st.slider("Solution pH", 2.0, 7.0, 4.5, 0.1, help="Training range: pH 2–7")
        dose = st.slider("Adsorbent dosage (g / 100 mL)", 0.1, 1.0, 0.55, 0.01, help="Training range: 0.1–1.0 g/100 mL")
    with right:
        fluoride = st.slider("Initial fluoride concentration (mg/L)", 2.0, 70.0, 36.0, 1.0, help="Training range: 2–70 mg/L")
        contact = st.slider("Contact time (minutes)", 30, 180, 105, 1, help="Training range: 30–180 minutes")
    st.markdown("<div class='section-title'>3. Material descriptors (record only)</div>", unsafe_allow_html=True)
    st.caption("These fields are for research documentation. They do not currently affect the prediction because the model has not been trained with material descriptors.")
    with st.expander("Add biomass composition and surface chemistry", expanded=False):
        m1, m2, m3 = st.columns(3)
        with m1:
            cellulose = st.number_input("Cellulose (wt%)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            hemicellulose = st.number_input("Hemicellulose (wt%)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            lignin = st.number_input("Lignin (wt%)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
        with m2:
            pectin = st.number_input("Pectin (wt%)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            ash = st.number_input("Ash (wt%)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            bet = st.number_input("BET surface area (m²/g)", min_value=0.0, value=0.0, step=0.1)
        with m3:
            phpzc = st.number_input("pHpzc", min_value=0.0, max_value=14.0, value=0.0, step=0.1)
            zeta = st.number_input("Zeta potential (mV)", min_value=-200.0, max_value=200.0, value=0.0, step=0.5)
            gtmac = st.number_input("GTMAC / quaternary ammonium loading (mmol/g)", min_value=0.0, value=0.0, step=0.01)
        st.caption("Enter 0 only if you intentionally mean zero; otherwise leave unreported properties blank in the research dataset rather than assuming values.")
    if st.button("⚡ Predict fluoride removal", type="primary", use_container_width=True):
        if material != "GTMAC-modified coconut fibre":
            st.error("Prediction withheld: no validated model for this material yet.")
        else:
            row = pd.DataFrame([{"pH": ph, "Adsorbent_dose_g_per_100mL": dose, "Initial_fluoride_mg_L": fluoride, "Contact_time_min": contact}])
            prediction = float(np.clip(best_model.predict(row)[0], 0, 100))
            st.markdown("---")
            st.markdown("<div class='section-title'>Prediction result</div>", unsafe_allow_html=True)
            r1, r2 = st.columns([1, 1.5])
            with r1:
                st.metric("Estimated fluoride removal", f"{prediction:.2f}%")
                st.caption(f"Model: {best_model_name}")
            with r2:
                fig = go.Figure(go.Indicator(mode="gauge+number", value=prediction, number={"suffix":"%","font":{"size":34}}, gauge={"axis":{"range":[0,100]},"bar":{"color":"#0f766e"},"bgcolor":"white","steps":[{"range":[0,50],"color":"#edf2f7"},{"range":[50,80],"color":"#d7f0eb"},{"range":[80,100],"color":"#b7e6d8"}]}))
                fig.update_layout(height=230, margin=dict(l=20,r=20,t=20,b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
            st.info("This is a model estimate, not a guaranteed experimental result. Confirm it with laboratory validation, especially near the edges of the training range.")
            record = {"Material": material, "pH": ph, "Dosage_g_per_100mL": dose, "Initial_fluoride_mg_L": fluoride, "Contact_time_min": contact, "Predicted_removal_percent": prediction, "Cellulose_wt_percent": cellulose, "Hemicellulose_wt_percent": hemicellulose, "Lignin_wt_percent": lignin, "Pectin_wt_percent": pectin, "Ash_wt_percent": ash, "BET_m2_g": bet, "pHpzc": phpzc, "Zeta_potential_mV": zeta, "GTMAC_loading_mmol_g": gtmac}
            st.download_button("Download this prediction record (CSV)", pd.DataFrame([record]).to_csv(index=False).encode("utf-8"), file_name="fluoride_prediction_record.csv", mime="text/csv")

# ------------------------------------------------------------
# DATA EXPLORER
# ------------------------------------------------------------
elif page == "Explore dataset":
    hero("EXPERIMENTAL DATA", "Explore the CCD dataset", "Inspect the original 30-run dataset and discover relationships between process conditions and fluoride removal.")
    f1, f2 = st.columns([1, 2])
    with f1:
        selected_x = st.selectbox("Choose x-axis variable", FEATURES, format_func=lambda x: {"pH":"Solution pH", "Adsorbent_dose_g_per_100mL":"Adsorbent dosage (g/100 mL)", "Initial_fluoride_mg_L":"Initial fluoride (mg/L)", "Contact_time_min":"Contact time (min)"}[x])
    with f2:
        st.caption("Target: observed fluoride removal (%)")
    fig = px.scatter(data, x=selected_x, y=TARGET, color="pH", size_max=12, hover_data=["Run", *FEATURES], color_continuous_scale="Tealgrn", labels={selected_x:selected_x.replace("_"," "), TARGET:"Observed removal (%)"})
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", height=430)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("<div class='section-title'>Raw experimental observations</div>", unsafe_allow_html=True)
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button("Download original dataset", data.to_csv(index=False).encode("utf-8"), "coconut_GTMAC_CCD_30runs.csv", "text/csv")

# ------------------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------------------
elif page == "Model performance":
    hero("MODEL VALIDATION", "Compare model performance", "Algorithms are evaluated using Leave-One-Out Cross-Validation (LOOCV) on the 30 experimental observations.")
    st.markdown(f"<div class='success-note'><b>Selected model:</b> {best_model_name} — selected because it has the lowest LOOCV MAE among the evaluated algorithms.</div>", unsafe_allow_html=True)
    st.dataframe(metrics.style.format({"LOOCV MAE":"{:.3f}","LOOCV RMSE":"{:.3f}","LOOCV R²":"{:.3f}"}), use_container_width=True, hide_index=True)
    figm = px.bar(metrics, x="Model", y="LOOCV MAE", color="Model", text_auto=".2f", title="Cross-validation error (lower is better)")
    figm.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(figm, use_container_width=True)
    pred = cv_predictions[best_model_name]
    actual = data[TARGET].to_numpy()
    fig2 = px.scatter(x=actual, y=pred, labels={"x":"Observed removal (%)","y":"LOOCV predicted removal (%)"}, title="Observed vs cross-validated predicted removal")
    lo, hi = min(actual.min(), pred.min())-2, max(actual.max(), pred.max())+2
    fig2.add_trace(go.Scatter(x=[lo,hi], y=[lo,hi], mode="lines", name="Ideal prediction", line=dict(dash="dash", color="#0f766e")))
    fig2.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown("<div class='notice'><b>Interpretation caution:</b> LOOCV evaluates prediction within this small, single-material dataset. It does not demonstrate transferability to other biomasses, modification chemistries or water matrices.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# MATERIAL LIBRARY
# ------------------------------------------------------------
elif page == "Material library":
    hero("MATERIAL INTELLIGENCE", "Build the material library", "Capture biomass composition and surface chemistry as the foundation for a future material-aware model.")
    st.markdown("<div class='notice'><b>Research status:</b> These descriptors are not inputs to the currently trained ML model. They are being collected for future feature engineering and model expansion.</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Material descriptor categories</div>", unsafe_allow_html=True)
    rows = [
        ["Bulk composition", "Cellulose, hemicellulose, lignin, pectin, ash", "wt%"],
        ["Surface area and porosity", "BET surface area, pore volume, average pore diameter", "m²/g, cm³/g, nm"],
        ["Surface charge", "pHpzc, zeta potential", "pH, mV"],
        ["Surface chemistry", "Hydroxyl, carboxyl, phenolic, carbonyl and other identified groups", "FTIR / XPS evidence"],
        ["Modification", "GTMAC loading, nitrogen content, quaternary ammonium density, degree of substitution", "mmol/g, wt%, %"],
        ["Physical properties", "Particle size, moisture content, bulk density", "µm, wt%, g/cm³"],
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Category","Suggested descriptors","Units / evidence"]), use_container_width=True, hide_index=True)
    st.markdown("<div class='section-title'>Add a material record</div>", unsafe_allow_html=True)
    with st.form("material_form"):
        name = st.text_input("Material name", placeholder="e.g., GTMAC-modified coconut fibre")
        treatment = st.text_input("Pretreatment / modification", placeholder="e.g., alkali pretreatment followed by GTMAC modification")
        x1, x2, x3 = st.columns(3)
        with x1:
            c = st.number_input("Cellulose (wt%)", 0.0, 100.0, 0.0)
            h = st.number_input("Hemicellulose (wt%)", 0.0, 100.0, 0.0)
            l = st.number_input("Lignin (wt%)", 0.0, 100.0, 0.0)
        with x2:
            p = st.number_input("Pectin (wt%)", 0.0, 100.0, 0.0)
            a = st.number_input("Ash (wt%)", 0.0, 100.0, 0.0)
            b = st.number_input("BET area (m²/g)", 0.0, 100000.0, 0.0)
        with x3:
            z = st.number_input("pHpzc", 0.0, 14.0, 0.0)
            q = st.number_input("Zeta potential (mV)", -200.0, 200.0, 0.0)
            g = st.number_input("Quaternary ammonium loading (mmol/g)", 0.0, 1000.0, 0.0)
        source = st.text_input("Source / DOI / paper reference", placeholder="Add citation so values can be traced")
        missing_note = st.text_input("Notes on missing or uncertain values", placeholder="e.g., pectin not reported")
        submitted = st.form_submit_button("Save material record", type="primary")
    if submitted:
        if not name.strip():
            st.error("Please enter a material name.")
        else:
            rec = {"Material":name,"Pretreatment_or_modification":treatment,"Cellulose_wt_percent":c,"Hemicellulose_wt_percent":h,"Lignin_wt_percent":l,"Pectin_wt_percent":p,"Ash_wt_percent":a,"BET_m2_g":b,"pHpzc":z,"Zeta_potential_mV":q,"Quaternary_ammonium_loading_mmol_g":g,"Source":source,"Notes":missing_note}
            out = BASE_DIR / "material_library_entries.csv"
            new = pd.DataFrame([rec])
            if out.exists(): new = pd.concat([pd.read_csv(out),new],ignore_index=True)
            new.to_csv(out,index=False)
            st.success(f"Saved {name} to material_library_entries.csv")
    lib_path = BASE_DIR / "material_library_entries.csv"
    if lib_path.exists():
        st.markdown("<div class='section-title'>Saved entries</div>", unsafe_allow_html=True)
        lib = pd.read_csv(lib_path)
        st.dataframe(lib, use_container_width=True, hide_index=True)
        st.download_button("Download material library (CSV)", lib.to_csv(index=False).encode("utf-8"), "material_library_entries.csv", "text/csv")


# ------------------------------------------------------------
# SMART ADSORPTION OPTIMISER
# ------------------------------------------------------------
elif page == "Smart Optimiser":
    hero("DECISION SUPPORT", "Smart adsorption optimiser", "Search the validated experimental domain for promising operating conditions.")
    st.markdown("<div class='notice'><b>Scope:</b> This optimiser uses the current GTMAC-modified coconut-fibre model only. It searches within the original CCD ranges; it does not establish a true global optimum or guarantee laboratory performance.</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        target_removal = st.slider("Desired fluoride removal (%)", 50, 99, 90, 1)
        fluoride_fixed = st.number_input("Initial fluoride concentration (mg/L)", min_value=2.0, max_value=70.0, value=36.0, step=1.0)
    with c2:
        objective = st.selectbox("Optimisation objective", ["Maximum predicted removal", "Meet target with minimum dosage", "Balanced removal, dosage and time"])
        result_count = st.selectbox("Number of suggestions", [5, 10, 15], index=1)
    st.caption("Search bounds: pH 2–7; dosage 0.1–1.0 g/100 mL; contact time 30–180 min.")
    if st.button("Find promising conditions", type="primary", use_container_width=True):
        grid = pd.DataFrame([
            (phv, dosev, fluoride_fixed, timev)
            for phv in np.linspace(2, 7, 11)
            for dosev in np.linspace(0.1, 1.0, 11)
            for timev in np.linspace(30, 180, 11)
        ], columns=FEATURES)
        grid["Predicted_removal_percent"] = np.clip(best_model.predict(grid[FEATURES]), 0, 100)
        feasible = grid[grid["Predicted_removal_percent"] >= target_removal].copy()
        if objective == "Maximum predicted removal":
            ranked = grid.sort_values("Predicted_removal_percent", ascending=False)
            explanation = "Ranked by highest predicted removal."
        elif objective == "Meet target with minimum dosage":
            pool = feasible if not feasible.empty else grid
            ranked = pool.sort_values(["Adsorbent_dose_g_per_100mL", "Contact_time_min", "Predicted_removal_percent"], ascending=[True, True, False])
            explanation = "Among target-meeting candidates, lower dosage is prioritised, followed by shorter time. If none meet the target, the best available candidates are shown."
        else:
            pool = feasible if not feasible.empty else grid
            pool = pool.copy()
            removal_scaled = (pool["Predicted_removal_percent"] - pool["Predicted_removal_percent"].min()) / max(pool["Predicted_removal_percent"].max() - pool["Predicted_removal_percent"].min(), 1e-9)
            dose_scaled = (pool["Adsorbent_dose_g_per_100mL"] - 0.1) / 0.9
            time_scaled = (pool["Contact_time_min"] - 30) / 150
            pool["Decision_score"] = removal_scaled - 0.25*dose_scaled - 0.25*time_scaled
            ranked = pool.sort_values("Decision_score", ascending=False)
            explanation = "A transparent heuristic balances higher predicted removal against lower dosage and shorter time. It is a decision aid, not an economic or environmental life-cycle optimisation."
        ranked = ranked.head(result_count).reset_index(drop=True)
        st.session_state["optimiser_results"] = ranked
        st.session_state["optimiser_explanation"] = explanation
        st.session_state["optimiser_target"] = target_removal
    if "optimiser_results" in st.session_state:
        ranked = st.session_state["optimiser_results"]
        st.markdown("<div class='section-title'>Recommended candidate conditions</div>", unsafe_allow_html=True)
        if (ranked["Predicted_removal_percent"] >= st.session_state["optimiser_target"]).any():
            st.success(f"At least one searched candidate meets the {st.session_state['optimiser_target']}% target.")
        else:
            st.warning("No searched candidate met the target. Showing the best available candidates in the allowed domain.")
        st.caption(st.session_state["optimiser_explanation"])
        display = ranked.rename(columns={"pH":"pH", "Adsorbent_dose_g_per_100mL":"Dosage (g/100 mL)", "Initial_fluoride_mg_L":"Initial fluoride (mg/L)", "Contact_time_min":"Time (min)", "Predicted_removal_percent":"Predicted removal (%)"})
        st.dataframe(display.style.format({"pH":"{:.2f}", "Dosage (g/100 mL)":"{:.2f}", "Initial fluoride (mg/L)":"{:.1f}", "Time (min)":"{:.0f}", "Predicted removal (%)":"{:.2f}"}), use_container_width=True, hide_index=True)
        fig = px.scatter(ranked, x="Adsorbent_dose_g_per_100mL", y="Predicted_removal_percent", color="Contact_time_min", size="pH", hover_data=FEATURES, color_continuous_scale="Tealgrn", labels={"Adsorbent_dose_g_per_100mL":"Dosage (g/100 mL)", "Predicted_removal_percent":"Predicted removal (%)", "Contact_time_min":"Contact time (min)"}, title="Trade-off between dosage and predicted removal")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download candidate conditions (CSV)", ranked.to_csv(index=False).encode("utf-8"), "fluorolab_optimiser_candidates.csv", "text/csv")

# ------------------------------------------------------------
# MATERIAL COMPARISON
# ------------------------------------------------------------
elif page == "Material comparison":
    hero("MATERIAL INTELLIGENCE", "Compare adsorbent characteristics", "Compare reported material descriptors without assuming that composition alone determines fluoride-removal performance.")
    lib_path = BASE_DIR / "material_library_entries.csv"
    if not lib_path.exists():
        st.info("Your material library is empty. Add material records in the Material library page first, then return here to compare them.")
        st.markdown("**Suggested descriptors:** cellulose, hemicellulose, lignin, pectin, ash, BET area, pHpzc, zeta potential and quaternary-ammonium loading.")
    else:
        lib = pd.read_csv(lib_path)
        if len(lib) < 2:
            st.info("Add at least two material records in Material library to enable comparison.")
        else:
            names = lib["Material"].astype(str).tolist()
            selected = st.multiselect("Select materials to compare", names, default=names[:min(3, len(names))])
            subset = lib[lib["Material"].isin(selected)].copy()
            numeric_candidates = [
                ("Cellulose_wt_percent", "Cellulose (wt%)"),
                ("Hemicellulose_wt_percent", "Hemicellulose (wt%)"),
                ("Lignin_wt_percent", "Lignin (wt%)"),
                ("Pectin_wt_percent", "Pectin (wt%)"),
                ("Ash_wt_percent", "Ash (wt%)"),
                ("BET_m2_g", "BET area (m²/g)"),
                ("pHpzc", "pHpzc"),
                ("Zeta_potential_mV", "Zeta potential (mV)"),
                ("Quaternary_ammonium_loading_mmol_g", "Quaternary ammonium loading (mmol/g)"),
            ]
            available = [(col, label) for col, label in numeric_candidates if col in subset.columns and subset[col].notna().any()]
            if selected and available:
                chosen_labels = st.multiselect("Properties to display", [x[1] for x in available], default=[x[1] for x in available[:5]])
                chosen_cols = [col for col, label in available if label in chosen_labels]
                if chosen_cols:
                    chart_df = subset[["Material"] + chosen_cols].melt(id_vars="Material", var_name="Property", value_name="Reported value")
                    label_map = dict(available)
                    chart_df["Property"] = chart_df["Property"].map(label_map)
                    fig = px.bar(chart_df, x="Property", y="Reported value", color="Material", barmode="group", title="Reported material-property comparison", color_discrete_sequence=px.colors.qualitative.Set2)
                    fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True)
                st.dataframe(subset, use_container_width=True, hide_index=True)
                st.download_button("Download selected comparison data", subset.to_csv(index=False).encode("utf-8"), "material_comparison.csv", "text/csv")
            elif selected:
                st.warning("No numeric descriptors are available in the selected records yet. Enter measured values in the Material library.")
            st.markdown("<div class='notice'><b>Scientific caution:</b> The chart compares reported material properties only. It does not rank fluoride adsorption capacity or removal efficiency. Missing values should remain missing, and values from different analytical methods should be checked before direct comparison.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# EXPLAINABLE AI
# ------------------------------------------------------------
elif page == "Explainable AI":
    hero("MODEL INTERPRETABILITY", "Understand the model", "Explore global feature importance and local what-if sensitivity for the current four-input model.")
    st.markdown("<div class='notice'><b>Interpretation boundary:</b> The current model has only four process inputs and 30 observations. These analyses are exploratory associations/sensitivities, not proof of causation or chemical mechanism.</div>", unsafe_allow_html=True)
    from sklearn.inspection import permutation_importance
    st.markdown("<div class='section-title'>Global feature importance</div>", unsafe_allow_html=True)
    st.caption("Permutation importance measures how much the fitted model's training score worsens when one input column is shuffled. With a small dataset, treat this as an exploratory diagnostic.")
    try:
        perm = permutation_importance(best_model, data[FEATURES], data[TARGET], n_repeats=30, random_state=42, scoring="neg_mean_absolute_error")
        imp = pd.DataFrame({"Feature": FEATURES, "Importance (MAE increase)": perm.importances_mean, "Std. deviation": perm.importances_std}).sort_values("Importance (MAE increase)", ascending=True)
        pretty = {"pH":"Solution pH", "Adsorbent_dose_g_per_100mL":"Adsorbent dosage", "Initial_fluoride_mg_L":"Initial fluoride concentration", "Contact_time_min":"Contact time"}
        imp["Feature"] = imp["Feature"].map(pretty)
        fig = px.bar(imp, x="Importance (MAE increase)", y="Feature", orientation="h", error_x="Std. deviation", title="Exploratory permutation importance", color="Importance (MAE increase)", color_continuous_scale="Tealgrn")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(imp.sort_values("Importance (MAE increase)", ascending=False), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.warning(f"Could not calculate permutation importance: {exc}")
    st.markdown("<div class='section-title'>Local what-if sensitivity</div>", unsafe_allow_html=True)
    st.caption("Choose one operating point. The app changes one variable at a time while holding the others constant and shows the change in model output.")
    a, b = st.columns(2)
    with a:
        local_ph = st.slider("pH for local explanation", 2.0, 7.0, 4.5, 0.1, key="explain_ph")
        local_dose = st.slider("Dosage (g/100 mL)", 0.1, 1.0, 0.55, 0.01, key="explain_dose")
    with b:
        local_f = st.slider("Initial fluoride (mg/L)", 2.0, 70.0, 36.0, 1.0, key="explain_f")
        local_t = st.slider("Contact time (min)", 30, 180, 105, 1, key="explain_t")
    base_row = pd.DataFrame([[local_ph, local_dose, local_f, local_t]], columns=FEATURES)
    base_prediction = float(np.clip(best_model.predict(base_row)[0], 0, 100))
    deltas = []
    steps = {"pH": 0.5, "Adsorbent_dose_g_per_100mL": 0.1, "Initial_fluoride_mg_L": 5.0, "Contact_time_min": 15.0}
    bounds = {"pH": (2,7), "Adsorbent_dose_g_per_100mL": (0.1,1.0), "Initial_fluoride_mg_L": (2,70), "Contact_time_min": (30,180)}
    for feature in FEATURES:
        low, high = bounds[feature]
        delta = steps[feature]
        low_row, high_row = base_row.copy(), base_row.copy()
        low_row.loc[0, feature] = max(low, base_row.loc[0, feature] - delta)
        high_row.loc[0, feature] = min(high, base_row.loc[0, feature] + delta)
        low_pred = float(np.clip(best_model.predict(low_row)[0], 0, 100))
        high_pred = float(np.clip(best_model.predict(high_row)[0], 0, 100))
        deltas.append({"Feature": feature, "Lower setting prediction (%)": low_pred, "Current prediction (%)": base_prediction, "Higher setting prediction (%)": high_pred, "Change across tested step (percentage points)": high_pred-low_pred})
    local = pd.DataFrame(deltas)
    local["Feature"] = local["Feature"].map({"pH":"Solution pH", "Adsorbent_dose_g_per_100mL":"Adsorbent dosage", "Initial_fluoride_mg_L":"Initial fluoride concentration", "Contact_time_min":"Contact time"})
    st.metric("Prediction at selected operating point", f"{base_prediction:.2f}%")
    fig = px.bar(local, x="Feature", y="Change across tested step (percentage points)", color="Change across tested step (percentage points)", color_continuous_scale="RdYlGn", title="Local one-variable-at-a-time sensitivity")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(local, use_container_width=True, hide_index=True)
    st.caption("The local chart reports model sensitivity around the selected point. It is not a causal effect estimate; interactions between variables are not isolated by this one-at-a-time analysis.")

# ------------------------------------------------------------
# INTERACTIVE ADSORPTION VISUALISER
# ------------------------------------------------------------
elif page == "Adsorption visualiser":
    hero("PROCESS EXPLORER", "Interactive adsorption visualiser", "Explore predicted response surfaces and a conceptual view of fluoride interaction with positively charged adsorbent sites.")
    st.markdown("<div class='section-title'>Predicted response surface</div>", unsafe_allow_html=True)
    st.caption("The surface is generated by the current coconut-fibre model. Two variables vary; the other two are held constant. It is a model visualisation, not a molecular simulation.")
    labels = {"pH":"Solution pH", "Adsorbent_dose_g_per_100mL":"Dosage (g/100 mL)", "Initial_fluoride_mg_L":"Initial fluoride (mg/L)", "Contact_time_min":"Contact time (min)"}
    x_choice = st.selectbox("X-axis variable", FEATURES, index=0, format_func=lambda x: labels[x], key="surface_x")
    y_options = [f for f in FEATURES if f != x_choice]
    y_choice = st.selectbox("Y-axis variable", y_options, index=0, format_func=lambda x: labels[x], key="surface_y")
    fixed = {}
    fixed_cols = st.columns(2)
    for i, feature in enumerate([f for f in FEATURES if f not in [x_choice, y_choice]]):
        with fixed_cols[i]:
            if feature == "pH": fixed[feature] = st.slider("Fixed pH", 2.0, 7.0, 4.5, 0.1, key="fix_ph")
            elif feature == "Adsorbent_dose_g_per_100mL": fixed[feature] = st.slider("Fixed dosage (g/100 mL)", 0.1, 1.0, 0.55, 0.01, key="fix_dose")
            elif feature == "Initial_fluoride_mg_L": fixed[feature] = st.slider("Fixed initial fluoride (mg/L)", 2.0, 70.0, 36.0, 1.0, key="fix_f")
            elif feature == "Contact_time_min": fixed[feature] = st.slider("Fixed contact time (min)", 30, 180, 105, 1, key="fix_time")
    ranges = {"pH":(2,7), "Adsorbent_dose_g_per_100mL":(0.1,1.0), "Initial_fluoride_mg_L":(2,70), "Contact_time_min":(30,180)}
    x_vals = np.linspace(*ranges[x_choice], 26)
    y_vals = np.linspace(*ranges[y_choice], 26)
    mesh_x, mesh_y = np.meshgrid(x_vals, y_vals)
    surface_rows = pd.DataFrame({f: np.full(mesh_x.size, fixed.get(f, 0.0)) for f in FEATURES})
    surface_rows[x_choice] = mesh_x.ravel()
    surface_rows[y_choice] = mesh_y.ravel()
    surface_z = np.clip(best_model.predict(surface_rows[FEATURES]), 0, 100).reshape(mesh_x.shape)
    fig3d = go.Figure(data=[go.Surface(x=mesh_x, y=mesh_y, z=surface_z, colorscale="Teal", colorbar={"title":"Removal (%)"})])
    fig3d.update_layout(title="Model-predicted fluoride removal surface", scene={"xaxis_title":labels[x_choice], "yaxis_title":labels[y_choice], "zaxis_title":"Predicted removal (%)"}, height=620, margin=dict(l=0,r=0,t=50,b=0))
    st.plotly_chart(fig3d, use_container_width=True)
    contour = go.Figure(data=go.Contour(x=x_vals, y=y_vals, z=surface_z, colorscale="Tealgrn", contours={"showlabels":True}, colorbar={"title":"Removal (%)"}))
    contour.update_layout(title="Top-view contour map", xaxis_title=labels[x_choice], yaxis_title=labels[y_choice], height=430)
    st.plotly_chart(contour, use_container_width=True)
    st.markdown("<div class='section-title'>Conceptual fluoride adsorption mechanism</div>", unsafe_allow_html=True)
    st.caption("Simplified illustration of electrostatic attraction / anion exchange at quaternary-ammonium functional sites. It is conceptual and not to scale.")
    mech = go.Figure()
    mech.add_shape(type="rect", x0=0.5, y0=0.5, x1=9.5, y1=2.0, fillcolor="#d9eee9", line_color="#0f766e")
    mech.add_annotation(x=5, y=1.25, text="Functionalised biomass surface", showarrow=False, font=dict(size=17, color="#164e63"))
    for x in [1.5, 3.5, 6.5, 8.5]:
        mech.add_trace(go.Scatter(x=[x], y=[2.5], mode="markers+text", text=["N⁺(CH₃)₃"], textposition="top center", marker=dict(size=24, color="#0f766e", symbol="circle"), showlegend=False, hovertemplate="Quaternary ammonium site<extra></extra>"))
        mech.add_annotation(x=x, y=2.15, ax=x, ay=3.2, text="", showarrow=True, arrowhead=2, arrowcolor="#0f766e", arrowsize=1.2)
    mech.add_trace(go.Scatter(x=[1.5,3.5,6.5,8.5], y=[3.35,3.35,3.35,3.35], mode="markers+text", text=["F⁻","F⁻","F⁻","F⁻"], textposition="top center", marker=dict(size=18, color="#f59e0b", symbol="diamond"), name="Fluoride ions"))
    mech.update_layout(xaxis=dict(visible=False, range=[0,10]), yaxis=dict(visible=False, range=[0,4.5]), height=360, title="Conceptual electrostatic attraction", plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=50,b=10))
    st.plotly_chart(mech, use_container_width=True)
    st.markdown("<div class='notice'><b>Mechanistic note:</b> Positively charged quaternary-ammonium groups can attract fluoride anions. The exact contribution of electrostatic attraction, ion exchange and other interactions must be supported by material-specific characterisation and experimental evidence.</div>", unsafe_allow_html=True)

st.markdown("---")
st.caption("FluoroLab · Research prototype · Model scope and data provenance should accompany every reported prediction.")
