import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "best_churn_model.joblib"
DATA_PATH = "Telco_customer_churn.xlsx"

DROP_KEYS = {
    "customerid", "count", "country", "state", "city", "zipcode", "latlong",
    "latitude", "longitude", "churnvalue", "churnscore", "cltv", "churnreason",
}

CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENTS = ["Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"]

# ---------- Default values for every widget (stored in session_state) ----------
DEFAULTS = {
    "gender": "Male", "senior": "No", "dependents": "No", "tenure": 12,
    "phone": "Yes", "internet": "Fiber optic",
    "online_security": "No", "online_backup": "No", "device_protection": "No",
    "tech_support": "No", "streaming_tv": "No", "streaming_movies": "No",
    "contract": "Month-to-month", "paperless": "Yes",
    "payment": "Electronic check", "monthly": 70.0,
}

PRESETS = {
    "Custom": {},
    "🆕 New fiber customer": {
        "tenure": 2, "contract": "Month-to-month", "internet": "Fiber optic",
        "monthly": 95.0, "payment": "Electronic check", "paperless": "Yes",
        "online_security": "No", "tech_support": "No", "dependents": "No",
        "senior": "No",
    },
    "🏆 Loyal long-term customer": {
        "tenure": 60, "contract": "Two year", "internet": "DSL",
        "monthly": 55.0, "payment": "Credit card (automatic)", "paperless": "No",
        "online_security": "Yes", "tech_support": "Yes", "dependents": "Yes",
        "senior": "No",
    },
    "💸 Budget phone-only customer": {
        "tenure": 24, "contract": "One year", "internet": "No",
        "monthly": 20.0, "payment": "Mailed check", "paperless": "No",
        "dependents": "No", "senior": "No",
    },
}


def train_model():
    """Backup: agar saved model load na ho (sklearn version alag ho), to data se dobara train karo."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = pd.read_excel(DATA_PATH)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce").fillna(0)
    df = df.dropna(subset=["Churn Label"])
    df = df.drop(columns=[c for c in df.columns if c.replace(" ", "").lower() in DROP_KEYS])
    y = df["Churn Label"].map({"Yes": 1, "No": 0})
    X = pd.get_dummies(df.drop(columns=["Churn Label"]), drop_first=True)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))
    model.fit(X_train, y_train)
    return model


@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return train_model()


def build_features(raw, feature_names):
    """Form ke answers ko wahi columns dena jo model ne training mein dekhe the."""
    row = {}
    for col in feature_names:
        if col in raw:
            row[col] = float(raw[col])
        elif "_" in col:
            base, value = col.split("_", 1)
            row[col] = 1.0 if str(raw.get(base)) == value else 0.0
        else:
            row[col] = 0.0
    return pd.DataFrame([row])[list(feature_names)]


def risk_level(prob):
    if prob < 0.35:
        return "Low", "#16a34a", "🟢"
    if prob < 0.60:
        return "Medium", "#f59e0b", "🟠"
    return "High", "#dc2626", "🔴"


def top_factors(model, X, n=6):
    """Logistic regression ke liye: har feature ne risk ko kitna upar/neeche kiya."""
    try:
        scaler, clf = model[0], model[-1]
        if not hasattr(clf, "coef_"):
            return None
        xs = scaler.transform(X)[0]
        contrib = pd.Series(clf.coef_[0] * xs, index=X.columns)
        contrib = contrib[contrib.abs() > 1e-6]
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(n)
        labels = []
        for col in top.index:
            val = X.iloc[0][col]
            if "_" in col:
                base, cat = col.split("_", 1)
                labels.append(f"{base}: {cat}" if val >= 0.5 else f"{base} is not {cat}")
            else:
                labels.append(f"{col} ({val:.0f})")
        top.index = labels
        return top.sort_values()
    except Exception:
        return None


def apply_preset():
    values = PRESETS.get(st.session_state["preset"], {})
    for k, v in values.items():
        st.session_state[k] = v


def inject_css():
    st.markdown("""
    <style>
      .block-container {padding-top: 2rem; max-width: 1150px;}
      .hero {
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
        padding: 1.4rem 1.6rem; border-radius: 18px; color: white;
        box-shadow: 0 8px 24px rgba(79,70,229,.25);
      }
      .hero h1 {margin: 0; font-size: 2rem; color: white;}
      .hero p {margin: .35rem 0 0 0; opacity: .92;}
      .card {
        background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.22);
        border-radius: 16px; padding: 1.1rem 1.2rem; margin-bottom: .8rem;
      }
      .score {font-size: 3.2rem; font-weight: 800; line-height: 1;}
      .badge {
        display: inline-block; padding: .25rem .8rem; border-radius: 999px;
        color: white; font-weight: 700; font-size: .9rem; margin-top: .5rem;
      }
      .meter {
        position: relative; height: 14px; border-radius: 999px; margin: 1.1rem 0 .4rem 0;
        background: linear-gradient(90deg, #16a34a 0%, #f59e0b 50%, #dc2626 100%);
      }
      .marker {
        position: absolute; top: -6px; width: 6px; height: 26px; border-radius: 4px;
        background: #111; border: 2px solid white; transform: translateX(-50%);
        transition: left .4s ease;
      }
      .meter-labels {display: flex; justify-content: space-between; font-size: .75rem; opacity: .7;}
      div[data-testid="stTabs"] button {font-weight: 600;}
    </style>
    """, unsafe_allow_html=True)


def info_content():
    st.markdown("### 📉 About this app")
    st.markdown(
        "**Customer Churn Predictor** estimates how likely a telecom customer is to "
        "cancel their service (*churn*), so a business can act before they leave.\n\n"
        "**How it works**\n"
        "1. You enter a customer's profile, services and billing details.\n"
        "2. A Scikit-learn model trained on the IBM Telco dataset scores the customer.\n"
        "3. You get a churn risk score, a risk level and the factors behind it.\n\n"
        "**Risk levels**\n"
        "- 🟢 Low: below 35%\n"
        "- 🟠 Medium: 35% to 60%\n"
        "- 🔴 High: above 60%\n\n"
        "**Note:** the model uses class balancing to catch more churners, so the score "
        "is a *relative risk indicator*, not an exact probability. "
        "Partner and multiple lines are set to No by default.\n\n"
        "**Built with:** Python, Scikit-learn, Streamlit  \n"
        "**Dataset:** IBM Telco Customer Churn  \n"
        "**Code:** github.com/muskan-singh17/customer-churn-prediction"
    )


def main():
    st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")
    inject_css()

    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)

    model = load_model()
    feature_names = list(model.feature_names_in_)

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("⚡ Quick profiles")
        st.selectbox("Load an example customer", list(PRESETS.keys()),
                     key="preset", on_change=apply_preset)
        st.caption("Pick a preset to auto-fill the form, then tweak any value. "
                   "The prediction updates live.")
        st.divider()
        st.markdown("**Tip:** try switching the contract type and watch the risk change in "
                    "the *What-if* section.")

    # ---------------- Header with ℹ️ top right ----------------
    left, right = st.columns([12, 1])
    with left:
        st.markdown(
            '<div class="hero"><h1>📉 Customer Churn Predictor</h1>'
            '<p>Spot customers who are about to leave, and see why, in real time.</p></div>',
            unsafe_allow_html=True)
    with right:
        if hasattr(st, "popover"):
            with st.popover("ℹ️"):
                info_content()
        else:
            with st.expander("ℹ️"):
                info_content()

    st.write("")
    form_col, result_col = st.columns([1.25, 1], gap="large")

    # ---------------- Inputs ----------------
    with form_col:
        st.subheader("Customer details")
        tab_profile, tab_services, tab_billing = st.tabs(
            ["👤 Profile", "📡 Services", "💳 Billing"])

        with tab_profile:
            a, b = st.columns(2)
            with a:
                st.selectbox("Gender", ["Male", "Female"], key="gender")
                st.selectbox("Senior Citizen", ["No", "Yes"], key="senior")
            with b:
                st.selectbox("Dependents", ["No", "Yes"], key="dependents")
            st.slider("Tenure (months)", 0, 72, key="tenure",
                      help="How long the customer has been with the company.")

        with tab_services:
            a, b = st.columns(2)
            with a:
                st.selectbox("Phone Service", ["Yes", "No"], key="phone")
            with b:
                st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], key="internet")

            if st.session_state["internet"] == "No":
                st.info("No internet service, so add-ons like security, backup and "
                        "streaming don't apply.")
            else:
                st.markdown("**Add-ons**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.selectbox("Online Security", ["No", "Yes"], key="online_security")
                    st.selectbox("Streaming TV", ["No", "Yes"], key="streaming_tv")
                with c2:
                    st.selectbox("Online Backup", ["No", "Yes"], key="online_backup")
                    st.selectbox("Streaming Movies", ["No", "Yes"], key="streaming_movies")
                with c3:
                    st.selectbox("Device Protection", ["No", "Yes"], key="device_protection")
                    st.selectbox("Tech Support", ["No", "Yes"], key="tech_support")

        with tab_billing:
            a, b = st.columns(2)
            with a:
                st.selectbox("Contract", CONTRACTS, key="contract")
                st.selectbox("Paperless Billing", ["Yes", "No"], key="paperless")
            with b:
                st.selectbox("Payment Method", PAYMENTS, key="payment")
                st.number_input("Monthly Charges", min_value=15.0, max_value=130.0,
                                step=1.0, key="monthly")

    # ---------------- Build model input ----------------
    s = st.session_state
    no_internet = s["internet"] == "No"

    def addon(key):
        return "No internet service" if no_internet else s[key]

    raw = {
        "Gender": s["gender"], "Senior Citizen": s["senior"],
        "Partner": "No",  # removed from UI, default value
        "Dependents": s["dependents"], "Tenure Months": s["tenure"],
        "Phone Service": s["phone"],
        "Multiple Lines": "No phone service" if s["phone"] == "No" else "No",  # removed from UI
        "Internet Service": s["internet"],
        "Online Security": addon("online_security"),
        "Online Backup": addon("online_backup"),
        "Device Protection": addon("device_protection"),
        "Tech Support": addon("tech_support"),
        "Streaming TV": addon("streaming_tv"),
        "Streaming Movies": addon("streaming_movies"),
        "Contract": s["contract"], "Paperless Billing": s["paperless"],
        "Payment Method": s["payment"], "Monthly Charges": s["monthly"],
        "Total Charges": s["tenure"] * s["monthly"],
    }

    X = build_features(raw, feature_names)
    prob = float(model.predict_proba(X)[0][1])
    prob = min(max(prob, 0.0), 1.0)
    level, color, dot = risk_level(prob)

    # ---------------- Result ----------------
    with result_col:
        st.subheader("Live prediction")
        st.markdown(f"""
        <div class="card">
          <div style="opacity:.7;font-size:.85rem;">CHURN RISK SCORE</div>
          <div class="score" style="color:{color};">{prob * 100:.1f}%</div>
          <span class="badge" style="background:{color};">{dot} {level} risk</span>
          <div class="meter"><div class="marker" style="left:{prob * 100:.1f}%;"></div></div>
          <div class="meter-labels"><span>0%</span><span>Low</span><span>Medium</span>
          <span>High</span><span>100%</span></div>
        </div>
        """, unsafe_allow_html=True)

        if level == "High":
            st.warning("This customer is likely to leave. Consider a retention offer, "
                       "for example a discount on a yearly contract.")
        elif level == "Medium":
            st.info("Moderate risk. Keep an eye on this customer and check in with them.")
        else:
            st.success("Low risk. This customer is likely to stay.")

    # ---------------- Insights row: factors + what-if side by side ----------------
    st.divider()
    f_col, w_col = st.columns(2, gap="large")

    with f_col:
        st.subheader("📊 Why this score?")
        factors = top_factors(model, X)
        if factors is not None and len(factors) > 0:
            st.caption("Red bars push churn risk up, green bars pull it down.")
            factor_df = pd.DataFrame({
                "Raises risk": factors.clip(lower=0),
                "Lowers risk": factors.clip(upper=0),
            })
            st.bar_chart(factor_df, horizontal=True, height=300,
                         color=["#dc2626", "#16a34a"])
        else:
            st.caption("The factor breakdown is available for the Logistic Regression model.")

    with w_col:
        st.subheader("🔮 What-if: contract type")
        what_if = {}
        for c in CONTRACTS:
            r = dict(raw)
            r["Contract"] = c
            p = float(model.predict_proba(build_features(r, feature_names))[0][1])
            what_if[c] = min(max(p, 0.0), 1.0) * 100

        st.caption("How the risk changes if this customer were on a different contract.")
        st.bar_chart(pd.Series(what_if, name="Churn risk (%)"), height=300)

        best = min(what_if, key=what_if.get)
        current = what_if[s["contract"]]
        saving = current - what_if[best]
        m1, m2 = st.columns(2)
        m1.metric("Current contract risk", f"{current:.1f}%")
        if best != s["contract"] and saving > 0.5:
            m2.metric(f"Best: {best}", f"{what_if[best]:.1f}%",
                      delta=f"-{saving:.1f} pts", delta_color="inverse")
            st.caption(f"Moving this customer to a **{best}** contract could reduce "
                       "their risk the most.")
        else:
            st.caption("The current contract is already the lowest-risk option.")

    st.caption("The model uses class balancing to catch more churners, so the score is a "
               "relative risk indicator, not an exact probability. "
               "Dataset: IBM Telco Customer Churn. "
               "Code: github.com/muskan-singh17/customer-churn-prediction")


if __name__ == "__main__":
    main()
