"""
Customer Churn Predictor - Streamlit app
Run locally : streamlit run app.py
Needs       : best_churn_model.joblib (and Telco_customer_churn.xlsx as a backup) in the same folder.
"""

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "best_churn_model.joblib"
DATA_PATH = "Telco_customer_churn.xlsx"

# Columns jo training mein hataye gaye the (ID, location aur leakage columns)
DROP_KEYS = {
    "customerid", "count", "country", "state", "city", "zipcode", "latlong",
    "latitude", "longitude", "churnvalue", "churnscore", "cltv", "churnreason",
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
        if col in raw:                      # number wale columns (Tenure, charges)
            row[col] = float(raw[col])
        else:                               # one-hot wale columns, jaise "Contract_Two year"
            base, value = col.split("_", 1)
            row[col] = 1.0 if str(raw.get(base)) == value else 0.0
    return pd.DataFrame([row])[list(feature_names)]


def risk_level(prob):
    if prob < 0.35:
        return "Low", "green"
    if prob < 0.60:
        return "Medium", "orange"
    return "High", "red"


def main():
    st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")
    st.title("📉 Customer Churn Predictor")
    st.write("Enter a telecom customer's details to estimate how likely they are to leave. "
             "Built with Python, Scikit-learn and Streamlit.")

    model = load_model()
    feature_names = list(model.feature_names_in_)

    st.subheader("Customer details")
    c1, c2 = st.columns(2)

    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Monthly Charges", min_value=15.0, max_value=130.0,
                                  value=70.0, step=1.0)

    with c2:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        if phone == "Yes":
            multiple = st.selectbox("Multiple Lines", ["No", "Yes"])
        else:
            multiple = "No phone service"
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        if internet == "No":
            online_security = online_backup = device_protection = "No internet service"
            tech_support = streaming_tv = streaming_movies = "No internet service"
        else:
            online_security = st.selectbox("Online Security", ["No", "Yes"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"])

    raw = {
        "Gender": gender, "Senior Citizen": senior, "Partner": partner,
        "Dependents": dependents, "Tenure Months": tenure, "Phone Service": phone,
        "Multiple Lines": multiple, "Internet Service": internet,
        "Online Security": online_security, "Online Backup": online_backup,
        "Device Protection": device_protection, "Tech Support": tech_support,
        "Streaming TV": streaming_tv, "Streaming Movies": streaming_movies,
        "Contract": contract, "Paperless Billing": paperless,
        "Payment Method": payment, "Monthly Charges": monthly,
        "Total Charges": tenure * monthly,   # approx: tenure x monthly
    }

    if st.button("Predict churn risk", type="primary"):
        prob = float(model.predict_proba(build_features(raw, feature_names))[0][1])
        level, color = risk_level(prob)

        st.subheader("Result")
        st.metric("Churn risk score", f"{prob * 100:.1f}%")
        st.progress(min(max(prob, 0.0), 1.0))
        st.markdown(f"Risk level: **:{color}[{level}]**")

        if level == "High":
            st.warning("This customer is likely to leave. Consider a retention offer, "
                       "for example a discount on a yearly contract.")
        elif level == "Medium":
            st.info("Moderate risk. Keep an eye on this customer and check in with them.")
        else:
            st.success("Low risk. This customer is likely to stay.")

    st.caption("The model uses class balancing to catch more churners, so the score is a "
               "relative risk indicator, not an exact probability. "
               "Dataset: IBM Telco Customer Churn. "
               "Code: github.com/muskan-singh17/customer-churn-prediction")


if __name__ == "__main__":
    main()
