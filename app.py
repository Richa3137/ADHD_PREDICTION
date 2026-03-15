import streamlit as st
import numpy as np
import joblib

# load models
rf_model = joblib.load("random_forest_model.pkl")
xgb_model = joblib.load("xgboost_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="ADHD Prediction Dashboard")

# session state
if "page" not in st.session_state:
    st.session_state.page = "login"


# ---------- LOGIN PAGE ----------

if st.session_state.page == "login":

    st.title("ADHD Prediction Dashboard")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):

        if username == "admin" and password == "1234":
            st.session_state.page = "form"
        else:
            st.error("Invalid login")


# ---------- PATIENT FORM ----------

elif st.session_state.page == "form":

    st.title("Patient Information")

    age = st.number_input("Age", 5, 80)
    sex = st.selectbox("Sex", ["Male", "Female"])

    mean_hr = st.number_input("Mean Heart Rate")
    std_hr = st.number_input("HRV Std")
    max_hr = st.number_input("Max HR")
    min_hr = st.number_input("Min HR")

    mean_act = st.number_input("Mean Activity")
    std_act = st.number_input("Activity Std")
    max_act = st.number_input("Max Activity")
    min_act = st.number_input("Min Activity")

    model_choice = st.selectbox(
        "Select Model",
        ["Random Forest", "XGBoost"]
    )

    if st.button("Predict ADHD"):

        sex_val = 1 if sex == "Male" else 0

        data = np.array([[
            age,
            sex_val,
            mean_hr,
            std_hr,
            max_hr,
            min_hr,
            mean_act,
            std_act,
            max_act,
            min_act
        ]])

        data_scaled = scaler.transform(data)

        if model_choice == "Random Forest":
            model = rf_model
        else:
            model = xgb_model

        prediction = model.predict(data_scaled)
        probability = model.predict_proba(data_scaled)[0][1]

        st.session_state.prediction = prediction
        st.session_state.prob = probability
        st.session_state.page = "result"


# ---------- RESULT PAGE ----------

elif st.session_state.page == "result":

    st.title("ADHD Prediction Result")

    prob = st.session_state.prob

    st.write("ADHD Probability:", round(prob * 100, 2), "%")

    st.progress(prob)

    if st.session_state.prediction[0] == 1:

        st.error("High ADHD Risk Detected")

        st.write("""
Recommended actions:

• Maintain regular sleep schedule  
• Reduce screen time  
• Increase physical exercise  
• Practice focus training / mindfulness  
• Consult a mental health professional
        """)

    else:

        st.success("Low ADHD Risk")

    if st.button("New Prediction"):
        st.session_state.page = "form"