import streamlit as st
import joblib

# Load the model and scaler
model = joblib.load("linear_regression_model.pkl")
scaler = joblib.load("scaler.pkl")

# Page config
st.set_page_config(page_title="Student Score Predictor", page_icon="📘", layout="centered")

# Custom CSS for styling
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #6dd5fa, #2980b9);
}
.main {
    background-color: rgba(255, 255, 255, 0.8);
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.2);
}
h1 {
    color: #2C3E50;
    text-align: center;
    font-weight: 800;
}
label {
    font-size: 18px !important;
    font-weight: bold !important;
}
.stButton button {
    background-color: #2980b9 !important;
    color: white !important;
    font-size: 18px;
    width: 100%;
    border-radius: 10px;
    padding: 10px;
}
.stButton button:hover {
    background-color: #1f618d !important;
}
</style>
""", unsafe_allow_html=True)

# UI Title
st.title("🎓 MetaBrains Student Score Predictor")

st.write("Enter the number of study hours to estimate your test score 📊")

# Input
hours = st.number_input("Hours Studied", min_value=0.0, step=0.5, format="%.1f")

# Predict button
if st.button("🔮 Predict Score"):
    try:
        data = [[hours]]
        scaled_data = scaler.transform(data)
        prediction = model.predict(scaled_data)
        
        st.success(f"✅ **Predicted Test Score: {prediction[0]:.2f} / 100**")
    except Exception as e:
        st.error(f"❌ Error: {e}")

