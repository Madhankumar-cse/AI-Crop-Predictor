
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# ==========================================
# AI CROP PREDICTOR - PREMIUM DASHBOARD
# ==========================================

st.set_page_config(
    page_title="AI Crop Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# LOAD MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "crop_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model not found! Please run train.py first.")
    st.stop()

model = load_model()

# ==========================================
# SESSION HISTORY
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# PREMIUM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #021b13,
        #063b27,
        #00140e
    );
    color: #eafff1;
}

h1, h2, h3 {
    color: #b6ffcc !important;
}

p, label, span {
    color: #eafff1;
}

section[data-testid="stSidebar"] {
    background: #03271b;
    border-right: 1px solid #14532d;
}

div[data-testid="stMetric"] {
    background: rgba(6, 78, 59, 0.5);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #16a34a;
}

div.stButton > button {
    background: linear-gradient(
        90deg,
        #16a34a,
        #84cc16
    );
    color: white;
    border: none;
    border-radius: 12px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #22c55e;
    color: white;
}

div[data-testid="stForm"] {
    background: rgba(10, 70, 40, 0.35);
    border: 1px solid #187747;
    padding: 20px;
    border-radius: 20px;
}

.crop-result {
    background: linear-gradient(
        135deg,
        #064e3b,
        #022c22
    );
    border: 2px solid #22c55e;
    border-radius: 25px;
    padding: 35px;
    text-align: center;
    margin-top: 20px;
}

.crop-name {
    font-size: 48px;
    color: #a3e635;
    font-weight: 900;
}

.small-text {
    color: #bbf7d0;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🌱 AI")

    st.title("Crop Predictor")

    st.markdown(
        "Smart Farming for a Greener Tomorrow 🌿"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "📊 Prediction History",
            "🌾 Crop Guide",
            "ℹ️ About"
        ]
    )

    st.divider()

    st.success("Machine Learning Model Loaded")

    st.markdown("""
    ### 🌍 Our Vision

    AI for Sustainable Agriculture
    and Food Security.

    ### 💚 Grow Smarter

    Harvest Better.
    """)

# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div style="padding:20px 0">
<span style="
background:#064e3b;
padding:10px 20px;
border-radius:20px;
color:#86efac">
🌿 MACHINE LEARNING POWERED
</span>
</div>
""", unsafe_allow_html=True)

st.markdown("""
# 🌾 AI Crop <span style="color:#84cc16">
Predictor</span>
""", unsafe_allow_html=True)

st.write(
    "Enter agricultural details and predict "
    "a crop using your trained Machine Learning model."
)

st.divider()

# ==========================================
# HOME PAGE
# ==========================================

if page == "🏠 Home":

    left, right = st.columns([1.15, 1])

    with left:

        st.subheader("🌱 Agricultural Details")

        with st.form("crop_form"):

            c1, c2 = st.columns(2)

            with c1:

                area = st.number_input(
                    "Cultivated Area (Acres)",
                    min_value=0.1,
                    value=5.0
                )

                rainfall = st.number_input(
                    "Rainfall (mm)",
                    min_value=0.0,
                    value=800.0
                )

                temperature = st.number_input(
                    "Temperature (°C)",
                    min_value=0.0,
                    max_value=60.0,
                    value=30.0
                )

                ph = st.number_input(
                    "Soil pH",
                    min_value=0.0,
                    max_value=14.0,
                    value=6.5
                )

                nitrogen = st.number_input(
                    "Nitrogen (kg/acre)",
                    min_value=0.0,
                    value=50.0
                )

            with c2:

                phosphorus = st.number_input(
                    "Phosphorus (kg/acre)",
                    min_value=0.0,
                    value=30.0
                )

                potassium = st.number_input(
                    "Potassium (kg/acre)",
                    min_value=0.0,
                    value=40.0
                )

                organic = st.number_input(
                    "Organic Matter (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=2.5
                )

                irrigation = st.number_input(
                    "Irrigation Coverage (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=70.0
                )

                pest = st.number_input(
                    "Pest Pressure Index",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.2
                )

            submitted = st.form_submit_button(
                "✨ Predict Crop"
            )

    with right:

        st.subheader("🤖 AI Prediction")

        if submitted:

            input_data = pd.DataFrame([{
                "cultivated_area_acres": area,
                "rainfall_mm": rainfall,
                "temperature_c": temperature,
                "soil_ph": ph,
                "nitrogen_kg_acre": nitrogen,
                "phosphorus_kg_acre": phosphorus,
                "potassium_kg_acre": potassium,
                "organic_matter_percent": organic,
                "irrigation_coverage_percent": irrigation,
                "pest_pressure_index": pest
            }])

            try:

                prediction = model.predict(
                    input_data
                )[0]

                confidence = None

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(
                        input_data
                    )[0]

                    confidence = float(
                        max(probabilities) * 100
                    )

                st.markdown(f"""
                <div class="crop-result">

                <h2>🌿 Predicted Crop</h2>

                <div class="crop-name">
                {prediction}
                </div>

                <p class="small-text">
                Prediction generated by your trained ML model
                </p>

                </div>
                """, unsafe_allow_html=True)

                if confidence is not None:

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        min(confidence / 100, 1.0)
                    )

                    st.caption(
                        "Model confidence is not the same "
                        "as real-world prediction accuracy."
                    )

                # Save Prediction History

                st.session_state.history.append({

                    "Date": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                    "Area": area,
                    "Rainfall": rainfall,
                    "Temperature": temperature,
                    "Soil pH": ph,
                    "Nitrogen": nitrogen,
                    "Phosphorus": phosphorus,
                    "Potassium": potassium,
                    "Organic Matter": organic,
                    "Irrigation": irrigation,
                    "Pest Pressure": pest,
                    "Predicted Crop": prediction,
                    "Confidence (%)": confidence

                })

                st.success(
                    "Prediction completed and saved to history!"
                )

            except Exception as e:

                st.error(
                    f"Prediction Error: {e}"
                )

        else:

            st.markdown("""
            <div class="crop-result">

            <h1>🌾</h1>

            <h2>Ready to Predict</h2>

            <p class="small-text">
            Enter farm details and click Predict Crop.
            </p>

            </div>
            """, unsafe_allow_html=True)

    # Bottom Cards

    st.divider()

    a, b, c = st.columns(3)

    with a:

        st.markdown("### 💡 Key Features")

        st.markdown("""
        - ML Crop Prediction
        - Smart Agricultural Inputs
        - Farmer Friendly Interface
        """)

    with b:

        st.markdown("### 🌿 Crop Intelligence")

        st.markdown("""
        Uses agricultural features
        to predict crop categories
        learned from the dataset.
        """)

    with c:

        st.markdown("### 🌍 Our Vision")

        st.markdown("""
        AI for Sustainable Agriculture
        and Food Security.
        """)

# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "📊 Prediction History":

    st.header("📊 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Prediction Report",
            data=csv_data,
            file_name="crop_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No predictions yet. Go to Home and predict a crop!"
        )

# ==========================================
# CROP GUIDE
# ==========================================

elif page == "🌾 Crop Guide":

    st.header("🌾 Crop Information")

    crops = {

        "Rice": "Water-intensive crop. Requires suitable soil and water.",
        "Wheat": "Cereal crop commonly grown in cooler conditions.",
        "Maize": "Versatile cereal crop with multiple uses.",
        "Cotton": "Fiber crop that needs suitable climate and soil.",
        "Sugarcane": "Long-duration crop with significant water needs."

    }

    for crop, description in crops.items():

        with st.expander(crop):

            st.write(description)

    st.warning(
        "Crop information is general. "
        "Use local agricultural advice before planting."
    )

# ==========================================
# ABOUT
# ==========================================

elif page == "ℹ️ About":

    st.header("🌱 About AI Crop Predictor")

    st.write("""
    AI Crop Predictor is a Machine Learning
    project built using Python, Pandas,
    Scikit-learn and Streamlit.

    The model predicts a crop category
    based on agricultural input features.

    The purpose is to demonstrate how
    Machine Learning can support
    agricultural decision-making.
    """)

    st.info(
        "This project is educational. "
        "Predictions are based on the training dataset "
        "and are not guaranteed agricultural advice."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "🌱 AI Crop Predictor | Python + Machine Learning + Streamlit"
)
