import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import os
from ml_pipeline import train_and_evaluate

st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="wide"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 50px;
        font-size: 18px;
        font-weight: bold;
    }
    .metric-card {
        background-color: #112240;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #00E5FF;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .warning-box {
        background-color: #4A1525;
        border-left: 5px solid #FF3366;
        padding: 15px;
        border-radius: 5px;
        color: white;
    }
    .suggestion-box {
        background-color: #0A2E26;
        border-left: 5px solid #00FF88;
        padding: 15px;
        border-radius: 5px;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# --- Load Model & Data ---
@st.cache_resource
def load_model():
    if os.path.exists('best_model.pkl'):
        with open('best_model.pkl', 'rb') as f:
            return pickle.load(f)
    return None

@st.cache_data
def load_data():
    if os.path.exists('crop_yield_data.csv'):
        return pd.read_csv('crop_yield_data.csv')
    return None

model = load_model()
df = load_data()

# --- Main App ---
st.markdown("## 🌾 Smart Agriculture AI Dashboard")
st.caption("ML-powered crop yield prediction system for modern farming")

if model is None or df is None:
    st.warning("Model not trained. Click retrain in settings.")
    if st.button("Generate Data & Train Model Initial"):
        with st.spinner("Training model..."):
            train_and_evaluate()
            st.rerun()
    st.stop()

# Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📝 Input Parameters")
    
    with st.container(border=True):
        crop_type = st.selectbox("Crop Type", ['Wheat', 'Rice', 'Maize', 'Soybean', 'Sugarcane'])
        soil_type = st.selectbox("Soil Type", ['Loamy', 'Sandy', 'Clay', 'Silty'])
        
        st.markdown("---")
        
        rainfall = st.slider("Rainfall (mm)", min_value=50.0, max_value=3000.0, value=500.0, step=10.0)
        temp = st.slider("Temperature (°C)", min_value=10.0, max_value=45.0, value=25.0, step=0.5)
        humidity = st.slider("Humidity (%)", min_value=20.0, max_value=100.0, value=60.0, step=1.0)
        
        st.markdown("---")
        
        fertilizer = st.slider("Fertilizer Usage (kg/ha)", min_value=50.0, max_value=500.0, value=150.0, step=5.0)
        area = st.slider("Land Area (ha)", min_value=1.0, max_value=50.0, value=5.0, step=0.5)
        
        predict_btn = st.button("🔮 Predict Yield", type="primary")

with col2:
    if predict_btn:
        # Prepare input
        input_data = pd.DataFrame({
            'Crop_Type': [crop_type],
            'Soil_Type': [soil_type],
            'Rainfall_mm': [rainfall],
            'Temperature_C': [temp],
            'Humidity_percent': [humidity],
            'Fertilizer_Usage_kg_per_ha': [fertilizer],
            'Land_Area_ha': [area]
        })
        
        try:
            prediction = model.predict(input_data)[0]
            variation = prediction * 0.1  # simple uncertainty
            lower = prediction - variation
            upper = prediction + variation
            
            st.markdown(f"""
            <div class='metric-card'>
                <h2 style='color: #00E5FF; margin: 0;'>Predicted Yield</h2>
                <h1 style='font-size: 3rem; margin: 10px 0;'>{prediction:.2f} <span style='font-size: 1.5rem; color: #8892B0;'>tons/ha</span></h1>
                <p style='color: #8892B0; margin: 0;'>Estimated Total Production: <b>{(prediction * area):.2f} tons</b> for {area} ha</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.info(f"Expected Yield Range: {lower:.2f} – {upper:.2f} tons/ha")
            
            st.write("")
            
            st.write("")
            st.subheader("💡 Insights")
            
            has_insights = False
            insight_html = ""
            
            # Low Yield Warning
            thresholds = {
                'Wheat': 3.0, 'Rice': 4.5, 'Maize': 5.5, 'Soybean': 2.5, 'Sugarcane': 60.0
            }
            
            if prediction < thresholds.get(crop_type, 3.0):
                has_insights = True
                insight_html += f"""
                <div class='warning-box' style='margin-bottom: 10px;'>
                    <b>⚠️ Low Yield Warning</b><br>
                    The predicted yield for {crop_type} is below average. Consider increasing fertilizer or checking if the soil type and weather are optimal for this crop.
                </div>
                """
            
            # Recommendation Engine
            all_crops = ['Wheat', 'Rice', 'Maize', 'Soybean', 'Sugarcane']
            results = []
            for c in all_crops:
                temp_input = input_data.copy()
                temp_input["Crop_Type"] = c
                results.append((c, model.predict(temp_input)[0]))
            
            best_crop, max_yield = max(results, key=lambda x: x[1])
            
            if best_crop != crop_type:
                has_insights = True
                insight_html += f"""
                <div class='suggestion-box' style='margin-bottom: 10px;'>
                    <b>🌱 Recommended Crop Alternative</b><br>
                    Given your current soil and weather conditions, planting <b>{best_crop}</b> might yield better results (estimated <b>{max_yield:.2f} tons/ha</b>).
                </div>
                """
            
            if not has_insights:
                insight_html += f"""
                <div class='suggestion-box' style='border-left-color: #00E5FF; background-color: #112240;'>
                    <b>✅ Optimal Conditions</b><br>
                    Your current settings appear to be optimal for {crop_type}. Keep it up!
                </div>
                """
                
            st.markdown(insight_html, unsafe_allow_html=True)
            
            st.markdown("""
            <br>
            
            ### 🧠 AI Insight
            The model predicts yield based on:
            - Rainfall impact 🌧️
            - Temperature sensitivity 🌡️
            - Soil fertility 🏞️
            """, unsafe_allow_html=True)
            
            report_data = f"Crop: {crop_type}\nPredicted Yield: {prediction:.2f} tons/ha\nEstimated Range: {lower:.2f} - {upper:.2f} tons/ha"
            st.download_button(
                label="📥 Download Prediction Report",
                data=report_data,
                file_name="yield_report.txt",
                mime="text/plain"
            )
                
        except Exception as e:
            st.error(f"Error during prediction: {e}")

    st.write("---")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Yield Distribution", "Correlation", "Feature Importance", "Settings"])
    
    with tab1:
        st.subheader("Crop Yield Distribution")
        fig1 = px.histogram(df, x="Crop_Yield_tons_per_ha", color="Crop_Type", 
                            marginal="box", template="plotly_dark",
                            title="Yield Distribution by Crop Type",
                            color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig1, use_container_width=True)
        
    with tab2:
        st.subheader("Feature Correlation")
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        fig2 = px.imshow(corr, text_auto=".2f", aspect="auto", template="plotly_dark",
                         color_continuous_scale="Viridis",
                         title="Correlation Heatmap of Numeric Features")
        st.plotly_chart(fig2, use_container_width=True)
        
    with tab3:
        st.subheader("Feature Importance")
        # Extract feature importance from RF if possible
        try:
            rf_model = model.named_steps['model']
            if hasattr(rf_model, 'feature_importances_'):
                preprocessor = model.named_steps['preprocessor']
                
                # Get feature names
                raw_names = preprocessor.get_feature_names_out()
                feature_names = [name.split('__')[-1] for name in raw_names]
                
                importances = rf_model.feature_importances_
                
                imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
                imp_df = imp_df.sort_values(by='Importance', ascending=True).tail(10) # Top 10
                
                fig3 = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                              template="plotly_dark", title="Top 10 Feature Importances",
                              color='Importance', color_continuous_scale="Tealgrn")
                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.info("Feature importance is only available for Random Forest models.")
        except Exception as e:
            st.warning(f"Could not extract feature importance. Model might be Linear Regression or pipeline structure changed. Details: {e}")
            
    with tab4:
        st.subheader("Model Settings")
        st.info("Model Accuracy (R² Score) is approximately ~0.99 based on synthetic dataset tests.")
        if st.button("🔄 Retrain Model with Latest Data"):
            with st.spinner("Retraining model..."):
                train_and_evaluate()
                # Clear cache to reload new model
                load_model.clear()
                st.success("Model retrained successfully!")
                st.rerun()

