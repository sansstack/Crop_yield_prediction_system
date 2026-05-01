# 🌾 AI Crop Yield Prediction System

A full-stack Machine Learning web application designed to predict agricultural yield based on environmental factors like weather, soil quality, and fertilizer usage. 

## Features
- **Machine Learning**: Predicts crop yield using a trained `RandomForestRegressor`.
- **Dynamic UI**: A sleek, dark-themed Streamlit dashboard with interactive sliders and inputs.
- **Smart Recommendations**: Suggests alternative crops if current conditions are better suited for them.
- **Yield Warning**: Alerts users if the predicted yield is below average.
- **Visualizations**: Interactive charts for Crop Yield Distribution, Correlation Heatmap, and Feature Importance using Plotly.
- **Model Retraining**: Easily retrain the ML model directly from the UI with the click of a button.

## Project Structure
- `generate_data.py`: Synthesizes the crop yield dataset (`crop_yield_data.csv`).
- `ml_pipeline.py`: End-to-end data processing, training (Linear Regression vs Random Forest), evaluation, and model saving.
- `app.py`: Streamlit frontend application.
- `requirements.txt`: Python package dependencies.
- `.streamlit/config.toml`: Custom theme configuration.

## Setup & Local Run

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate Data**
   ```bash
   python generate_data.py
   ```

3. **Train Model**
   ```bash
   python ml_pipeline.py
   ```

4. **Run Streamlit App**
   ```bash
   streamlit run app.py
   ```

## Deployment
This project is deployment-ready for [Streamlit Community Cloud](https://streamlit.io/cloud). 
1. Push the code to a GitHub repository.
2. Log in to Streamlit Cloud, click "New app", and point it to `app.py` in your repository.
3. The platform will automatically install packages from `requirements.txt` and launch the app.
