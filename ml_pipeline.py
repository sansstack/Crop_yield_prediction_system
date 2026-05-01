import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

def load_data(file_path='crop_yield_data.csv'):
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: {file_path} not found. Please generate the data first.")
        return None

def build_pipeline(model_type='rf'):
    # Define feature groups
    numeric_features = ['Rainfall_mm', 'Temperature_C', 'Humidity_percent', 'Fertilizer_Usage_kg_per_ha', 'Land_Area_ha']
    categorical_features = ['Crop_Type', 'Soil_Type']

    # Preprocessing for numeric data: impute missing values then scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Preprocessing for categorical data: impute missing values then one-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine preprocessors
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Select model
    if model_type == 'lr':
        model = LinearRegression()
    elif model_type == 'rf':
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        raise ValueError("Unsupported model_type. Use 'lr' or 'rf'.")

    # Final pipeline
    clf = Pipeline(steps=[('preprocessor', preprocessor),
                          ('model', model)])
    return clf

def train_and_evaluate():
    df = load_data()
    if df is None:
        return

    X = df.drop('Crop_Yield_tons_per_ha', axis=1)
    y = df['Crop_Yield_tons_per_ha']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Linear Regression...")
    lr_pipeline = build_pipeline('lr')
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)
    
    lr_mae = mean_absolute_error(y_test, lr_preds)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
    lr_r2 = r2_score(y_test, lr_preds)
    
    print(f"Linear Regression Metrics:")
    print(f"MAE: {lr_mae:.4f} | RMSE: {lr_rmse:.4f} | R²: {lr_r2:.4f}\n")

    print("Training Random Forest...")
    rf_pipeline = build_pipeline('rf')
    rf_pipeline.fit(X_train, y_train)
    rf_preds = rf_pipeline.predict(X_test)

    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_r2 = r2_score(y_test, rf_preds)

    print(f"Random Forest Metrics:")
    print(f"MAE: {rf_mae:.4f} | RMSE: {rf_rmse:.4f} | R²: {rf_r2:.4f}\n")

    # Select best model based on R²
    if rf_r2 > lr_r2:
        print("Random Forest is the better model. Saving...")
        best_model = rf_pipeline
    else:
        print("Linear Regression is the better model. Saving...")
        best_model = lr_pipeline

    with open('best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    print("Model saved to 'best_model.pkl'")

    return best_model

if __name__ == "__main__":
    train_and_evaluate()
