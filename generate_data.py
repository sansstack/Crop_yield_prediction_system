import pandas as pd
import numpy as np
import random

def generate_crop_data(num_samples=2000):
    np.random.seed(42)
    random.seed(42)

    crops = ['Wheat', 'Rice', 'Maize', 'Soybean', 'Sugarcane']
    soil_types = ['Loamy', 'Sandy', 'Clay', 'Silty']

    data = []

    for _ in range(num_samples):
        crop = random.choice(crops)
        soil = random.choice(soil_types)
        
        # Base realistic parameters per crop
        if crop == 'Wheat':
            temp = np.random.uniform(10, 25)
            rain = np.random.uniform(300, 600)
            base_yield = 3.5
        elif crop == 'Rice':
            temp = np.random.uniform(20, 35)
            rain = np.random.uniform(1000, 2500)
            base_yield = 5.0
        elif crop == 'Maize':
            temp = np.random.uniform(18, 30)
            rain = np.random.uniform(500, 1000)
            base_yield = 6.0
        elif crop == 'Soybean':
            temp = np.random.uniform(20, 30)
            rain = np.random.uniform(400, 800)
            base_yield = 2.8
        elif crop == 'Sugarcane':
            temp = np.random.uniform(25, 35)
            rain = np.random.uniform(1500, 2500)
            base_yield = 65.0

        # General features
        humidity = np.random.uniform(30, 90)
        fertilizer = np.random.uniform(50, 300) # kg per ha
        area = np.random.uniform(1, 20) # hectares
        
        # Adjust yield based on features to create correlations
        yield_val = base_yield
        
        # Fertilizer boost (diminishing returns)
        yield_val += np.log1p(fertilizer) * (base_yield * 0.05)
        
        # Soil multiplier
        if soil == 'Loamy':
            yield_val *= 1.1
        elif soil == 'Sandy' and crop != 'Sugarcane':
            yield_val *= 0.8
        elif soil == 'Clay' and crop == 'Rice':
            yield_val *= 1.15
        
        # Random noise
        noise = np.random.normal(0, base_yield * 0.1)
        yield_val = max(0.5, yield_val + noise)
        
        data.append({
            'Crop_Type': crop,
            'Soil_Type': soil,
            'Rainfall_mm': round(rain, 2),
            'Temperature_C': round(temp, 2),
            'Humidity_percent': round(humidity, 2),
            'Fertilizer_Usage_kg_per_ha': round(fertilizer, 2),
            'Land_Area_ha': round(area, 2),
            'Crop_Yield_tons_per_ha': round(yield_val, 2)
        })

    df = pd.DataFrame(data)
    df.to_csv('crop_yield_data.csv', index=False)
    print("Dataset generated successfully: 'crop_yield_data.csv'")

if __name__ == "__main__":
    generate_crop_data()
