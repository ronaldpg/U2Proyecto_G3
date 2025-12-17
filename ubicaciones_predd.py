import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

class tiendas_ubicaciono_predd:
    
    coordenadas_estad = {
        'Alabama': {'lat': 32.806671, 'lng': -86.791130},
        'Alaska': {'lat': 61.370716, 'lng': -152.404419},
        'Arizona': {'lat': 33.729759, 'lng': -111.431221},
        'Arkansas': {'lat': 34.969704, 'lng': -92.373123},
        'California': {'lat': 36.116203, 'lng': -119.681564},
        'Colorado': {'lat': 39.059811, 'lng': -105.311104},
        'Connecticut': {'lat': 41.597782, 'lng': -72.755371},
        'Delaware': {'lat': 39.318523, 'lng': -75.507141},
        'Florida': {'lat': 27.766279, 'lng': -81.686783},
        'Georgia': {'lat': 33.040619, 'lng': -83.643074},
        'Hawaii': {'lat': 21.094318, 'lng': -157.498337},
        'Idaho': {'lat': 44.240459, 'lng': -114.478828},
        'Illinois': {'lat': 40.349457, 'lng': -88.986137},
        'Indiana': {'lat': 39.849426, 'lng': -86.258278},
        'Iowa': {'lat': 42.011539, 'lng': -93.210526},
        'Kansas': {'lat': 38.526600, 'lng': -96.726486},
        'Kentucky': {'lat': 37.668140, 'lng': -84.670067},
        'Louisiana': {'lat': 31.169546, 'lng': -91.867805},
        'Maine': {'lat': 44.693947, 'lng': -69.381927},
        'Maryland': {'lat': 39.063946, 'lng': -76.802101},
        'Massachusetts': {'lat': 42.230171, 'lng': -71.530106},
        'Michigan': {'lat': 43.326618, 'lng': -84.536095},
        'Minnesota': {'lat': 45.694454, 'lng': -93.900192},
        'Mississippi': {'lat': 32.741646, 'lng': -89.678696},
        'Missouri': {'lat': 38.456085, 'lng': -92.288368},
        'Montana': {'lat': 46.921925, 'lng': -110.454353},
        'Nebraska': {'lat': 41.125370, 'lng': -98.268082},
        'Nevada': {'lat': 38.313515, 'lng': -117.055374},
        'New Hampshire': {'lat': 43.452492, 'lng': -71.563896},
        'New Jersey': {'lat': 40.298904, 'lng': -74.521011},
        'New Mexico': {'lat': 34.840515, 'lng': -106.248482},
        'New York': {'lat': 42.165726, 'lng': -74.948051},
        'North Carolina': {'lat': 35.630066, 'lng': -79.806419},
        'North Dakota': {'lat': 47.528912, 'lng': -99.784012},
        'Ohio': {'lat': 40.388783, 'lng': -82.764915},
        'Oklahoma': {'lat': 35.565342, 'lng': -96.928917},
        'Oregon': {'lat': 44.572021, 'lng': -122.070938},
        'Pennsylvania': {'lat': 40.590752, 'lng': -77.209755},
        'Rhode Island': {'lat': 41.680893, 'lng': -71.511780},
        'South Carolina': {'lat': 33.856892, 'lng': -80.945007},
        'South Dakota': {'lat': 44.299782, 'lng': -99.438828},
        'Tennessee': {'lat': 35.747845, 'lng': -86.692345},
        'Texas': {'lat': 31.054487, 'lng': -97.563461},
        'Utah': {'lat': 40.150032, 'lng': -111.862434},
        'Vermont': {'lat': 44.045876, 'lng': -72.710686},
        'Virginia': {'lat': 37.769337, 'lng': -78.169968},
        'Washington': {'lat': 47.400902, 'lng': -121.490494},
        'West Virginia': {'lat': 38.491226, 'lng': -80.954453},
        'Wisconsin': {'lat': 44.268543, 'lng': -89.616508},
        'Wyoming': {'lat': 42.755966, 'lng': -107.302490}
    }
    
    def __init__(self, ubi_csv='shopping_behavior_updated.csv'):
        self.ubi_csv = ubi_csv
        self.df = None
        self.result_analisis = pd.DataFrame()
        self.model = None
        self.scaler = None
    
    def cargar_datos(self):
        print("Cargando datos...")
        self.df = pd.read_csv(self.ubi_csv)
        print(f" {len(self.df)} registros cargados")
        return self
    
    def ventas_ubicacion_analisis(self):
        print("\nExtrayendo características de ubicaciones...")
        
        ubica_estados = self.df.groupby('Location').agg({
            'Customer ID': 'count',
            'Purchase Amount (USD)': ['sum', 'mean', 'std', 'min', 'max'],
            'Review Rating': ['mean', 'std'],
            'Age': ['mean', 'std'],
            'Previous Purchases': 'mean'
        }).round(2)
        
        ubica_estados.columns = [
            'Transactions', 'Total_Sales', 'Avg_Purchase', 'Std_Purchase', 
            'Min_Purchase', 'Max_Purchase', 'Avg_Rating', 'Std_Rating', 
            'Avg_Age', 'Std_Age', 'Avg_Previous_Purchases'
        ]
        ubica_estados = ubica_estados.reset_index()
        
        ubica_estados['Sales_per_Transaction'] = ubica_estados['Total_Sales'] / ubica_estados['Transactions']
        ubica_estados['Purchase_Range'] = ubica_estados['Max_Purchase'] - ubica_estados['Min_Purchase']
        
        self.result_analisis = ubica_estados
        
        print(f"Extraídas características de {len(ubica_estados)} ubicaciones")
        return ubica_estados
    
    def modelo_entrena_constr(self):
        print("\n[Construyendo modelo de Red Neuronal para predicción de ubicación...]")
        
        if self.result_analisis.empty:
            self.ventas_ubicacion_analisis()
        
        df_model = self.result_analisis.copy()
        
        feature_cols = [
            'Transactions', 'Total_Sales', 'Avg_Purchase', 'Std_Purchase',
            'Min_Purchase', 'Max_Purchase', 'Avg_Rating', 'Std_Rating',
            'Avg_Age', 'Std_Age', 'Avg_Previous_Purchases', 
            'Sales_per_Transaction', 'Purchase_Range'
        ]
        
        X = df_model[feature_cols].values
        
        y = (
            (df_model['Total_Sales'] / df_model['Total_Sales'].max()) * 0.4 +
            (df_model['Transactions'] / df_model['Transactions'].max()) * 0.3 +
            (df_model['Avg_Rating'] / 5.0) * 0.2 +
            (df_model['Avg_Purchase'] / df_model['Avg_Purchase'].max()) * 0.1
        ).values * 100
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scaler = scaler
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        model = Sequential([
            Dense(64, activation='relu', input_dim=X_train.shape[1]),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        print("Entrenando modelo...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=100,
            batch_size=8,
            verbose=0
        )
        
        self.model = model
        
        predictions = model.predict(X_scaled, verbose=0).flatten()
        df_model['AI_Score'] = predictions
        df_model = df_model.sort_values('AI_Score', ascending=False)
        
        self.result_analisis = df_model
        
        train_loss = history.history['loss'][-1]
        val_loss = history.history['val_loss'][-1]
        
        print(f"Modelo entrenado: Loss={train_loss:.2f}, valor de perdida de validacion ={val_loss:.2f}")
        
        return model
    
    def conseguir_mejores_ubi(self, n=5):
        return self.result_analisis.head(n)
    
    def pred_mejor_ubi(self):
        if not hasattr(self, 'model') or self.model is None:
            self.modelo_entrena_constr()
        
        mejor_ubi = self.result_analisis.iloc[0]
        
        result = {
            'location': mejor_ubi['Location'],
            'score': round(float(mejor_ubi['AI_Score']), 2),
            'total_sales': round(float(mejor_ubi['Total_Sales']), 2),
            'transactions': int(mejor_ubi['Transactions']),
            'avg_purchase': round(float(mejor_ubi['Avg_Purchase']), 2),
            'avg_rating': round(float(mejor_ubi['Avg_Rating']), 2),
            'coordinates': self.coordenadas_estad.get(mejor_ubi['Location'], {'lat': 0, 'lng': 0})
        }
        
        print("\n" + "="*70)
        print("MEJOR UBICACION")
        print("="*70)
        print(f"Estado: {result['location']}")
        print(f"Score IA: {result['score']:.2f}/100")
        print(f"Ventas Totales: ${result['total_sales']:,.2f}")
        print(f"Transacciones: {result['transactions']}")
        print(f"Compra Promedio: ${result['avg_purchase']:.2f}")
        print(f"Rating Promedio: {result['avg_rating']:.2f}/5.0")
        print(f"Coordenadas: {result['coordinates']['lat']}, {result['coordinates']['lng']}")
        print("="*70)
        
        return result
    
    def coseguir_todas_ubi(self):
        if not hasattr(self, 'model') or self.model is None:
            self.modelo_entrena_constr()
        
        locations_data = []
        for _, row in self.result_analisis.iterrows():
            location_name = row['Location']
            coords = self.coordenadas_estad.get(location_name, None)
            
            if coords:
                locations_data.append({
                    'name': location_name,
                    'lat': coords['lat'],
                    'lng': coords['lng'],
                    'score': round(float(row['AI_Score']), 2),
                    'sales': round(float(row['Total_Sales']), 2),
                    'transactions': int(row['Transactions']),
                    'avg_purchase': round(float(row['Avg_Purchase']), 2),
                    'avg_rating': round(float(row['Avg_Rating']), 2)
                })
        
        return locations_data
    
    def export_datos_json(self, filename='data_ubi.json'):
        mejor_ubi = self.pred_mejor_ubi()
        all_locations = self.coseguir_todas_ubi()
        
        data = {
            'mejor_ubi': mejor_ubi,
            'all_locations': all_locations[:10],
            'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"\nDatos exportados a {filename}")
        return filename


def main():
    print("\n" + "="*70)
    print("SISTEMA DE PREDICCIÓN PARA UBICACIÓN DE TIENDA")
    print("Usando Redes Neuronales")
    print("="*70)
    
    predictor = tiendas_ubicaciono_predd()
    predictor.cargar_datos()
    
    predictor.ventas_ubicacion_analisis()
    predictor.modelo_entrena_constr()
    
    mejor_ubi = predictor.pred_mejor_ubi()
    
    print("\nTOP 5 MEJORES UBICACIONES :")
    print("-" * 70)
    top_5 = predictor.conseguir_mejores_ubi(5)
    for idx, (_, row) in enumerate(top_5.iterrows(), 1):
        print(f"{idx}. {row['Location']:<20} Score IA: {row['AI_Score']:.1f}/100  Ventas: ${row['Total_Sales']:,.0f}")
    
    predictor.export_datos_json('data_ubi.json')

if __name__ == "__main__":
    main()
