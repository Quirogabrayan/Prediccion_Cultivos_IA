import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Generar Dataset
np.random.seed(101)
n_samples = 1200
data = {
    'Temp_Promedio_C': np.random.uniform(10, 20, n_samples),
    'Precipitacion_mm': np.random.uniform(500, 1200, n_samples),
    'Humedad_Suelo_%': np.random.uniform(40, 80, n_samples),
    'Nitrogeno_ppm': np.random.uniform(20, 60, n_samples),
    'Altitud_msnm': np.random.uniform(2500, 3000, n_samples)
}
df = pd.DataFrame(data)
#variable objetivo continua: rendimiento en toneladas por hectárea (Ton/Ha)
df['Rendimiento_Ton_Ha'] = (
    (df['Temp_Promedio_C'] * 0.5) + 
    (df['Precipitacion_mm'] * 0.01) +
    (df['Humedad_Suelo_%'] * 0.2) + 
    (df['Nitrogeno_ppm'] * 0.3) -
    (df['Altitud_msnm'] * 0.005) + 
    np.random.normal(0, 2, n_samples)
)
df.to_csv('datos_cultivo_papa.csv', index=False)
print("¡Éxito! Dataset de cultivos generado correctamente.")

# 2. Preprocesamiento
X = df.drop('Rendimiento_Ton_Ha', axis=1).values
y = df['Rendimiento_Ton_Ha'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Construir RNA para Regresion
modelo = Sequential()
modelo.add(Dense(32, input_dim=5, activation='relu'))
modelo.add(Dense(16, activation='relu'))
modelo.add(Dense(1)) 

# 4. Compilar y Entrenar
modelo.compile(loss='mean_squared_error', optimizer='adam')
print("Iniciando entrenamiento...")
historial = modelo.fit(X_train_scaled, y_train, epochs=100, batch_size=32,
                       validation_split=0.1, verbose=1)

# 5. Evaluacion
y_pred = modelo.predict(X_test_scaled)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nRESULTADOS FINALES:")
print(f"Error Absoluto Medio (MAE): {mae:.2f} Ton/Ha")
print(f"Coeficiente de Determinacion (R2): {r2:.2f}")

# Guardar modelo
modelo.save('modelo_rendimiento_papa.h5')
print("Modelo guardado como 'modelo_rendimiento_papa.h5'")


plt.figure(figsize=(8,5))
plt.plot(historial.history['loss'], label='Error Entrenamiento')
plt.plot(historial.history['val_loss'], label='Error Validación')
plt.title('Curva de Aprendizaje del Modelo')
plt.xlabel('Épocas')
plt.ylabel('MSE')
plt.legend()
plt.show()