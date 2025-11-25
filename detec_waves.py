import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import pandas as pd
from scipy.signal import resample

# ------------------------------------------------------------
# 1. CARGAR MODELO ENTRENADO
# ------------------------------------------------------------
# Ajusta el nombre del archivo a tu modelo exportado
modelo = load_model("hibrid/final_rnNf6_convN6_pac100.h5")

# ------------------------------------------------------------
# 2. FUNCIÓN PARA CARGAR UNA SEÑAL ECG (CSV)
# ------------------------------------------------------------
def cargar_ecg_csv(ruta_csv):
    df = pd.read_csv(ruta_csv, header=None)
    signal = df.values.flatten()
    return signal

# ------------------------------------------------------------
# 3. NORMALIZACIÓN
# ------------------------------------------------------------
def normalizar(sig):
    return (sig - np.min(sig)) / (np.max(sig) - np.min(sig))

# ------------------------------------------------------------
# 4. FUNCIÓN PARA OBTENER LAS PREDICCIONES DEL MODELO
# ------------------------------------------------------------
# Se asume que el modelo devuelve una etiqueta por muestra
# 0 = baseline, 1 = QRS, 2 = onda P, 3 = onda T
def predecir_ondeado(modelo, ecg):
    x = ecg.reshape(1, -1, 1)      # (batch, time, channels)
    pred = modelo.predict(x)[0]    # (time, clases)
    clases = np.argmax(pred, axis=1)
    return clases

# ------------------------------------------------------------
# 5. VISUALIZACIÓN
# ------------------------------------------------------------
def graficar(ecg, clases, nombre="ECG_signal"):
    t = np.arange(len(ecg))

    plt.figure(figsize=(15,6))
    plt.plot(t, ecg, label="Original signal", linewidth=1.2)

    # baseline
    plt.scatter(t[clases == 0], [0]*np.sum(clases==0), 
                color="red", s=20, label="Baseline")

    # QRS
    plt.scatter(t[clases == 1], [1]*np.sum(clases==1), 
                color="blue", s=30, label="Wave QRS")

    # P
    plt.scatter(t[clases == 2], [2]*np.sum(clases==2), 
                color="green", s=20, label="Wave P")

    # T
    plt.scatter(t[clases == 3], [3]*np.sum(clases==3), 
                color="magenta", s=20, label="Wave T")

    plt.title(nombre)
    plt.xlabel("Muestras")
    plt.ylabel("Amplitud normalizada")
    plt.legend(loc="upper left")
    plt.grid(True)
    plt.show()

# ------------------------------------------------------------
# 6. EJECUCIÓN COMPLETA
# ------------------------------------------------------------
ruta_csv = "ECG-Etiquetados/00325_lr.csv"   # <-- cambia por tu archivo real

ecg = cargar_ecg_csv(ruta_csv)
ecg_norm = normalizar(ecg)

clases = predecir_ondeado(modelo, ecg_norm)

graficar(ecg_norm, clases, nombre=ruta_csv)
