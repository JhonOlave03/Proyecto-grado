import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import os
#from tqdm import tqdm

# ---------------------------
# Ajustes del usuario
# ---------------------------
RUTA_CSV = "ECG-Etiquetados/00177_lr.csv"   # <-- cambia por tu archivo real
RUTA_MODELO = "hibrid/final_rnNf6_convN6_pac100.h5"  # <-- ruta correcta (NO cargar aquí)
N_MUESTRAS = 10000                 # número de muestras a usar (10000 según tu requerimiento)
STRIDE = 4                         # stride para ventanas deslizantes si el modelo exige ventanas (aumenta para mayor velocidad)
BATCH_PREDICT = 256                # tamaño de batch para predecir ventanas
CLASES_NOMBRE = {0: "Baseline", 1: "Wave QRS", 2: "Wave P", 3: "Wave T"}

# ---------------------------
# 1) Cargar señal (columna 2 -> index 1)
# ---------------------------
def cargar_signal_de_csv(ruta_csv, col_idx=1, n_samples=N_MUESTRAS):
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(f"No existe: {ruta_csv}")
    df = pd.read_csv(ruta_csv, header=None)
    if df.shape[1] <= col_idx:
        raise ValueError(f"El CSV no tiene la columna {col_idx}. Tiene {df.shape[1]} columnas.")
    sig = df.iloc[:, col_idx].to_numpy(dtype=float)
    sig = sig[:min(len(sig), n_samples)]
    return sig

# ---------------------------
# 2) Normalización simple
# ---------------------------
def normalizar_0_1(x):
    if np.all(x == x[0]):
        return np.zeros_like(x)
    x_min = np.min(x)
    x_max = np.max(x)
    return (x - x_min) / (x_max - x_min)

# ---------------------------
# 3) Funciones para predecir y mapear a etiquetas por muestra
# ---------------------------
def modelo_input_info(modelo):
    # Retorna (time_dim, n_channels) o None si no se puede inferir
    input_shape = modelo.input_shape  # usualmente (None, time, channels) o (None, time)
    # Manejo flexible:
    if isinstance(input_shape, list):
        # modelos con múltiples inputs: tomamos el primero
        input_shape = input_shape[0]
    # input_shape ejemplo: (None, 512, 1) o (None, 10000, 1) o (None, 512)
    if len(input_shape) == 3:
        _, time_dim, channels = input_shape
        return int(time_dim) if time_dim is not None else None, int(channels)
    if len(input_shape) == 2:
        _, time_dim = input_shape
        return int(time_dim) if time_dim is not None else None, 1
    return None, 1

def predecir_por_muestra(modelo, signal_norm, window_len=None, stride=STRIDE, batch_size=BATCH_PREDICT):
    """
    - Si window_len es None y el modelo acepta la longitud completa -> predecir directo.
    - Si modelo espera window_len < len(signal), se hace sliding window y asignamos la clase
      predicha al centro de cada ventana (o al primer índice, según preferencia).
    - Devuelve array etiquetas por muestra, mismo largo que signal_norm.
    """
    L = len(signal_norm)

    # Caso 1: modelo acepta la señal completa (window_len == L)
    if window_len is None or window_len == L:
        x = signal_norm.reshape(1, L, 1).astype(np.float32)
        pred = modelo.predict(x, verbose=0)   # pred shape: (1, L, n_classes) o (1, n_classes)
        pred = pred[0]
        # Si pred es (L, n_classes) -> argmax por fila
        if pred.ndim == 2 and pred.shape[0] == L:
            clases = np.argmax(pred, axis=1)
            return clases
        # Si pred es (L,) o (n_classes,) -> tratamos como por-muestra si coincide
        if pred.ndim == 1 and pred.shape[0] == L:
            return pred.astype(int)
        # Si no coincide, caer a modo ventana abajo
        # (por ejemplo, el modelo produce un único vector por ventana)
        # en tal caso definimos window_len como modelo input y pasamos a sliding windows
        # caer al flujo de ventana:
    
    if window_len is None:
        # intentar inferirlo desde el modelo
        inferred_len, _ = modelo_input_info(modelo)
        if inferred_len is None:
            raise ValueError("No se pudo inferir la longitud de ventana. Específica window_len.")
        window_len = inferred_len

    if window_len > L:
        raise ValueError(f"El modelo espera ventanas de {window_len} muestras > señal ({L}). Reduce window_len o pase señales más largas.")

    # Sliding windows
    # calculamos número de ventanas
    indices = list(range(0, L - window_len + 1, stride))
    n_windows = len(indices)
    if n_windows == 0:
        raise ValueError("No hay ventanas generadas: revisa window_len y stride.")

    # crear batch por lotes
    clases_por_muestra = np.zeros(L, dtype=int)  # default 0 (baseline)
    conteo_asign = np.zeros(L, dtype=int)        # para promediar si varios windows asignan a un mismo sample

    # predecir en batches para memoria
    for i in range(0, n_windows, batch_size):
        batch_idx = indices[i:i+batch_size]
        batch = np.stack([signal_norm[s:s+window_len] for s in batch_idx], axis=0)
        # asegurar shape (batch, window_len, 1)
        batch = batch.reshape(batch.shape[0], window_len, 1).astype(np.float32)
        preds = modelo.predict(batch, verbose=0)  # preds shape puede ser (batch, window_len, n_classes) o (batch, n_classes)
        # normalizar formato
        if preds.ndim == 3:
            # (batch, window_len, n_classes) -> argmax por timestep -> para cada window tendremos window_len etiquetas
            arg = np.argmax(preds, axis=2)  # (batch, window_len)
            # asignamos la etiqueta del centro de la ventana a la muestra central
            center = window_len // 2
            for wi, start in enumerate(batch_idx):
                label = int(arg[wi, center])
                pos = start + center
                clases_por_muestra[pos] += label
                conteo_asign[pos] += 1
        elif preds.ndim == 2:
            # (batch, n_classes) -> una etiqueta por ventana
            arg = np.argmax(preds, axis=1)  # (batch,)
            center = window_len // 2
            for wi, start in enumerate(batch_idx):
                label = int(arg[wi])
                pos = start + center
                clases_por_muestra[pos] += label
                conteo_asign[pos] += 1
        else:
            raise ValueError("Salida del modelo en formato inesperado: ndim = %d" % preds.ndim)

    # Si alguna posición tuvo múltiples asignaciones, promediamos y redondeamos (o usamos moda)
    # Usaremos la moda aproximada: si conteo >0, hacemos round(promedio)
    mask = conteo_asign > 0
    clases_por_muestra[mask] = np.round(clases_por_muestra[mask] / conteo_asign[mask]).astype(int)

    # posiciones no asignadas quedan en 0 (baseline)
    return clases_por_muestra

# ---------------------------
# 4) Graficar resultado similar a imagen adjunta
# ---------------------------
def graficar_detecciones(signal_norm, clases, nombre="ECG"):
    t = np.arange(len(signal_norm))
    plt.figure(figsize=(14,6))
    plt.plot(t, signal_norm, label="Original signal", linewidth=1.2, color='tab:blue')

    # puntos de marcador en niveles fijos para visual similar a tu imagen
    # Baseline -> y = 0 (pequeño desplazamiento para verlos sobre la linea)
   # y_base = np.full_like(t, 0.0, dtype=float)
    y_qrs  = np.full_like(t, 1.0, dtype=float)
    y_p    = np.full_like(t, 2.0, dtype=float)
    y_t    = np.full_like(t, 3.0, dtype=float)

    #plt.scatter(t[clases == 0], y_base[clases == 0], s=1, c='red', label="Baseline", zorder=0)
    plt.scatter(t[clases == 1], y_qrs[clases == 1],  s=15, c='blue', label="Wave QRS", zorder=4)
    plt.scatter(t[clases == 2], y_p[clases == 2],    s=10, c='green', label="Wave P", zorder=4)
    plt.scatter(t[clases == 3], y_t[clases == 3],    s=10, c='magenta', label="Wave T", zorder=4)

    plt.title(nombre)
    plt.xlabel("Muestras")
    plt.yticks([0,1,2,3], ["Baseline", "QRS (1)", "P (2)", "T (3)"])
    plt.ylim(-0.1, 3.3)
    plt.xlim(0, len(signal_norm))
    plt.legend(loc="upper left")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

# ---------------------------
# 5) Script principal
# ---------------------------
def main():
    # 1) cargar señal
    sig = cargar_signal_de_csv(RUTA_CSV, col_idx=1, n_samples=N_MUESTRAS)
    L = len(sig)
    print(f"Se cargaron {L} muestras desde {RUTA_CSV} (columna index 1).")

    # 2) normalizar
    sig_norm = normalizar_0_1(sig)

    # 3) cargar modelo
    if not os.path.exists(RUTA_MODELO):
        raise FileNotFoundError(f"No existe el modelo en: {RUTA_MODELO}")
    modelo = load_model(RUTA_MODELO)
    print("Modelo cargado:", RUTA_MODELO)

    # 4) intentar inferir la longitud de ventana que espera el modelo
    inferred_len, nch = modelo_input_info(modelo)
    print("Info modelo: inferred window len =", inferred_len, ", n_channels =", nch)

    # Si el modelo acepta exactamente L muestras -> intentar predicción directa
    if inferred_len is not None and inferred_len == L:
        window_len = L
    elif inferred_len is not None and inferred_len <= L:
        window_len = inferred_len
    else:
        window_len = None  # permite que predecir_por_muestra intente todo (o falle con message claro)

    # 5) predecir etiquetas por muestra
    clases_por_muestra = predecir_por_muestra(modelo, sig_norm, window_len=window_len, stride=STRIDE, batch_size=BATCH_PREDICT)
    print("Predicción final: etiquetas por muestra con longitud =", len(clases_por_muestra))

    # 6) graficar
    graficar_detecciones(sig_norm, clases_por_muestra, nombre=os.path.basename(RUTA_CSV))

if __name__ == "__main__":
    main()
