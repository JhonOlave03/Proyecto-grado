import pandas as pd
import pickle
import glob

resultados = []

# Ajusta el patrón según tu carpeta/nombres
for archivo in glob.glob("hibrid/final_rnNf*.pkl"):
    with open(archivo, "rb") as f:
        history = pickle.load(f)
    
    # Tomar el último valor de cada métrica (o el mejor si prefieres)
    resultados.append({
        "archivo": archivo,
        "val_loss": history["val_loss"][-1],
        "val_accuracy": history["val_accuracy"][-1],
        "val_precision": history["val_precision"][-1],
        "val_recall": history["val_recall"][-1],
        "val_f1": history["val_f1"][-1],
    })

df = pd.DataFrame(resultados)
df.to_csv("resultados_modelos_hibrid.csv", index=False)
print(df)
