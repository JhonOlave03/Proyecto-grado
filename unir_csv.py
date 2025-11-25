import pandas as pd

# Cargar cada archivo
df_cnn = pd.read_csv("resultados_modelos_cnn.csv")
df_rnn = pd.read_csv("resultados_modelos_rnn.csv")
df_hibrid = pd.read_csv("resultados_modelos_hibrid.csv")

# Agregar columna modelo
df_cnn["modelo"] = "CNN"
df_rnn["modelo"] = "RNN"
df_hibrid["modelo"] = "Hibrid"

# Unir todos en un solo DataFrame
df = pd.concat([df_cnn, df_rnn, df_hibrid], ignore_index=True)

# Guardar si quieres un archivo unificado
df.to_csv("resultados_modelos_todos.csv", index=False)

print(df.head())


print(df.groupby("modelo")["val_f1"].describe())
import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(x="modelo", y="val_f1", data=df, hue="modelo", palette="Set2", legend=False)
sns.swarmplot(x="modelo", y="val_f1", data=df, color=".25")  # opcional, puntos individuales
plt.title("Distribución de F1 por modelo")
plt.show()


from scipy.stats import friedmanchisquare
import scikit_posthocs as sp

# Pivot: cada fila = ejecución, cada columna = modelo, valor = f1
#pivot = df.pivot(columns="modelo", values="val_f1")
pivot = df.pivot(columns="modelo", values="val_f1")


# Aseguramos que todos tengan el mismo número de runs
pivot = pivot.dropna()

# Friedman test
stat, p = friedmanchisquare(pivot["CNN"], pivot["RNN"], pivot["Hibrid"])
print("Friedman test: stat=%.4f, p=%.4f" % (stat, p))

# Post-hoc Nemenyi si Friedman es significativo
if p < 0.05:
    nemenyi = sp.posthoc_nemenyi_friedman(pivot.values)
    nemenyi.index = pivot.columns
    nemenyi.columns = pivot.columns
    print("Resultados post-hoc Nemenyi:")
    print(nemenyi)


import numpy as np

for modelo, grupo in df.groupby("modelo"):
    media = grupo["val_f1"].mean()
    std = grupo["val_f1"].std()
    n = len(grupo)
    ic95 = 1.96 * std / np.sqrt(n)
    print(f"{modelo}: {media:.3f} ± {ic95:.3f} (IC95)")
