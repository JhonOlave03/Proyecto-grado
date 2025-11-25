import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("resultados_modelos_cnn.csv")
print(df.head())
print(df["val_f1"].describe())

sns.boxplot(y="val_f1", data=df)
plt.title("Distribución de F1 por modelo")
plt.show()