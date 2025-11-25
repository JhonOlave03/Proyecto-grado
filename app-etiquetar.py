import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox

# Cargar los datos desde un archivo CSV
from tkinter import filedialog
import os

def seleccionar_archivo():
    # Iniciar ventana oculta para usar el diálogo de archivos
    root = tk.Tk()
    root.withdraw()

    filename = filedialog.askopenfilename(
        title="Selecciona el archivo CSV de ECG",
        filetypes=[("Archivos CSV", "*.csv")],
        initialdir=os.getcwd()
    )
    return filename

    

def lanzar_etiquetador(filename):
    data = pd.read_csv(filename, header=0).values
    etiquetas_dict = {
        "QRS_inicio": 0.2222,
        "QRS_medio": 0.5555,
        "QRS_fin": 0.8888,
        "P_inicio": 2.2222,
        "P_fin": 2.8888,
        "T_inicio": 3.2222,
        "T_fin": 3.8888,
        "Eliminar etiqueta": "Eliminar etiqueta"
    }
    # Extraer columnas relevantes
    signal = data[:, 1]
    labels = data[:, 2]
    fragmentos = data[:, 3]

    # fig, ax = plt.subplots(figsize=(12, 6))
    # plt.tight_layout()
    # ax.plot(signal)
    # ax.scatter(np.where(labels == 0.5555)[0], signal[labels == 0.5555], color='green', label='R')
    # ax.scatter(np.where(labels == 0.2222)[0], signal[labels == 0.2222], color='red', label='Q')
    # ax.scatter(np.where(labels == 0.8888)[0], signal[labels == 0.8888], color='yellow', label='S')
    # ax.scatter(np.where(labels == 2.2222)[0], signal[labels == 2.2222], color='violet', label='pi')
    # ax.scatter(np.where(labels == 2.8888)[0], signal[labels == 2.8888], color='violet', label='pf')
    # ax.scatter(np.where(labels == 2)[0], signal[labels == 2], color='violet', label='p')
    # ax.scatter(np.where(labels == 3)[0], signal[labels == 3], color='pink', label='t')
    # ax.scatter(np.where(labels == 3.2222)[0], signal[labels == 3.2222], color='pink', label='ti')
    # ax.scatter(np.where(labels == 3.8888)[0], signal[labels == 3.8888], color='pink', label='tf')
    # ax.set_title("Señal ECG con etiquetas")
    # ax.legend()

    fig, ax = plt.subplots(figsize=(12, 6))
    plt.tight_layout()
    ax.plot(signal)

    # Diccionario de etiquetas y sus textos
    etiquetas_valores = {
        0.2222: 'q', 0.5555: 'r', 0.8888: 's',
        2.2222: 'pi', 2.8888: 'pf',
        3.2222: 'ti', 3.8888: 'tf'
    }

    # Colores opcionales por tipo
    colores = {
        0.2222: 'red', 0.5555: 'green', 0.8888: 'yellow',
        2.2222: 'violet', 2.8888: 'violet',
        3.2222: 'pink', 3.8888: 'pink'
    }

    # Dibujar puntos y etiquetas
    for valor, texto in etiquetas_valores.items():
        indices = np.where(np.isclose(labels, valor, atol=1e-4))[0]
        ax.scatter(indices, signal[indices], color=colores[valor], label=texto)
        for idx in indices:
            ax.annotate(texto, (idx, signal[idx]),
                        textcoords="offset points", xytext=(0, 8),
                        ha='center', fontsize=12, color=colores[valor])
    
    ax.set_title("Señal ECG con etiquetas")
    ax.legend()
    plt.draw()


    def update_plot():
        ax.clear()
        ax.plot(signal, label='Señal ECG')
        ax.scatter(np.where(labels == 0.5555)[0], signal[labels == 0.5555], color='green', label='Etiqueta R')
        ax.scatter(np.where(labels == 0.2222)[0], signal[labels == 0.2222], color='red', label='Etiqueta Q')
        ax.scatter(np.where(labels == 0.8888)[0], signal[labels == 0.8888], color='yellow', label='Etiqueta S')
        ax.scatter(np.where(labels == 2.2222)[0], signal[labels == 2.2222], color='violet', label='pi')
        ax.scatter(np.where(labels == 2.8888)[0], signal[labels == 2.8888], color='violet', label='pf')
        ax.scatter(np.where(labels == 3.2222)[0], signal[labels == 3.2222], color='pink', label='ti')
        ax.scatter(np.where(labels == 3.8888)[0], signal[labels == 3.8888], color='pink', label='tf')
        ax.set_title("Señal ECG con etiquetas")
        ax.legend()
        plt.draw()

    def onclick(event):
        if event.button == 3 and event.xdata is not None and event.ydata is not None:
            index = round(event.xdata)
            if 0 <= index < len(labels):
                selection_window = tk.Toplevel()
                selection_window.title("Seleccionar Etiqueta")
                selection_window.geometry("250x150")

                tk.Label(selection_window, text="Elige un valor:").pack(pady=5)

                selected_value = tk.StringVar(value="QRS_inicio")
                combo = ttk.Combobox(selection_window, textvariable=selected_value, 
                                    values=list(etiquetas_dict.keys()), state="readonly")
                combo.pack(pady=5)

                def buscar_pareja_y_marcar(idx, etiqueta):
                    is_min = np.isclose(etiqueta % 1, 0.2222, atol=1e-3)
                    is_max = np.isclose(etiqueta % 1, 0.8888, atol=1e-3)
                    grupo = int(etiqueta)
                    counterpart = grupo + (0.8888 if is_min else 0.2222)
                    paso = 1 if is_min else -1

                    # Rango de búsqueda adaptativo por tipo de onda
                    if grupo == 3:  # onda T
                        max_rango = 35
                    elif grupo == 2:  # onda P
                        max_rango = 25
                    else:  # complejo QRS
                        max_rango = 17

                    for offset in range(1, max_rango+1):
                        i = idx + paso * offset
                        if i < 0 or i >= len(labels):
                            break
                        
                        print(f"→ Evaluando índice {i} con etiqueta {labels[i]}")
                        if np.isclose(labels[i], counterpart, atol=1e-3):
                            subgrupo = labels[min(idx, i):max(idx, i)+1]
                            print(f"Encontrado {counterpart} en {i}. Subgrupo: {subgrupo}")
                            if any((np.isclose(l % 1, 0.2222) or np.isclose(l % 1, 0.8888)) and int(l) != grupo for l in subgrupo):
                                print("Hay otra onda diferente en el camino. No se marca.")
                                return
                            print("Fragmento válido. Marcando con 1111")
                            fragmentos[min(idx, i):max(idx, i)+1] = 1
                            return

                def limpiar_fragmento_si_se_rompe_pareja(idx, etiqueta_eliminada):
                    # Identificar si es mínimo o máximo (inicio o fin)
                    is_min = np.isclose(etiqueta_eliminada % 1, 0.2222, atol=1e-3)
                    is_max = np.isclose(etiqueta_eliminada % 1, 0.8888, atol=1e-3)

                    if not (is_min or is_max):
                        return  # No es parte de una pareja válida, no hacer nada

                    paso = 1 if is_min else -1  # Buscar hacia adelante si es inicio, hacia atrás si es fin
                    grupo = int(etiqueta_eliminada)
                    counterpart = grupo + (0.8888 if is_min else 0.2222)

                    # Rango de búsqueda adaptativo
                    if grupo == 3:
                        max_rango = 35
                    elif grupo == 2:
                        max_rango = 25
                    else:
                        max_rango = 16

                    for offset in range(1, max_rango + 1):
                        i = idx + paso * offset
                        if i < 0 or i >= len(labels):
                            break

                        if np.isclose(labels[i], counterpart, atol=1e-3):
                            start = min(idx, i)
                            end = max(idx, i)
                            print(f" Eliminando fragmento entre {start} y {end} (pareja rota)")
                            fragmentos[start:end+1] = 0
                            return

                    # Si no encontró la pareja, solo borra el punto actual
                    print(f" Solo se elimina la posición {idx}, no se encontró pareja")
                    fragmentos[idx] = 0

                def set_label():
                    nonlocal  data, signal, labels, fragmentos # Declarar global si estás modificando variables globales
                    choice = selected_value.get()
                    if choice == "Eliminar etiqueta":
                        etiqueta_original = labels[index]  # Guardar etiqueta que será eliminada
                        # Solo limpiar si era parte de una pareja etiquetable
                        if np.isclose(etiqueta_original % 1, 0.2222, atol=1e-3) or np.isclose(etiqueta_original % 1, 0.8888, atol=1e-3):
                            limpiar_fragmento_si_se_rompe_pareja(index, etiqueta_original)
                        labels[index] = 0
                        fragmentos[index] = 0

                    else:
                        valor = etiquetas_dict.get(choice)
                        print(f"→ Etiqueta agregada: {valor} en índice {index}")
                        labels[index] = valor
                        if valor in [0.2222, 0.8888, 2.2222, 2.8888, 3.2222, 3.8888]:
                            print(f"Buscando pareja para {valor}...")
                            buscar_pareja_y_marcar(index, valor)

                    # Guardar los datos modificados
                    data_to_save = pd.DataFrame(data) # Crear DataFrame a partir del array NumPy actualizado
                    try:
                        data_to_save.to_csv(filename, header=True, index=False)
                        print(f"Archivo guardado: {filename}")
                    except PermissionError:
                        print("No se pudo guardar el archivo. Verifica que no esté abierto en otro programa.")
                        selection_window.destroy() # Cerrar la ventana de selección incluso en caso de error
                        return # Salir de la función si falla el guardado

                    # ************ IMPORTANTE: Recargar los datos del archivo CSV ************
                    # Esto asegura que el array 'data' en memoria refleje el último archivo guardado.
                    try:
                        reloaded_data = pd.read_csv(filename, header=0).values
                        signal = reloaded_data[:, 1]
                        labels = reloaded_data[:, 2]
                        fragmentos = reloaded_data[:, 3]
                        data = reloaded_data # Actualizar el array global 'data'
                        print(f"Datos recargados de {filename}")
                    except Exception as e:
                        print(f"Error al recargar el archivo: {e}")
                        selection_window.destroy()
                        return

                    update_plot()
                    selection_window.destroy()

                tk.Button(selection_window, text="Aceptar", command=set_label).pack(pady=5)
                selection_window.grab_set()
                selection_window.wait_window()

    fig.canvas.mpl_connect("button_press_event", onclick)
    plt.show()

while True:
    archivo = seleccionar_archivo()
    if not archivo:
        print("Proceso finalizado por el usuario.")
        break

    lanzar_etiquetador(archivo)

    continuar = messagebox.askyesno("¿Deseas continuar?", "¿Quieres etiquetar otro archivo?")
    if not continuar:
        print("Finalizado. Gracias por usar el etiquetador.")
        break
