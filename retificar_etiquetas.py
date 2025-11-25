# Librerías
import pandas as pd
import numpy as np
import glob
import os

ruta_base = 'ECG-Etiquetados'
patron_archivos = os.path.join(ruta_base, '*_lr.csv')
archivos_csv = sorted(glob.glob(patron_archivos))


for record_name in archivos_csv:
    print(f"🔍 Analizando archivo: {record_name}")
    # Columna con etiquetas
    data = pd.read_csv(record_name, header=0).values
    etiquetas = data[:, 2]
    longitud = len(etiquetas)

    # Pares definidos
    vector_inicio = [2.2222, 0.2222, 3.2222]  # pi, qi, ti
    vector_fin    = [2.8888, 0.8888, 3.8888]  # pf, sf, tf
    nombres_ondas = ['P', 'QRS', 'T']

    # Estructuras auxiliares
    stacks = {0: [], 1: [], 2: []}  # pila para cada tipo de onda
    errores_huerfanos = []
    errores_repetidos = []
    errores_orden = []
    orden_detectado = []
    orden_esperado = ['P', 'QRS', 'T']

    # Recorrido principal
    for i in range(longitud):
        etiqueta = etiquetas[i]

        if etiqueta == 0 or etiqueta == 0.5555:
            continue  # Ignorar puntos sin etiqueta o 'R'

        grupo = int(etiqueta)
        fraccion = round(etiqueta % 1, 4)

        if etiqueta in vector_inicio:
            tipo_idx = vector_inicio.index(etiqueta)
            nombre = nombres_ondas[tipo_idx]

            # Validar repetición de etiquetas de inicio
            if stacks[tipo_idx] and stacks[tipo_idx][-1][0] == etiqueta:
                errores_repetidos.append((i, etiqueta))
                print(f"⚠️ Repetición de etiqueta {nombre}_inicio en índice {i}")

            stacks[tipo_idx].append((etiqueta, i))
            orden_detectado.append(nombre)

        elif etiqueta in vector_fin:
            tipo_idx = vector_fin.index(etiqueta)
            nombre = nombres_ondas[tipo_idx]

            if stacks[tipo_idx]:
                stacks[tipo_idx].pop()
            else:
                errores_huerfanos.append((i, etiqueta))
                print(f"❗ Fin de pareja sin inicio ({nombre}_fin) en índice {i}")

            orden_detectado.append(nombre)

    # Validación de parejas incompletas (etiquetas huérfanas)
    for idx, pila in stacks.items():
        for etiqueta, pos in pila:
            print(f"❗ Etiqueta huérfana sin cerrar ({nombres_ondas[idx]}_inicio) en índice {pos}")
            errores_huerfanos.append((pos, etiqueta))

    # Validación del orden general (P → QRS → T)
    orden_actual = []
    for nombre in orden_detectado:
        if not orden_actual or nombre != orden_actual[-1]:
            orden_actual.append(nombre)

    orden_actual_str = " → ".join(orden_actual)
    esperado_str = " → ".join(orden_esperado)
    if orden_actual != orden_esperado:
        print(f"⚠️ Orden incorrecto de ondas detectado: {orden_actual_str}")
        print(f"   Orden esperado: {esperado_str}")
        errores_orden.append(orden_actual)

    # Resumen final
    print("\n--- RESUMEN DE VALIDACIONES ---")
    print(f"✔️ Total etiquetas analizadas: {np.sum(etiquetas != 0)}")
    print(f"🔁 Repeticiones de etiquetas: {len(errores_repetidos)}")
    print(f"❗ Etiquetas huérfanas (sin pareja): {len(errores_huerfanos)}")
    print(f"⚠️ Orden incorrecto de ondas: {'Sí' if errores_orden else 'No'}")

    fragmentos = data[:, 3]  # Columna de fragmentos (índice 3)
    # Recorremos nuevamente para marcar fragmentos válidos no etiquetados
    for tipo_idx in range(3):  # Para P, QRS, T
        inicio = vector_inicio[tipo_idx]
        fin = vector_fin[tipo_idx]

        posiciones_inicio = np.where(etiquetas == inicio)[0]
        posiciones_fin = np.where(etiquetas == fin)[0]

        # Emparejar inicios y finales en orden (simple, asume datos limpios en esta parte)
        usados_fin = set()
        for i in posiciones_inicio:
            candidatos_fin = [f for f in posiciones_fin if f > i and f not in usados_fin]
            if candidatos_fin:
                f = candidatos_fin[0]
                usados_fin.add(f)

                
                if tipo_idx == 0:       # Onda P
                        valor = 2
                elif tipo_idx == 1:     # Onda QRS
                        valor = 1
                elif tipo_idx == 2:     # Onda T
                        valor = 3
                fragmentos[i:f+1] = valor
                print(f"✅ Fragmento marcado del índice {i} al {f} para onda {nombres_ondas[tipo_idx]} con valor {valor}")

    
    # Reemplazar 1111.0 por 1 en la columna de fragmentos
    data[data[:, 3] == 1111.0, 3] = 1

    # Guardar los cambios hechos en el archivo original
    pd.DataFrame(data).to_csv(record_name, header=True, index=False)
    print(f"💾 Archivo actualizado con fragmentos marcados: {record_name}")


    # Registro del archivo analizado
    posiciones_huerfanas = [pos for pos, _ in errores_huerfanos]
    posiciones_repetidas = [pos for pos, _ in errores_repetidos]

    registro = {
        "archivo": record_name,
        "total_etiquetas": int(np.sum(etiquetas != 0)),
        "repetidas": len(errores_repetidos),
        "huerfanas": len(errores_huerfanos),
        "orden_incorrecto": bool(errores_orden),
        "pos_repetidas": ", ".join(map(str, posiciones_repetidas)),
        "pos_huerfanas": ", ".join(map(str, posiciones_huerfanas))
    }

    # Guardar en CSV
    import os

    ruta_reporte = 'reporte_validacion.csv'
    if os.path.exists(ruta_reporte):
        df_reporte = pd.read_csv(ruta_reporte)
        df_reporte = pd.concat([df_reporte, pd.DataFrame([registro])], ignore_index=True)
    else:
        df_reporte = pd.DataFrame([registro])

    df_reporte.to_csv(ruta_reporte, index=False)
    print(f"📄 Registro guardado en '{ruta_reporte}'")
