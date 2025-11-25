#Librerías
import wfdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Ruta de archivo
record_name = 'records100/00000/00325_lr'
# Ruta del directorio donde se guardará el archivo modificado
save_dir = "ecg_etiq-umbral"

#obtención de los componentes del archivo
file_name = os.path.basename(record_name)
signals, fields = wfdb.rdsamp(record_name)
tmaño_Señal = len(signals)

# Seleccionar derivada II
ecq_signal = signals[:, 1]
#vector con indices del 1 al 1000
vector = np.arange(0, 1000)
#matriz que va a contener la señal y otras etiquetas importantes
señal_columna = np.zeros((1000, 4))
#agregamos vector a la primera columna de la matriz
señal_columna[:, 0] = vector
señal_columna[:, 1] = ecq_signal 

# Normalizar la segunda columna entre 0 y 1
señal_columna[:, 1] = np.round((señal_columna[:, 1] - np.min(señal_columna[:, 1])) / (np.max(señal_columna[:, 1]) - np.min(señal_columna[:, 1])), 2)

#Rango fijo de tamaño de filas de las matrices de ventanado
tam_masc=int(tmaño_Señal/5)
tam_vent=int(tam_masc/4)
masc = np.zeros((tam_masc, 2))
vent = np.zeros((tam_vent, 2))

def umbral_y(masc):
    # Calcular media y desviación estándar en la ventana
    media_ventana = np.mean(masc[:, 1])
    desv_ventana = np.std(masc[:, 1])
    k = 1.2 
    return media_ventana + k * desv_ventana

#funcion para detectar umbrales en X
def umbral_x(r_detect, conteo, principio, fin, r_encont):
    #Si solo hay un punto R detectado en el arreglo r_detect
    if (len(r_detect) == 1 and fin >= r_detect[-1]):
        if (len(r_detect) == 1 and fin > r_detect[-1]):    
            principio = fin+1
            fin = fin + 50
        if (len(r_detect) == 1 and fin == r_detect[-1]):    
            principio = fin+1
            fin = fin + 50
    #Si hay más de un valor R detectado en el arreglo o listado r_detect
    if (len(r_detect) > 1) and principio != fin:
        #Si en el últimó rango de busquedad de posibles puntos R se halló un R
        if r_encont == True and fin == r_detect[-1]:
            i = 1
            suma = []
            while i < len(r_detect):
                suma.append(r_detect[i]-r_detect[i-1])
                i+=1
            ajust = 1.8
            media_ventanax = np.mean(suma)
            desv_ventanax = np.std(suma)
            umbral_dinamico = int(media_ventanax + ajust * desv_ventanax) 
            principio = int(r_detect[-1])+1
            fin = int(r_detect[-1] + umbral_dinamico)
        #Si no se halló ningún R
        else:
            principio = fin+1
            fin = fin+50
    #Cuando los rangos de busquedad de inicio y fin tienen valores iguales.
    #Este caso se da cuando no hay R hallados o en las últimas busquedas no se halló R
    if principio == fin:
            principio = (conteo)*50+1
            fin = (conteo+1)*50
            if principio > 200 and fin > 200:
                principio = 100
                fin = 200
    #Retornar nuevo rango de busqueda def umbral_x
    return(principio, fin)

#Funcion para hallar puntos R hallados en el intervalo de busqueda daro por 
def hallar_rpoints(r_pos_matriz):
    #Algunas listas y variables que usaremos para guardar los puntos R encontrados
    r_list=[]
    r=[]
    posicion=[]
    x=0
    print(r_pos_matriz)

    #Cuclo en el que hallaremos los R
    while x <= (len(r_pos_matriz) - 2):
        resultado = abs(r_pos_matriz[x, 0] - r_pos_matriz[x + 1, 0])
        if x>0:
            resultado_ante = abs(r_pos_matriz[x, 0] - r_pos_matriz[x - 1, 0])
        print("Resultado de operación: "+ str(resultado))
        print("Valor actual: "+ str(r_pos_matriz[x, 0]), " Siguiente: "+ str(r_pos_matriz[x+1, 0]))
        print("Valor actual: "+ str(x), " Alcanzar: "+ str(len(r_pos_matriz[:,0]) - 2))

    #Resultado < 14 e i < que tamaño de matriz
        if resultado < 14 and x < (len(r_pos_matriz[:,0]) - 2):
            r_list.append(r_pos_matriz[x, 1])
    #Resultado < 14 e i == que tamaño de matriz    
        if resultado < 14 and x == (len(r_pos_matriz[:,0]) - 2):
            r_list.append(r_pos_matriz[x, 1])
            r_list.append(r_pos_matriz[x+1, 1])
            amp = max(r_list)
            pos = np.where(r_pos_matriz[:,1] == amp)[0][-1]
            r.append(amp)
            posicion.append(r_pos_matriz[pos,0])
            print("Posicion: "+ str(r_pos_matriz[pos,0]))
            print("Amplitud R: "+ str(amp)) 
            r_list = []
    #Si r_pos_matriz[x, 1] es un valor único que supera el umbral
        if (x > 0 and resultado > 14 and resultado_ante > 14) or (x == 0 and resultado > 14):
            r_list.append(r_pos_matriz[x, 1])
    #Resultado > 14 e i < que tamaño de matriz  o #Resultado > 14 e i == que tamaño de matriz 
        if (resultado > 14 and x < (len(r_pos_matriz[:,0]) - 2)) or (resultado > 14 and x == (len(r_pos_matriz[:,0]) - 2)):
            r_list.append(r_pos_matriz[x, 1])
            if len(r_list) > 1:
                    amp = max(r_list)
                    pos = np.where(r_pos_matriz[:,1] == amp)[0][0]  
                    r.append(amp)
                    posicion.append(r_pos_matriz[pos,0])
                    print("Posicion: "+ str(r_pos_matriz[pos,0]))
                    print("Amplitud R: "+ str(amp))
            r_list = []
        x += 1
    r_hallados = np.column_stack((posicion, r))
    return(r_hallados)

def complejo_qrs(pos_qrs, amp_qrs):
    amp_qrs = np.array(amp_qrs)
    suma = []
    umbral_R_posf = []
    umbral_R_pos = []
    umbral_R_amp = []
    # ii = 1
    # while ii < len(amp_qrs):
    #     suma.append(abs(amp_qrs[ii]-amp_qrs[ii-1]))
    #     ii+=1
    ajust = 0.5
    #media_ventanax = np.mean(suma)
    #desv_ventanax = np.std(suma)
    media_ventanax = np.mean(amp_qrs)
    print(media_ventanax)
    desv_ventanax = np.std(amp_qrs)
    print(desv_ventanax)
    umbral_R = float(media_ventanax + ajust * desv_ventanax)
    umbral_R_posf = np.array(np.where(amp_qrs >= umbral_R)[0])
    print("Umbral de R para detectar los R verdaderos: "+ str(umbral_R_posf))
    for iu in range(len(umbral_R_posf)):
        umbral_R_pos.append(pos_qrs[umbral_R_posf[iu]])
        umbral_R_amp.append(amp_qrs[umbral_R_posf[iu]])
    print("Umbral de R para detectar los R verdaderos: "+ str(umbral_R_pos))       
    print("Umbral de R para detectar los R verdaderos: "+ str(umbral_R_amp))
    # print("Posicion onda QRS: "+ str(umbral_R_pos), "Amplitud onda QRS: "+ str(umbral_R_amp))
    return (umbral_R_pos, umbral_R_amp)

def onda_t(pos_t, amp_t):
    print("Posicion onda T: "+ str(pos_t), "Amplitud onda T: "+ str(amp_t))
    return "Valor agregado"

def def_ondas(todos_pos_r, todos_amp_r, solo_rpos):
    todos_amp_t = []
    todos_pos_t = []
    todos_amp_p = []
    todos_pos_p = []
    for posicion_r in range(len(solo_rpos)-1):
        if posicion_r < len(todos_pos_r)-1:
            for posicion_todos in range(len(todos_pos_r)-1):
                if solo_rpos[posicion_r] == todos_pos_r[posicion_todos]:
                    print("Todos los puntos: "+ str(solo_rpos[posicion_r]), "Solo los R: "+ str(todos_pos_r[posicion_todos]))
                    if (posicion_r == 0 and posicion_todos == 0) and 33<abs(todos_pos_r[posicion_todos+1]-todos_pos_r[posicion_todos])<44:
                        todos_pos_t.append(todos_pos_r[posicion_todos+1])
                        todos_amp_t.append(todos_amp_r[posicion_todos+1])
                        print("Todos los puntos T: "+ str(todos_pos_t))
                    else:
                        if 10<abs(todos_pos_r[posicion_todos-1]-todos_pos_r[posicion_todos])<40:
                            todos_pos_p.append(todos_pos_r[posicion_todos-1])
                            todos_amp_p.append(todos_amp_r[posicion_todos-1])
                            print("Todos los puntos P: "+ str(todos_pos_p))
                        if 15<abs(todos_pos_r[posicion_todos+1]-todos_pos_r[posicion_todos])<45:
                            todos_pos_t.append(todos_pos_r[posicion_todos+1])
                            todos_amp_t.append(todos_amp_r[posicion_todos+1])
                            print("Todos los puntos T: "+ str(todos_pos_t))
                    break
                else:
                    print("Todos los puntos: "+ str(solo_rpos[posicion_r]), "Solo los R: "+ str(todos_pos_r[posicion_todos]))
    return (todos_pos_p, todos_amp_p, todos_pos_t, todos_amp_t)

def busc_inic_fin(bseñal_columna, blista_pos_r, blista_amp_r, onda):
    i=0
    q___pos = []
    s___pos = []
    q___amp = []
    s___amp = []
    while i <= len(blista_pos_r)-1:
        if onda == "r":
            if int(blista_pos_r[i]) >= 13 and int(blista_pos_r[i])<=len(bseñal_columna[:,0])-13:
                #Marcar los R encontrados
                bseñal_columna[int(blista_pos_r[i]),2] = 0.5555
                #Marcar los Q encontrados
                pos_min_izq = bseñal_columna[int(blista_pos_r[i]-5):int(blista_pos_r[i]), :]
                indice_local_izq = np.argmin(pos_min_izq[:, 1])
                
                bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),2] = 0.2222
                q___pos.append(bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),0])
                q___amp.append(bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),1])
                #Marcar los S encontrados
                pos_min_der = bseñal_columna[int(blista_pos_r[i]):int(blista_pos_r[i]+13), :]
                indice_local_der = np.argmin(pos_min_der[:, 1])
                bseñal_columna[int(pos_min_der[indice_local_der, 0]),2] = 0.8888
                s___pos.append(bseñal_columna[int(pos_min_der[indice_local_der, 0]),0])
                s___amp.append(bseñal_columna[int(pos_min_der[indice_local_der, 0]),1])
                 # Índices globales reales en la matriz original
                indice_global_izq = int(pos_min_izq[indice_local_izq, 0])
                indice_global_der = int(pos_min_der[indice_local_der, 0])
                # Ahora sí: marcar todo el segmento entre esos dos puntos
                bseñal_columna[indice_global_izq:indice_global_der+1, 3] = 1
            i+=1
        if onda == "p":
            if int(blista_pos_r[i]) >= 13 and int(blista_pos_r[i])<=len(bseñal_columna[:,0])-13:
                #Marcar los R encontrados
                bseñal_columna[int(blista_pos_r[i]),2] = int(2)
                #Marcar los Q encontrados
                pos_min_izq = bseñal_columna[int(blista_pos_r[i]-13):int(blista_pos_r[i]), :]
                indice_local_izq = np.argmin(pos_min_izq[:, 1])
                
                bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),2] = 2.2222
                q___pos.append(bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),0])
                q___amp.append(bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),1])
                #Marcar los S encontrados
                pos_min_der = bseñal_columna[int(blista_pos_r[i]):int(blista_pos_r[i]+13), :]
                indice_local_der = np.argmin(pos_min_der[:, 1])
                bseñal_columna[int(pos_min_der[indice_local_der, 0]),2] = 2.8888
                s___pos.append(bseñal_columna[int(pos_min_der[indice_local_der, 0]),0])
                s___amp.append(bseñal_columna[int(pos_min_der[indice_local_der, 0]),1])
                # Índices globales reales en la matriz original
                indice_global_izq = int(pos_min_izq[indice_local_izq, 0])
                indice_global_der = int(pos_min_der[indice_local_der, 0])
                # Ahora sí: marcar todo el segmento entre esos dos puntos
                bseñal_columna[indice_global_izq:indice_global_der+1, 3] = 1
            i+=1
        if onda == "t":
            if int(blista_pos_r[i]) >= 13 and int(blista_pos_r[i])<=len(bseñal_columna[:,0])-13:
                #Marcar los R encontrados
                bseñal_columna[int(blista_pos_r[i]),2] = int(3)
                #Marcar los Q encontrados
                pos_min_izq = bseñal_columna[int(blista_pos_r[i]-13):int(blista_pos_r[i]), :]
                indice_local_izq = np.argmin(pos_min_izq[:, 1])
                
                bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),2] = 3.2222
                q___pos.append(bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),0])
                q___amp.append(bseñal_columna[int(pos_min_izq[indice_local_izq, 0]),1])
                #Marcar los S encontrados
                pos_min_der = bseñal_columna[int(blista_pos_r[i]):int(blista_pos_r[i]+13), :]
                indice_local_der = np.argmin(pos_min_der[:, 1])
                bseñal_columna[int(pos_min_der[indice_local_der, 0]),2] = 3.8888
                s___pos.append(bseñal_columna[int(pos_min_der[indice_local_der, 0]),0])
                s___amp.append(bseñal_columna[int(pos_min_der[indice_local_der, 0]),1])
                #cambiar todas las posiciones
                # Índices globales reales en la matriz original
                indice_global_izq = int(pos_min_izq[indice_local_izq, 0])
                indice_global_der = int(pos_min_der[indice_local_der, 0])
                # Ahora sí: marcar todo el segmento entre esos dos puntos
                bseñal_columna[indice_global_izq:indice_global_der+1, 3] = 1
            i+=1
    return(bseñal_columna, q___pos,q___amp,s___pos,s___amp)

#posiciones de los puntos del complejo
cand_r_amp = []
cand_r_pos = []
r_pos = []
r_amp = []
q_pos = []
q_amp = []
s_pos = []
s_amp = []
#Variable para activar cada vez que se encuentren puntos R
r_encont = False

#Con este for dividemos la señal principal en 5
for index in range(5):
    inicio = tam_masc*index
    masc[:, 1] = señal_columna[inicio:inicio+200, 1]
    masc[:, 0] = señal_columna[inicio:inicio+200, 0]
    conteo = 1
    #Calcular umbral Y
    # umbral_dinamico = umbral_y(masc)   
    # print("Valor de Umbral dinamico: "+ str(umbral_dinamico))

    #Funcion para hallar posibles puntos R
    #matriz de puntos que superan el umbral dinamico para hallar R
    fin_while = 0
    var = 0
    principio = 0
    fin = tam_vent
    r_pos_falso = []

    print("Estamos recorriendo la parte " + str(index) + "de la señal")
    if index == 1:
        print(index)

    #En este while hacemos recorridos de la parte actual de la señal que se está trabajando
    while fin_while <= max(masc[:, 0]):
        #Limpieza de los candidados a posibles R
        cand_r_pos.clear()
        cand_r_amp.clear()

        #Crear la ventana que va a recorrer el fragmento actual de la señal con los rangos hallados para el umbral x
        vent = np.zeros((int(fin - principio), 2))
        #si los rangos usado para la ventana local son menores al tamaño de la ventana que se recorre
        #trabajar con los números del tamaño del 0 al tamaño de la ventana recorrida
        if principio <= len(masc[:, 0]) and fin <= len(masc[:, 0]):
            vent[:, 0] = masc[int(principio):int(fin), 0]
            vent[:, 1] = masc[int(principio):int(fin), 1]
        #Si estos rangos son mayores, buscar los datos que se necesitan para el recorrido dentro de la columna 0 de la ventana
        else:
            idx_principio = np.where(masc[:, 0] == principio)[0]
            idx_fin = np.where(masc[:, 0] == fin)[0]
            if idx_principio.size > 0 and idx_fin.size > 0:
                principio = np.where(masc[:,0] == principio)[0][0]
                fin = np.where(masc[:,0] == fin)[0][0]
            else:
                # aquí principio y fin deben ser índices válidos
                if isinstance(principio, (int, np.integer)) and principio < masc.shape[0]:
                    principio = masc[principio, 0]
                else:
                    principio = masc[-1, 0]

                if isinstance(fin, (int, np.integer)) and fin < masc.shape[0]:
                    fin = masc[fin, 0]
                else:
                    fin = masc[-1, 0]
            print("Principio: "+ str(principio))
            print("Fin: "+ str(fin))
            #Crear la ventana que va a recorrer el fragmento actual de la señal con los rangos hallados para el umbral x
            vent = np.zeros((int(fin - principio), 2))
            if fin == 180:
                print(fin)
            # Convertir valores de muestra a índices en `masc`
            idx_inicio = np.where(masc[:, 0] == principio)[0]
            idx_fin = np.where(masc[:, 0] == fin)[0]

            if idx_inicio.size == 0 or idx_fin.size == 0 or idx_inicio[0] >= idx_fin[0]:
                print(f"Rango inválido: principio={principio}, fin={fin}")
                continue  # Salta esta iteración del while

            # Ahora sí: extraer la submatriz correctamente
            vent = np.zeros((int(idx_fin[0] - idx_inicio[0]), 2))
            vent[:, 0] = masc[idx_inicio[0]:idx_fin[0], 0]
            vent[:, 1] = masc[idx_inicio[0]:idx_fin[0], 1]

            #vent[:, 0] = masc[int(principio):int(fin), 0]
            #vent[:, 1] = masc[int(principio):int(fin), 1]
        umbral_dinamico = umbral_y(vent)   
        print("Valor de Umbral dinamico: "+ str(umbral_dinamico))
        #Mostrar la ventana local con los valores del rango correspondiente al umbral en la ventana recorrida 
        print("Matriz de valores a buscar posibles R: ")
        print(vent)
        print("Valor de Umbral dinamico: "+ str(umbral_dinamico))

        # #Graficar la señal capturada
        # plt.figure(figsize=(10, 4))
        # plt.plot(vent[:, 0], vent[:, 1], label=f"Iteración {index}")
        # plt.axhline(umbral_dinamico, color='r', linestyle='--', label=f"Umbral (k={index})")
        # plt.xlabel("Muestras")
        # plt.ylabel("Amplitud Normalizada")
        # plt.title(f"Señal capturada en iteración {index}")
        # plt.legend()
        # plt.grid()
        # plt.show()

    #Buscar los posibles puntos R en la ventana local
    #Los posibles R deben superar el umbral establecido
        indices = np.array(np.where(vent[:, 1] >= umbral_dinamico)[0])
        print("Cantidad de posibles puntos R: "+ str(len(indices)))
        print("Posiciones de posibles R: ")
        print(indices)
        #Guardar los posibles R en una matriz
        for i in range(len(indices)):
            cand_r_pos.append(vent[indices[i],0])
            cand_r_amp.append(vent[indices[i],1])
        print("Cantidad posiciones posibles puntos R: "+ str(cand_r_pos))
        print("Cantidad amplitudes posibles puntos R: "+ str(cand_r_amp))
        r_pos_matriz = np.column_stack((cand_r_pos, cand_r_amp))
        #si se encuentra más de un posible R ingresar a la condición y hallar el R verdadero
        if np.any(r_pos_matriz) and len(r_pos_matriz)>=1: 
            r = hallar_rpoints(r_pos_matriz)
            #si la función devuelve por lo menos un valor de R en la matriz guardarlos en el listado de arreglos
            if np.any(r):
                r_encont = True
                nuevo_fin = fin
                fin = r[-1,0]
                l=0
                while l <= (len(r)-1):
                    r_pos_falso.append(r[l,0])
                    if np.any(r_pos):
                        if abs(r[l,0]-r_pos[-1]>15):
                            r_pos.append(r[l,0])
                            r_amp.append(r[l,1])
                        else:
                           fin = nuevo_fin
                    else: 
                        r_pos.append(r[l,0])
                        r_amp.append(r[l,1])
                    l += 1
            #Si no devuelve ningún valor de R en la matriz configurar la coondición para mover los rangos de busqueda
            else:
                principio = fin
                r_encont = False
            i=0
            print(" R: "+ str(r))
        #Si no hay ningún valor de posibles R en la ventana local onfigurar la coondición para mover los rangos de busqueda
        else:
            r_encont = False
            principio = fin
        print("Cantidad posiciones puntos R: "+ str(r_pos))
        print("Cantidad amplitudes puntos R: "+ str(r_amp))
        #Llamar la función que actualiza los umbrales de busquedad para la ventana local.
        principio, fin = umbral_x(r_pos_falso, conteo, principio, fin, r_encont)
        print("Principio: "+ str(principio))
        print("Fin: "+ str(fin))
        #condiciones que permiten al while continuar ejecutandose o romperse si se supera el rango de recorrido de la ventana actual.
        if var == 1:
            fin_while = max(masc[:, 0])+100 
        if fin <=  max(masc[:, 0]) and var == 0:
            if fin_while<fin:
                fin_while = fin  
            else:
                if fin_while >= max(masc[:, 0]):
                    fin_while = max(masc[:, 0])
                    fin = max(masc[:, 0])
                    var = 1 
                else: 
                    fin_while = max(masc[:, 0])
        if fin > max(masc[:, 0]) and var == 0:
            fin =  max(masc[:, 0])+1
            fin_while = fin
            var = 1
        conteo += 1

    # # Graficar la señal capturada
    # plt.figure(figsize=(10, 4))
    # plt.plot(masc[:, 0], masc[:, 1], label=f"Iteración {index}")
    # plt.xlabel("Muestras")
    # plt.ylabel("Amplitud Normalizada")
    # plt.title(f"Señal capturada en iteración {index}")
    # plt.legend()
    # plt.grid()
    # plt.show()

lista_pos_r, lista_amp_r = complejo_qrs(r_pos, r_amp)
bseñal_columna, q_pos,q_amp,s_pos,s_amp = busc_inic_fin(señal_columna, lista_pos_r, lista_amp_r, "r")
todos_pos_p, todos_amp_p, todos_pos_t, todos_amp_t = def_ondas(r_pos, r_amp, lista_pos_r)
bseñal_columna, pi_pos,pi_amp,pf_pos,pf_amp = busc_inic_fin(señal_columna, todos_pos_p, todos_amp_p, "p")
bseñal_columna, ti_pos,ti_amp,tf_pos,tf_amp = busc_inic_fin(señal_columna, todos_pos_t, todos_amp_t, "t")

# Convertir la matriz en un DataFrame
df = pd.DataFrame(señal_columna, columns=["Muestras", "Amplitud", "QRS", "evaluación"])
# Construir la ruta de guardado usando file_name
save_path = os.path.join(save_dir, f"{file_name}.csv")
# Guardar en un archivo CSV
df.to_csv(save_path, index=False)

# Graficar la señal
# plt.figure(figsize=(12, 4))
# plt.plot(señal_columna[:, 1], label="ECG Lead II", color="purple")
# #plt.plot(umb_arr[:, 0], umb_arr[:, 1], label="ECG Lead II", color="g")
# plt.plot(lista_pos_r, lista_amp_r, 'bo', label="R")
# plt.plot(q_pos, q_amp, 'bo', label="Q")
# plt.plot(s_pos, s_amp, 'bo', label="S")
# plt.plot(todos_pos_p, todos_amp_p, 'yo', label="P")
# plt.plot(pi_pos, pi_amp, 'go', label="Q")
# plt.plot(pf_pos, pf_amp, 'yo', label="S")
# plt.plot(todos_pos_t, todos_amp_t, 'ro', label="T")
# plt.plot(ti_pos, ti_amp, 'ro', label="Q")
# plt.plot(tf_pos, tf_amp, 'ro', label="S")
# plt.xlabel("Muestras")
# plt.ylabel("Amplitud")
# plt.title("Señal ECG - Derivación II")
# plt.legend()
# plt.grid()
# plt.show()