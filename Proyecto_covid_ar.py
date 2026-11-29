# -*- coding: utf-8 -*-
"""
"""
import csv
import shutil
from collections import defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ------------------------------- Configuración -------------------------------
SEED = 42
HORIZONTE = 30                 # días por episodio
GAMMA = 0.95
EPISODIOS_ENTRENAMIENTO = 25_000
EPISODIOS_EVALUACION = 2_000
EPSILON = 0.20                 # política de comportamiento b

# Colores de los gráficos y carpeta donde se guardan (main() la actualiza).
AZUL, NARANJA, GRIS = "#4263eb", "#f08c00", "#868e96"
NOMBRE_DP = "Programación Dinámica"
NOMBRE_MC = "Monte Carlo off-policy"
NOMBRE_REF = "Nunca cuidarse "   
NOMBRES = (NOMBRE_DP, NOMBRE_MC, NOMBRE_REF)
COLORES = (AZUL, NARANJA, GRIS)
CADA_EVALUACION = 1_000        # cada cuántos episodios se evalúa la política greedy de MC
CARPETA_RESULTADOS = Path(".")

SALUD = ("Susceptible", "Infectada", "Recuperada")
LUGAR = ("Casa", "Hospital")
EXPOSICION = ("Muy baja", "Baja", "Media", "Alta", "Muy alta")
ACCIONES = ("No cuidarse", "Cuidarse")

# Estado: (salud, lugar, exposición). 3 x 2 x 5 = 30 combinaciones (15 alcanzables).
ESTADOS = list(product(range(3), range(2), range(5)))
ID_ESTADO = {estado: i for i, estado in enumerate(ESTADOS)}
N_ESTADOS = len(ESTADOS)
N_ACCIONES = len(ACCIONES)
ESTADO_INICIAL = (0, 0, 2)  # susceptible, en casa, exposición media


def limitar(valor: float, minimo: float, maximo: float) -> float:
    return max(minimo, min(maximo, valor))


def distribucion_transicion(estado, accion: int):
    """Entrega [(probabilidad, siguiente_estado, recompensa)].

    La acción es la conducta elegida por la persona durante el día. Cuidarse
    reduce la exposición futura y la probabilidad de pasar de susceptible a
    infectada. El estado contiene toda la información usada para estimar el
    siguiente estado, por lo que cumple la propiedad de Markov.
    """
    salud, lugar, exposicion = estado
    se_cuida = accion == 1
    cambio_exposicion = -1 if se_cuida else 1
    nueva_exposicion_central = int(limitar(exposicion + cambio_exposicion, 0, 4))

    # La exposición puede variar un nivel alrededor de la tendencia central.
    p_exposicion = [(limitar(nueva_exposicion_central + d, 0, 4), p)
                     for d, p in ((-1, 0.18), (0, 0.64), (1, 0.18))]
    combinados = defaultdict(float)
    for nueva_exposicion, prob_exposicion in p_exposicion:
        combinados[nueva_exposicion] += prob_exposicion

    resultados = []
    for nueva_exposicion, prob_exposicion in combinados.items():
        if salud == 0:  # susceptible
            # Con la misma exposición, cuidarse reduce la probabilidad de infección.
            p_infeccion = 0.04 + 0.105 * nueva_exposicion
            if se_cuida:
                p_infeccion *= 0.35
            p_infeccion = limitar(p_infeccion, 0.01, 0.60)
            opciones_salud = ((1, p_infeccion), (0, 1 - p_infeccion))
        elif salud == 1:  # infectada
            # Recuperarse es más probable cuando se cuida.
            p_recuperacion = (0.30 if lugar == 1 else 0.11) + (0.05 if se_cuida else 0.0)
            opciones_salud = ((2, p_recuperacion), (1, 1 - p_recuperacion))
        else:  # recuperada; inmunidad simplificada durante este horizonte
            opciones_salud = ((2, 1.0),)

        for nueva_salud, prob_salud in opciones_salud:
            nuevo_lugar = 1 if nueva_salud == 1 else 0
            siguiente = (nueva_salud, nuevo_lugar, nueva_exposicion)
            # Recompensa alta por estar sana y menor exposición; pequeño costo
            # diario de cuidarse para representar esfuerzo o incomodidad.
            recompensa = (6 if nueva_salud == 0 else -9 if nueva_salud == 1 else 4)
            recompensa -= 0.8 * nueva_exposicion
            recompensa -= 0.35 if se_cuida else 0.0
            resultados.append((prob_exposicion * prob_salud, siguiente, recompensa))

    assert abs(sum(p for p, _, _ in resultados) - 1.0) < 1e-10
    return resultados


MODELO = {(s, a): distribucion_transicion(s, a)
          for s in ESTADOS for a in range(N_ACCIONES)}


def estados_alcanzables():
    """Estados alcanzables desde el estado inicial (búsqueda en el grafo del MDP)."""
    vistos, pendientes = {ESTADO_INICIAL}, [ESTADO_INICIAL]
    while pendientes:
        estado = pendientes.pop()
        for accion in range(N_ACCIONES):
            for probabilidad, siguiente, _ in MODELO[estado, accion]:
                if probabilidad > 0 and siguiente not in vistos:
                    vistos.add(siguiente)
                    pendientes.append(siguiente)
    return vistos


ALCANZABLES = estados_alcanzables()


def valor_exacto(accion_en):
    """Retorno descontado esperado desde el estado inicial al seguir una política.

    accion_en(t, estado) -> acción. Se calcula hacia atrás con el modelo, sin
    simulación, por lo que no tiene ruido de muestreo.
    """
    v = {s: 0.0 for s in ESTADOS}
    for t in range(HORIZONTE - 1, -1, -1):
        v = {s: sum(p * (r + GAMMA * v[sp]) for p, sp, r in MODELO[s, accion_en(t, s)])
             for s in ESTADOS}
    return v[ESTADO_INICIAL]


def simular_paso(estado, accion, rng):
    u = rng.random()
    acumulada = 0.0
    opciones = MODELO[estado, accion]
    for probabilidad, siguiente, recompensa in opciones:
        acumulada += probabilidad
        if u <= acumulada:
            return siguiente, recompensa
    return opciones[-1][1], opciones[-1][2]


# ------------------------- Programación dinámica -------------------------
def programacion_dinamica():
    valores = [{s: 0.0 for s in ESTADOS} for _ in range(HORIZONTE + 1)]
    politica = [{} for _ in range(HORIZONTE)]
    for t in range(HORIZONTE - 1, -1, -1):
        for estado in ESTADOS:
            q = []
            for accion in range(N_ACCIONES):
                q.append(sum(p * (r + GAMMA * valores[t + 1][sp])
                             for p, sp, r in MODELO[estado, accion]))
            mejor = int(np.argmax(q))
            politica[t][estado] = mejor
            valores[t][estado] = q[mejor]
    return politica, valores


# ----------------- Monte Carlo off-policy: Cátedra 14 -----------------
def accion_epsilon_greedy(q_estado, rng, epsilon=EPSILON):
    """Muestrea b: política de comportamiento ε-greedy y retorna b(a|s)."""
    mejores = np.flatnonzero(np.isclose(q_estado, np.max(q_estado)))
    greedy = int(rng.choice(mejores))
    if rng.random() < epsilon:
        accion = int(rng.integers(N_ACCIONES))
    else:
        accion = greedy
    # Si hay empate, la probabilidad exacta se calcula enumerando la misma regla.
    probabilidad = 0.0
    for candidata in range(N_ACCIONES):
        p = epsilon / N_ACCIONES
        if candidata in mejores:
            p += (1 - epsilon) / len(mejores)
        if candidata == accion:
            probabilidad = p
    return accion, probabilidad


def monte_carlo_off_policy(episodios, semilla):
    """Control MC off-policy con muestreo por importancia ponderado.

    π es la política objetivo determinista greedy. b es ε-greedy y genera los
    episodios. La actualización incremental es:
        C <- C + W
        Q <- Q + (W / C) * (G - Q)
    con W la razón acumulada π(a|s) / b(a|s). Si una acción deja de coincidir
    con π, W pasa a ser 0 y se detiene el retroceso de ese episodio.
    """
    rng = np.random.default_rng(semilla)
    q = np.zeros((HORIZONTE, N_ESTADOS, N_ACCIONES))
    c = np.zeros_like(q)
    politica_objetivo = np.zeros((HORIZONTE, N_ESTADOS), dtype=int)
    historial = []
    convergencia = [{"episodio": 0, "valor_politica_greedy": valor_exacto(
        lambda t, s: int(politica_objetivo[t, ID_ESTADO[s]]))}]

    for episodio in range(1, episodios + 1):
        estado = ESTADO_INICIAL
        trayectoria = []
        total = 0.0
        for t in range(HORIZONTE):
            sid = ID_ESTADO[estado]
            accion, prob_b = accion_epsilon_greedy(q[t, sid], rng)
            siguiente, recompensa = simular_paso(estado, accion, rng)
            trayectoria.append((t, sid, estado, accion, prob_b, recompensa))
            total += recompensa
            estado = siguiente

        g = 0.0
        w = 1.0
        for t, sid, _, accion, prob_b, recompensa in reversed(trayectoria):
            g = GAMMA * g + recompensa
            c[t, sid, accion] += w
            q[t, sid, accion] += (w / c[t, sid, accion]) * (g - q[t, sid, accion])
            politica_objetivo[t, sid] = int(np.argmax(q[t, sid]))
            if accion != politica_objetivo[t, sid]:
                break
            w /= prob_b

        historial.append({"episodio": episodio, "recompensa_total": total,
                          "retorno_descontado": sum(
                              GAMMA ** t * paso[5] for t, paso in enumerate(trayectoria)
                          ),
                          "porcentaje_cuidado": 100 * sum(paso[3] for paso in trayectoria) / HORIZONTE})
        # Valor exacto (con el modelo) de la política greedy aprendida hasta ahora.
        if episodio % CADA_EVALUACION == 0 or episodio == episodios:
            convergencia.append({"episodio": episodio, "valor_politica_greedy": valor_exacto(
                lambda t, s: int(politica_objetivo[t, ID_ESTADO[s]]))})

    politica = [{estado: int(politica_objetivo[t, ID_ESTADO[estado]])
                 for estado in ESTADOS} for t in range(HORIZONTE)]
    return politica, q, historial, convergencia


# ------------------------------ Evaluación ------------------------------
def evaluar(politica, cantidad, semilla, nombre):
    rng = np.random.default_rng(semilla)
    fiestas, pasos = [], []
    for episodio in range(1, cantidad + 1):
        estado = ESTADO_INICIAL
        retorno = total = 0.0
        infectada = cuidada = 0
        for t in range(HORIZONTE):
            accion = politica[t][estado]
            siguiente, recompensa = simular_paso(estado, accion, rng)
            retorno += GAMMA ** t * recompensa
            total += recompensa
            infectada += siguiente[0] == 1
            cuidada += accion == 1
            pasos.append({
                "metodo": nombre, "episodio_evaluacion": episodio, "dia": t + 1,
                "salud_antes": SALUD[estado[0]], "lugar_antes": LUGAR[estado[1]],
                "exposicion_antes": EXPOSICION[estado[2]], "accion": ACCIONES[accion],
                "salud_despues": SALUD[siguiente[0]], "exposicion_despues": EXPOSICION[siguiente[2]],
                "infectada": int(siguiente[0] == 1), "se_cuida": int(accion == 1),
                "recompensa": recompensa
            })
            estado = siguiente
        fiestas.append({
            "metodo": nombre, "episodio_evaluacion": episodio,
            "retorno_descontado": retorno, "recompensa_total": total,
            "porcentaje_dias_infectada": 100 * infectada / HORIZONTE,
            "porcentaje_dias_cuidado": 100 * cuidada / HORIZONTE
        })
    return fiestas, pasos

def politica_fija(accion: int):
    return [{estado: accion for estado in ESTADOS} for _ in range(HORIZONTE)]


def guardar_csv(ruta, filas):
    with ruta.open("w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]), delimiter=";")
        escritor.writeheader()
        escritor.writerows(filas)


def media_movil(valores, ventana=300):
    salida = []
    suma = 0.0
    for i, valor in enumerate(valores):
        suma += valor
        if i >= ventana:
            suma -= valores[i - ventana]
        salida.append(suma / min(i + 1, ventana))
    return salida


def graficar_comparacion(resumen):
    """Compara las políticas con barras de error estándar. Guarda en CARPETA_RESULTADOS."""
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.8))
    etiquetas = [x["metodo"] for x in resumen]
    colores = [AZUL, NARANJA, GRIS][:len(resumen)]
    datos = [("retorno_descontado_medio", "error_estandar", "Retorno descontado"),
             ("porcentaje_dias_infectada", "error_estandar_infectada", "Días infectada (%)"),
             ("porcentaje_dias_cuidado", "error_estandar_cuidado", "Días con cuidado (%)")]
    for eje, (campo, campo_ee, titulo) in zip(ejes, datos):
        valores = [x[campo] for x in resumen]
        error = [x[campo_ee] for x in resumen]
        barras = eje.bar(etiquetas, valores, color=colores, yerr=error, capsize=5)
        eje.bar_label(barras, fmt="%.2f", padding=3)
        eje.set_title(titulo)
        eje.tick_params(axis="x", rotation=15)
        eje.grid(axis="y", alpha=.25)
        eje.margins(y=0.12)
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "comparacion_politicas.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar_diagrama_mdp():
    """Diagrama esquemático del MDP: salud, exposición, acciones y recompensas."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    ax.text(6.5, 7.1, "MDP de autocuidado ante COVID-19", ha="center", fontsize=14, fontweight="bold")
    ax.text(6.5, 6.7, "Estado = (salud, lugar, exposición): 15 estados alcanzables  |  "
            "Acciones: no cuidarse / cuidarse  |  T = 30 días, γ = 0,95",
            ha="center", fontsize=9.5, color="#495057")

    
    nodos = {"S": (2.3, 4.9, "Susceptible\n(en casa)", "#d3f9d8"),
             "I": (6.5, 4.9, "Infectada\n(en hospital)", "#ffe3e3"),
             "R": (10.7, 4.9, "Recuperada\n(en casa)", "#d0ebff")}
    for x, y, texto, color in nodos.values():
        ax.add_patch(Circle((x, y), 0.95, facecolor=color, edgecolor="#343a40", linewidth=1.5))
        ax.text(x, y, texto, ha="center", va="center", fontsize=10.5, fontweight="bold")

    def flecha(a, b, rad=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, linewidth=1.5,
                                     color="#343a40", connectionstyle=f"arc3,rad={rad}"))

    flecha((3.28, 4.9), (5.52, 4.9))
    ax.text(4.4, 5.12, "p_inf = 0,04 + 0,105·e'", ha="center", fontsize=9)
    ax.text(4.4, 4.45, "(× 0,35 si se cuida)", ha="center", fontsize=9, color="#2b8a3e")
    flecha((7.48, 4.9), (9.72, 4.9))
    ax.text(8.6, 5.12, "p_rec = 0,30", ha="center", fontsize=9)
    ax.text(8.6, 4.45, "(+ 0,05 si se cuida)", ha="center", fontsize=9, color="#2b8a3e")
    for x, texto in ((2.3, "1 − p_inf"), (6.5, "1 − p_rec"), (10.7, "1,0")):
        flecha((x - 0.45, 5.78), (x + 0.45, 5.78), rad=-1.6)
        ax.text(x + 0.85, 6.0, texto, ha="left", fontsize=9)

    # --- exposición (parte inferior)
    ax.text(6.5, 3.55, "Exposición e (afecta a p_inf y a la recompensa)", ha="center",
            fontsize=10.5, fontweight="bold")
    xs = [1.6, 4.05, 6.5, 8.95, 11.4]
    for x, nombre in zip(xs, EXPOSICION):
        ax.add_patch(FancyBboxPatch((x - 0.95, 2.35), 1.9, 0.75, boxstyle="round,pad=0.04",
                                    facecolor="#fff3bf", edgecolor="#343a40", linewidth=1.3))
        ax.text(x, 2.72, nombre, ha="center", va="center", fontsize=10)
    for a, b in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((a + 0.98, 2.92), (b - 0.98, 2.92), arrowstyle="-|>",
                                     mutation_scale=12, color="#c92a2a", linewidth=1.3))
        ax.add_patch(FancyArrowPatch((b - 0.98, 2.55), (a + 0.98, 2.55), arrowstyle="-|>",
                                     mutation_scale=12, color="#2b8a3e", linewidth=1.3))
    ax.text(6.5, 1.95, "No cuidarse: la exposición central sube un nivel (flechas rojas)   |   "
            "Cuidarse: baja un nivel (flechas verdes)", ha="center", fontsize=9)
    ax.text(6.5, 1.6, "Luego se agrega variación aleatoria de −1, 0 o +1 nivel con probabilidades "
            "0,18 / 0,64 / 0,18 (límites 0 y 4)", ha="center", fontsize=9, color="#495057")

    # --- recompensa
    ax.add_patch(FancyBboxPatch((0.6, 0.15), 11.8, 0.95, boxstyle="round,pad=0.05",
                                facecolor="#f1f3f5", edgecolor="#868e96"))
    ax.text(6.5, 0.78, "Recompensa diaria", ha="center", fontsize=10, fontweight="bold")
    ax.text(6.5, 0.38, "+6 susceptible  ·  +4 recuperada  ·  −9 infectada  ·  "
            "−0,8 por cada nivel de exposición  ·  −0,35 si se cuida",
            ha="center", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(CARPETA_RESULTADOS / "diagrama_mdp.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar(carpeta, historial, fiestas_dp, fiestas_mc, pasos, fiestas_ref):
    # 1. Aprendizaje por episodio: muestra solo Monte Carlo, el método que aprende por experiencia.
    retornos = [x["retorno_descontado"] for x in historial]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(range(1, len(retornos) + 1), retornos, color="#adb5bd",
            linewidth=0.35, alpha=0.35, label="Episodio individual")
    ax.plot(range(1, len(retornos) + 1), media_movil(retornos), color="#d9480f",
            linewidth=2, label="Promedio móvil (300 episodios)")
    ax.set(title="Monte Carlo off-policy: aprendizaje por episodio",
           xlabel="Episodio de entrenamiento", ylabel="Retorno descontado")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(carpeta / "aprendizaje_mc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
    resumen_propagacion = []
    colores_estado = {
        "no_infectada": "#2b8a3e",
        "infectada": "#c92a2a",
        "cuidado": "#fcc419",
    }
    for eje, nombre in zip(ejes, (NOMBRE_DP, NOMBRE_MC)):
        filas = [x for x in pasos if x["metodo"] == nombre]
        dias = list(range(1, HORIZONTE + 1))
        no_infectadas, infectadas, cuidado = [], [], []
        for dia in dias:
            grupo = [x for x in filas if x["dia"] == dia]
            porcentaje_infectada = 100 * np.mean([x["salud_despues"] == "Infectada" for x in grupo])
            porcentaje_cuidado = 100 * np.mean([x["se_cuida"] for x in grupo])
            porcentaje_no_infectada = 100 - porcentaje_infectada
            no_infectadas.append(porcentaje_no_infectada)
            infectadas.append(porcentaje_infectada)
            cuidado.append(porcentaje_cuidado)
            resumen_propagacion.append({
                "metodo": nombre,
                "dia": dia,
                "porcentaje_no_infectada_susceptible_o_recuperada": porcentaje_no_infectada,
                "porcentaje_infectada": porcentaje_infectada,
                "porcentaje_aplica_cuidado": porcentaje_cuidado,
            })
        eje.plot(dias, no_infectadas, color=colores_estado["no_infectada"],
                 marker="o", markersize=3, linewidth=2,
                 label="No infectadas (susceptibles + recuperadas)")
        eje.plot(dias, infectadas, color=colores_estado["infectada"],
                 marker="o", markersize=3, linewidth=2, label="Infectadas")
        eje.plot(dias, cuidado, color=colores_estado["cuidado"],
                 marker="o", markersize=3, linewidth=2, label="Se cuidan")
        eje.set_title(nombre)
        eje.set_xlabel("Día de la simulación")
        eje.set_xlim(1, HORIZONTE)
        eje.set_ylim(0, 100)
        eje.set_xticks(list(range(1, HORIZONTE + 1, 2)) + [HORIZONTE])
        eje.grid(alpha=.25)
    ejes[0].set_ylabel("Porcentaje de episodios (%)")
    fig.suptitle("Propagación de COVID-19 y cuidado a lo largo de 30 días", y=1.03)
    ejes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    plt.savefig(carpeta / "propagacion_y_cuidado.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # que no aparece en el informe.
    filas_ref = [x for x in pasos if x["metodo"] == NOMBRE_REF]
    for dia in range(1, HORIZONTE + 1):
        grupo = [x for x in filas_ref if x["dia"] == dia]
        porcentaje_infectada = 100 * np.mean([x["salud_despues"] == "Infectada" for x in grupo])
        resumen_propagacion.append({
            "metodo": NOMBRE_REF,
            "dia": dia,
            "porcentaje_no_infectada_susceptible_o_recuperada": 100 - porcentaje_infectada,
            "porcentaje_infectada": porcentaje_infectada,
            "porcentaje_aplica_cuidado": 100 * np.mean([x["se_cuida"] for x in grupo]),
        })
    plt.close(fig)
    plt.show()

    # 3. Comparación agregada de políticas (con error estándar en cada métrica).
    def media_y_ee(valores):
        valores = np.asarray(valores, dtype=float)
        return float(valores.mean()), float(valores.std(ddof=1) / np.sqrt(len(valores)))

    resumen = []
    for nombre, filas in ((NOMBRE_DP, fiestas_dp), (NOMBRE_MC, fiestas_mc), (NOMBRE_REF, fiestas_ref)):
        retorno, ee_retorno = media_y_ee([x["retorno_descontado"] for x in filas])
        infectada, ee_infectada = media_y_ee([x["porcentaje_dias_infectada"] for x in filas])
        cuidado, ee_cuidado = media_y_ee([x["porcentaje_dias_cuidado"] for x in filas])
        resumen.append({
            "metodo": nombre,
            "retorno_descontado_medio": retorno,
            "error_estandar": ee_retorno,
            "recompensa_total_media": float(np.mean([x["recompensa_total"] for x in filas])),
            "porcentaje_dias_infectada": infectada,
            "error_estandar_infectada": ee_infectada,
            "porcentaje_dias_cuidado": cuidado,
            "error_estandar_cuidado": ee_cuidado,
        })
    graficar_comparacion(resumen)

  
    probabilidades = []
    for accion, color in ((0, "#c92a2a"), (1, "#2b8a3e")):
        p_infeccion = []
        for exposicion in range(5):
            estado = (0, 0, exposicion)
            p_infeccion.append(sum(p for p, sp, _ in MODELO[estado, accion] if sp[0] == 1))
            probabilidades.append({"exposicion": EXPOSICION[exposicion],
                                   "accion": ACCIONES[accion],
                                   "probabilidad_infeccion": p_infeccion[-1]})
        plt.plot(range(5), np.array(p_infeccion) * 100, marker="o", color=color,
                 label=ACCIONES[accion])
    plt.xticks(range(5), EXPOSICION)
    plt.ylim(0, 100)
    plt.grid(alpha=.25)
    plt.legend()
    plt.title("Regla del MDP: cuidarse reduce la probabilidad de infección")
    plt.xlabel("Exposición del día actual")
    plt.ylabel("Probabilidad de quedar infectada al día siguiente (%)")
    plt.savefig(carpeta / "regla_infeccion.png", dpi=200, bbox_inches="tight")
    plt.close()
    guardar_csv(carpeta / "probabilidades_de_infeccion_por_accion.csv", probabilidades)
    
    fig, (ax_inf, ax_cuid) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    dias = list(range(1, HORIZONTE + 1))
    for nombre, color in ((NOMBRE_DP, AZUL), (NOMBRE_MC, NARANJA)):
        filas = [x for x in pasos if x["metodo"] == nombre]
        prob_inf = [100 * np.mean([x["salud_despues"] == "Infectada" for x in filas if x["dia"] == d]) for d in dias]
        prob_cuid = [100 * np.mean([x["se_cuida"] for x in filas if x["dia"] == d]) for d in dias]
        ax_inf.plot(dias, prob_inf, marker="o", markersize=3.5, linewidth=1.8, color=color, label=nombre)
        ax_cuid.plot(dias, prob_cuid, marker="o", markersize=3.5, linewidth=1.8, color=color, label=nombre)

    ax_inf.set_title("Probabilidad observada de estar infectada por día")
    ax_inf.set_ylabel("% de episodios")
    ax_inf.set_ylim(-2, 102)
    ax_inf.grid(alpha=0.25)
    ax_inf.legend(loc="upper right")

    ax_cuid.set_title("Decisión de cuidado por día")
    ax_cuid.set_xlabel("Día de la simulación")
    ax_cuid.set_ylabel("% de episodios")
    ax_cuid.set_ylim(-2, 102)
    ax_cuid.grid(alpha=0.25)
    ax_cuid.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(carpeta / "evolucion_diaria_infeccion_cuidado.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return resumen, resumen_propagacion
   
   

def main():
    global CARPETA_RESULTADOS
    carpeta = Path(f"resultados_covid_{datetime.now():%Y%m%d_%H%M%S}")
    carpeta.mkdir()
    CARPETA_RESULTADOS = carpeta

    politica_dp, valores_dp = programacion_dinamica()
    politica_mc, _, historial, convergencia = monte_carlo_off_policy(EPISODIOS_ENTRENAMIENTO, SEED)
    fiestas_dp, pasos_dp = evaluar(politica_dp, EPISODIOS_EVALUACION, SEED + 1, NOMBRE_DP)
    fiestas_mc, pasos_mc = evaluar(politica_mc, EPISODIOS_EVALUACION, SEED + 1, NOMBRE_MC)
    fiestas_ref, pasos_ref = evaluar(politica_fija(0), EPISODIOS_EVALUACION, SEED + 1, NOMBRE_REF)
    resumen, resumen_propagacion = graficar(
        carpeta, historial, fiestas_dp, fiestas_mc, pasos_dp + pasos_mc + pasos_ref, fiestas_ref
    )

    # Convergencia, acuerdo con DP y diagrama del MDP.
    valor_ref = valor_exacto(lambda t, s: 0)
    graficar_diagrama_mdp()

    guardar_csv(carpeta / "resumen.csv", resumen)

    politica = []
    for t in range(HORIZONTE):
        for estado in ESTADOS:
            politica.append({
                "dia": t + 1, "salud": SALUD[estado[0]],
                "lugar_actual": LUGAR[estado[1]], "exposicion": EXPOSICION[estado[2]],
                "accion_DP": ACCIONES[politica_dp[t][estado]],
                "valor_DP": valores_dp[t][estado],
                "accion_MC": ACCIONES[politica_mc[t][estado]],
            })
    guardar_csv(carpeta / "politicas_por_estado.csv", politica)
    zip_resultados = shutil.make_archive(str(carpeta), "zip", root_dir=carpeta)

    print("=== COVID MDP: autocuidado y riesgo de infección ===")
    print(f"Estados: {N_ESTADOS} (3 salud x 2 lugar x 5 exposición) | Acciones: {N_ACCIONES}")
    print(f"MC off-policy: {EPISODIOS_ENTRENAMIENTO} episodios | Evaluación: {EPISODIOS_EVALUACION} episodios")
    print(f"Valor DP del estado inicial: {valores_dp[0][ESTADO_INICIAL]:.2f}")
    for fila in resumen:
        print(f"{fila['metodo']}: retorno {fila['retorno_descontado_medio']:.2f} +/- {fila['error_estandar']:.2f}; "
              f"días infectada {fila['porcentaje_dias_infectada']:.1f}%; "
              f"días con cuidado {fila['porcentaje_dias_cuidado']:.1f}%")
    print(f"Valor exacto política greedy MC (final): {convergencia[-1]['valor_politica_greedy']:.2f} | "
          f"DP: {valores_dp[0][ESTADO_INICIAL]:.2f} | {NOMBRE_REF}: {valor_ref:.2f}")
    print("DP = 'siempre cuidarse' en todos los estados alcanzables:",
          all(politica_dp[t][e] == 1 for t in range(HORIZONTE) for e in ALCANZABLES))
    print(f"\nResultados: {carpeta.resolve()}")
    print(f"ZIP: {Path(zip_resultados).resolve()}")
   
if __name__ == "__main__":
    main()