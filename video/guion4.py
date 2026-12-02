"""Guion del video (≈3 min) con los datos reales del sistema -> guion4.json."""
import json
import os
import sys

sys.argv = ["x", "--sin-gui"]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kero_spline as k  # noqa: E402

S = os.path.dirname(os.path.abspath(__file__))
IMG = os.environ.get("KERO_IMG", k.RUTA_DEMO_ROTO)
recon, _ = k.obtener_reconstruccion(IMG)
zona = recon.zona
za, zb = recon.lagunas[0]
n_sup = len(zona["bordes"][0]["x"])
n_inf = len(zona["bordes"][1]["x"])
n_perfil = len(recon.z_nodos)
med = recon.medidas()
err_mm = abs(med["cintura"] - k.R_CINTURA) * 10
iou = round(100 * zona["iou"])


def num(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


# (parte, escena, subtítulo, voz)  — voz = None usa el mismo texto
L = [
    (1, "titulo", "Reconstrucción digital de un kero Tiwanaku con splines cúbicos: "
                  "del fragmento roto a la pieza completa.", None),
    (1, "ficha", "El kero es un vaso ceremonial de cerámica de la cultura Tiwanaku, con boca ancha, "
                 "cintura estrecha y decoración geométrica.", None),
    (1, "zona", f"Nuestra pieza llegó en dos fragmentos: falta toda la cintura, entre los "
                f"{round(za)} y los {round(zb)} cm de altura.",
     f"Nuestra pieza llegó en dos fragmentos: falta toda la cintura, entre los {round(za)} "
     f"y los {round(zb)} centímetros de altura."),
    (1, "justifica", "Elegimos esa zona porque el hueco está limitado por dos bordes astillados, "
                     "llenos de picos y valles, y por los costados del vaso.", None),

    (2, "foto", "Partimos de la fotografía original, calibrada con la altura real de 13 cm.",
     "Partimos de la fotografía original, calibrada con la altura real de trece centímetros."),
    (2, "barrido", "OpenCV separa la pieza del fondo y, columna por columna, encuentra dónde termina "
                   "el fragmento de arriba y dónde empieza el de abajo.", None),
    (2, "puntos", f"En cada borde roto tomamos {n_sup} puntos de control, en los picos y valles de las "
                  f"astillas; los costados usan {n_perfil} puntos del perfil.", None),
    (2, "tabla", "Cada punto es Pᵢ = (xᵢ, zᵢ): x es la distancia horizontal al eje y z es la altura, en cm.",
     "Cada punto es P sub i, igual a equis, zeta: equis es la distancia horizontal al eje, "
     "y zeta es la altura, en centímetros."),

    (3, "explicito", "Cada borde es una función z(x) con x creciente: usamos el spline cúbico "
                     "explícito, un polinomio de grado tres por tramo.",
     "Cada borde es una función zeta de equis, con equis estrictamente creciente: usamos el spline "
     "cúbico explícito, un polinomio de grado tres por tramo."),
    (3, "continuidad", "En cada nodo interior exigimos igual posición, igual pendiente e igual "
                       "curvatura: continuidad C⁰, C¹ y C².",
     "En cada nodo interior exigimos igual posición, igual pendiente e igual curvatura: "
     "continuidad ce cero, ce uno y ce dos."),
    (3, "sistema", f"Con extremos naturales, S'' = 0, todo se reduce a un sistema tridiagonal de "
                   f"{n_sup} ecuaciones para los coeficientes cᵢ.",
     f"Con extremos naturales, de segunda derivada cero, todo se reduce a un sistema tridiagonal "
     f"de {n_sup} ecuaciones para los coeficientes ce."),

    (4, "paso12", "Paso 1: la pieza original. Paso 2: la zona seleccionada, el hueco entre los dos "
                  "bordes de fractura.",
     "Paso uno: la pieza original. Paso dos: la zona seleccionada, el hueco entre los dos bordes de fractura."),
    (4, "paso3", "Paso 3: los puntos de control. Calculamos hᵢ, la distancia entre puntos vecinos, "
                 "y αᵢ, el lado derecho del sistema.",
     "Paso tres: los puntos de control. Calculamos hache sub i, la distancia entre puntos vecinos, "
     "y alfa sub i, el lado derecho del sistema."),
    (4, "paso4", "Paso 4: el algoritmo de Thomas resuelve el sistema; con cᵢ obtenemos bᵢ y dᵢ, "
                 "y así nacen los primeros segmentos.",
     "Paso cuatro: el algoritmo de Thomas resuelve el sistema; con ce obtenemos be y de, "
     "y así nacen los primeros segmentos."),
    (4, "paso5", f"Paso 5: los {n_sup - 1} segmentos de cada borde, unidos a los costados del perfil, "
                 "cierran la curva y delimitan toda la zona faltante.",
     f"Paso cinco: los {n_sup - 1} segmentos de cada borde, unidos a los costados del perfil, "
     "cierran la curva y delimitan toda la zona faltante."),
    (4, "paso6", "Paso 6, reconstrucción digital: en cada columna, otro spline cúbico interpola "
                 "el color entre ambos fragmentos.",
     "Paso seis, la reconstrucción digital: en cada columna, otro spline cúbico interpola el color "
     "entre el fragmento de arriba y el de abajo."),
    (4, "capa", "Así la capa reconstruida aparece de abajo hacia arriba, hasta cubrir todo el hueco.", None),

    (5, "astillas", "Paso 7, el resultado final. En 3D vemos primero las astillas reales y los bordes "
                    "calculados por los splines.",
     "Paso siete, el resultado final. En tres dimensiones vemos primero las astillas reales "
     "y los bordes calculados por los splines."),
    (5, "aparece", "Luego aparece la capa reconstruida y el kero gira completo. Cada fotograma sale "
                   "del modelo matemático, nada se dibuja a mano.", None),
    (5, "lado", "Comparación lado a lado: antes, dos fragmentos; después, la pieza completa.", None),
    (5, "metricas", f"La zona delimitada coincide en un {iou} % con el hueco real, y la cintura "
                    f"reconstruida difiere solo {num(err_mm)} mm.",
     f"La zona delimitada coincide en un {iou} por ciento con el hueco real, y la cintura "
     f"reconstruida difiere solo {num(err_mm)} milímetros."),

    (6, "c1", "Conclusión: reconstruimos la cintura del kero siguiendo cada astilla de los bordes rotos.", None),
    (6, "c2", "Los splines cúbicos describen curvas irregulares con pocos puntos y un cálculo rápido y estable.",
     None),
    (6, "c3", "Limitación: el dibujo pintado de la zona perdida no se puede conocer; reconstruimos "
              "la forma y el color base.", None),
    (6, "c4", "Aplicación futura: imprimir en 3D las partes faltantes y documentar digitalmente "
              "las piezas del museo.",
     "Aplicación futura: imprimir en tres dé las partes faltantes y documentar digitalmente "
     "las piezas del museo."),
]

datos = [{"parte": p, "escena": e, "texto": t, "voz": v or t} for p, e, t, v in L]
json.dump(datos, open(os.path.join(S, "guion4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(datos), "frases;", sum(len(d["voz"].split()) for d in datos), "palabras")
