"""Video del desafío final (2:58, 1280x720, voz neural + subtítulos).

Reconstrucción de la ZONA FALTANTE de un kero Tiwanaku: bordes de fractura (astillas)
y costados delimitados con splines cúbicos explícitos, capa reconstruida y animación 3D.

  Parte 1  0:00–0:25  Presentación de la pieza
  Parte 2  0:25–0:50  Obtención de los puntos
  Parte 3  0:50–1:15  Explicación del spline (algoritmo)
  Parte 4  1:15–2:00  Reconstrucción paso a paso (7 pasos)
  Parte 5  2:00–2:35  Animación final
  Parte 6  2:35–2:58  Conclusión

Uso:  python guion4.py  ->  python tts4.py +8%  ->  python video4.py
      (KERO_IMG=ruta\\foto.jpg para usar otra fotografía; PRUEBA=10,40 genera solo esos cuadros)
"""
import json
import os
import subprocess
import sys
import textwrap
import wave

sys.argv = ["x", "--sin-gui"]
S = os.path.dirname(os.path.abspath(__file__))
DESTINO = os.path.dirname(S)
sys.path.insert(0, DESTINO)
import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

import kero_spline as k  # noqa: E402

MP4 = os.path.join(DESTINO, "video_reconstruccion_kero.mp4")
SRT = os.path.join(DESTINO, "video_reconstruccion_kero.srt")
FPS, W, H = 15, 1280, 720
PARTES = {1: ("Presentación de la pieza", 0, 25), 2: ("Obtención de los puntos", 25, 50),
          3: ("Explicación del spline cúbico", 50, 75), 4: ("Reconstrucción paso a paso", 75, 120),
          5: ("Animación final", 120, 155), 6: ("Conclusión", 155, 178)}
TOTAL = 178.0
PASOS7 = ["Pieza\noriginal", "Zona\nseleccionada", "Puntos de\ncontrol", "Primeros\nsegmentos",
          "Spline\ncompleto", "Reconstrucción\ndigital", "Resultado\nfinal"]
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

# ---------------------------------------------------------------- guion, audio y subtítulos
guion = json.load(open(os.path.join(S, "guion4.json"), encoding="utf-8"))
wavs = [wave.open(os.path.join(S, "audio4", f"s{i}.wav")) for i in range(len(guion))]
SR = wavs[0].getframerate()
dur_voz = [w.getnframes() / SR for w in wavs]
inicio, dur = [], []
for p, (_, t0, t1) in PARTES.items():
    idx = [i for i, g in enumerate(guion) if g["parte"] == p]
    extra = (t1 - t0 - sum(dur_voz[i] for i in idx)) / len(idx)
    assert extra > 0.3, f"la parte {p} no entra en su tiempo"
    t = t0
    for i in idx:
        inicio.append(t)
        dur.append(dur_voz[i] + extra)
        t += dur_voz[i] + extra
inicio = np.array(inicio)
LEAD = 0.3

pista = np.zeros(int(TOTAL * SR), np.int16)
for i, w in enumerate(wavs):
    w.rewind()
    datos = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    a = int((inicio[i] + LEAD) * SR)
    pista[a:a + len(datos)] = datos[:len(pista) - a]
AUDIO = os.path.join(S, "narracion4.wav")
with wave.open(AUDIO, "wb") as o:
    o.setnchannels(1), o.setsampwidth(2), o.setframerate(SR)
    o.writeframes(pista.tobytes())


def ts(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


with open(SRT, "w", encoding="utf-8") as f:
    for i, g in enumerate(guion):
        f.write(f"{i + 1}\n{ts(inicio[i] + LEAD)} --> {ts(inicio[i] + LEAD + dur_voz[i] + 0.2)}\n"
                f"{textwrap.fill(g['texto'], 60)}\n\n")

# ---------------------------------------------------------------- datos del sistema
IMG = os.environ.get("KERO_IMG", k.RUTA_DEMO_ROTO)
recon, _ = k.obtener_reconstruccion(IMG)
info, zona = recon.imagen, recon.zona
rgb = info["rgb"]
esc, eje, abajo, arriba = info["escala"], info["eje_x"], info["abajo"], info["arriba"]
za, zb = recon.lagunas[0]
BS, BI = zona["bordes"]
med = recon.medidas()
COL_SEG = ["#ff6b6b", "#ffb347", "#ffe066", "#8ce99a", "#63e6be", "#2ec4d6", "#74c0fc",
           "#9775fa", "#e599f7", "#f783ac", "#ffa94d", "#a9e34b", "#66d9e8", "#748ffc", "#ff8787"]

# Algoritmo del spline natural (Burden–Faires) sobre el borde superior, paso a paso
XB, AB = BS["x"], BS["z"]
NB = len(XB) - 1
HB = np.diff(XB)
ALFA = np.zeros(NB + 1)
for i in range(1, NB):
    ALFA[i] = 3 / HB[i] * (AB[i + 1] - AB[i]) - 3 / HB[i - 1] * (AB[i] - AB[i - 1])
MAT = np.zeros((NB + 1, NB + 1))
MAT[0, 0] = MAT[NB, NB] = 1
for i in range(1, NB):
    MAT[i, i - 1], MAT[i, i], MAT[i, i + 1] = HB[i - 1], 2 * (HB[i - 1] + HB[i]), HB[i]
# Thomas
l_, mu, zz = np.ones(NB + 1), np.zeros(NB + 1), np.zeros(NB + 1)
for i in range(1, NB):
    l_[i] = 2 * (XB[i + 1] - XB[i - 1]) - HB[i - 1] * mu[i - 1]
    mu[i] = HB[i] / l_[i]
    zz[i] = (ALFA[i] - HB[i - 1] * zz[i - 1]) / l_[i]
CB = np.zeros(NB + 1)
BB, DB = np.zeros(NB), np.zeros(NB)
for j in range(NB - 1, -1, -1):
    CB[j] = zz[j] - mu[j] * CB[j + 1]
    BB[j] = (AB[j + 1] - AB[j]) / HB[j] - HB[j] * (CB[j + 1] + 2 * CB[j]) / 3
    DB[j] = (CB[j + 1] - CB[j]) / (3 * HB[j])
assert np.allclose(CB[:-1], BS["spline"].c[1]) and np.allclose(BB, BS["spline"].c[2])
SALTOS = []
for der in range(3):
    s = 0.0
    for i in range(1, NB):
        h = HB[i - 1]
        izq = [AB[i - 1] + BB[i - 1] * h + CB[i - 1] * h ** 2 + DB[i - 1] * h ** 3,
               BB[i - 1] + 2 * CB[i - 1] * h + 3 * DB[i - 1] * h ** 2, 2 * CB[i - 1] + 6 * DB[i - 1] * h][der]
        s = max(s, abs(izq - [AB[i], BB[i], 2 * CB[i]][der]))
    SALTOS.append(s)


def seg_borde(b, i, frac=1.0):
    x0, x1 = b["x"][i], b["x"][i + 1]
    xx = np.linspace(x0, x0 + frac * (x1 - x0), 30)
    return xx, b["spline"](xx)


def px(x, z):
    return k.zona_a_px(recon, x, z)


fig = Figure(figsize=(W / 100, H / 100), dpi=100, facecolor=k.BG)
lienzo = FigureCanvasAgg(fig)


def suave(t):
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


def ix(i):
    return str(i).translate(SUB)


# ---------------------------------------------------------------- piezas comunes
def cabecera(parte, t_global, paso=None):
    nombre, t0, t1 = PARTES[parte]
    fig.text(0.025, 0.955, "KERO TIWANAKU · SPLINES CÚBICOS", color=k.ACENTO, fontsize=11,
             weight="bold", va="center")
    fig.text(0.975, 0.955, f"Parte {parte} · {nombre}", color=k.TEXTO, fontsize=13, ha="right", va="center")
    fig.text(0.975, 0.918, f"{t0 // 60}:{t0 % 60:02d} – {t1 // 60}:{t1 % 60:02d}", color=k.TENUE,
             fontsize=10, ha="right", va="center")
    barra = fig.add_axes([0, 0, 1, 0.006])
    barra.set_axis_off()
    barra.add_patch(Rectangle((0, 0), t_global / TOTAL, 1, color=k.ACENTO))
    barra.set_xlim(0, 1), barra.set_ylim(0, 1)
    if paso is not None:
        ax = fig.add_axes([0.03, 0.855, 0.72, 0.075])
        ax.set_axis_off(), ax.set_xlim(0, 7), ax.set_ylim(0, 1)
        for j, nombre_p in enumerate(PASOS7):
            hecho, actual = j + 1 < paso, j + 1 == paso
            color = k.ACENTO if actual else (k.CARD if not hecho else "#3a2a22")
            ax.add_patch(FancyBboxPatch((j + 0.04, 0.05), 0.92, 0.9, boxstyle="round,pad=0,rounding_size=0.12",
                                        color=color, ec=k.ACENTO if hecho else k.BORDE, lw=1))
            ax.text(j + 0.5, 0.5, f"{j + 1}. {nombre_p}", ha="center", va="center", fontsize=8.5,
                    color="#16110e" if actual else (k.TEXTO if hecho else k.TENUE),
                    weight="bold" if actual else "normal", linespacing=1.05)


def subtitulo(i, t_local):
    if not (LEAD - 0.05 <= t_local <= LEAD + dur_voz[i] + 0.3):
        return
    texto = textwrap.fill(guion[i]["texto"], 66)
    n = texto.count("\n") + 1
    ax = fig.add_axes([0.06, 0.03, 0.88, 0.04 + 0.05 * n])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.08",
                                transform=ax.transAxes, color="black", alpha=0.8))
    ax.text(0.5, 0.5, texto, ha="center", va="center", color="white", fontsize=19,
            transform=ax.transAxes, linespacing=1.3)


def foto(rect, titulo=None, imagen=None):
    ax = fig.add_axes(rect)
    ax.imshow(rgb if imagen is None else imagen)
    ax.set_axis_off()
    if titulo:
        ax.set_title(titulo, color=k.TEXTO, fontsize=13)
    return ax


def tarjeta(x, y, filas, t, t0=0.3, paso=0.45, ancho=0.4, alto_fila=0.07, tam=15):
    for j, (et, val, color) in enumerate(filas):
        a = suave((t - t0 - paso * j) / 0.35)
        yy = y - alto_fila * j
        if et:
            fig.text(x, yy, et, color=k.TENUE, fontsize=tam - 3, alpha=a, va="center")
            fig.text(x + ancho, yy, val, color=color, fontsize=tam, alpha=a, ha="right", va="center",
                     weight="bold")
        else:
            fig.text(x, yy, val, color=color, fontsize=tam, alpha=a, va="center")


def grafico_borde(rect, titulo=None, bordes=(BS,)):
    ax = fig.add_axes(rect)
    k.estilo_2d(ax)
    ax.tick_params(labelsize=10)
    lo = min(b["z"].min() for b in bordes) - 0.3
    hi = max(b["z"].max() for b in bordes) + 0.35
    ax.set_xlim(-4.3, 4.3)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("x = distancia al eje (cm)", fontsize=12)
    ax.set_ylabel("z = altura (cm)", fontsize=12)
    if titulo:
        ax.set_title(titulo, color=k.TEXTO, fontsize=13)
    return ax


def puntos_borde(ax, b, cuantos=None, etiquetas=True, tam=8, color=k.DORADO):
    m = len(b["x"]) if cuantos is None else int(np.ceil(cuantos))
    ax.plot(b["x"][:m], b["z"][:m], "o", color=color, ms=tam, mec="black", mew=0.8, zorder=6)
    if etiquetas:
        for i in range(m):
            ax.text(b["x"][i], b["z"][i] + 0.07, f"P{ix(i)}", color=k.TEXTO, fontsize=9, ha="center",
                    va="bottom", zorder=7)


def borde_crudo(b):
    return (b["u"] - eje) * esc, (abajo - b["v"]) * esc


def puntos_foto(ax, b, cuantos=None, color=k.DORADO, tam=6):
    m = len(b["x"]) if cuantos is None else int(np.ceil(cuantos))
    u, v = px(b["x"][:m], b["z"][:m])
    ax.plot(u, v, "o", color=color, ms=tam, mec="black", mew=0.7, zorder=6)


def perfil_foto(ax, cuantos=None):
    m = len(recon.z_nodos) if cuantos is None else int(np.ceil(cuantos))
    for s in (1, -1):
        u, v = px(s * recon.r_nodos[:m], recon.z_nodos[:m])
        ax.plot(u, v, "o", color=k.ROJO_NODO, ms=5, mec="white", mew=0.6, zorder=6)


def costados_foto(ax, frac=1.0, lw=2.2):
    zs = np.linspace(za, za + frac * (zb - za), 60)
    for s in (1, -1):
        u, v = px(s * recon.radio(zs), zs)
        ax.plot(u, v, color=k.AZUL_SPLINE, lw=lw)


def capa_region(ax, alpha=0.32):
    capa = np.zeros(zona["region"].shape + (4,))
    capa[zona["region"]] = to_rgba(k.CIAN, alpha)
    ax.imshow(capa)


def codigo(rect, lineas, t=99, titulo="kero_spline.py", tam=11):
    ax = fig.add_axes(rect)
    ax.set_axis_off(), ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                color="#0d0f12", ec=k.BORDE, lw=1))
    ax.text(0.03, 0.95, titulo, color=k.TENUE, fontsize=9, va="top")
    paso = 0.84 / max(len(lineas), 1)
    for j, ln in enumerate(lineas):
        a = suave((t - 0.3 - 0.2 * j) / 0.3)
        color = k.TENUE if ln.lstrip().startswith("#") else k.TEXTO
        if "CubicSpline(" in ln or "plot_surface" in ln:
            color = k.DORADO
        ax.text(0.03, 0.86 - paso * j, ln, color=color, fontsize=tam, family="monospace", va="top", alpha=a)


def kero3d(rect, azim, prog=1.0, titulo=None, calidad=0.6, bordes=True):
    ax = fig.add_axes(rect, projection="3d")
    k.dibujar_3d_zona(ax, recon, azim, 18, prog, calidad=calidad, bordes=bordes)
    if titulo:
        fig.text(rect[0] + rect[2] / 2, min(rect[1] + rect[3], 0.81), titulo, color=k.TEXTO,
                 fontsize=13, ha="center")
    return ax


def leyenda(x, y, items, tam=13):
    for j, (color, texto) in enumerate(items):
        fig.add_artist(Rectangle((x, y - 0.11 * j), 0.018, 0.035, color=color, transform=fig.transFigure))
        fig.text(x + 0.025, y + 0.017 - 0.11 * j, texto, color=k.TEXTO, fontsize=tam, va="center")


# ---------------------------------------------------------------- PARTE 1
def e_titulo(t, d, g):
    fig.text(0.05, 0.72, "Reconstrucción digital\nde un Kero Tiwanaku", color=k.TEXTO, fontsize=38,
             weight="bold", va="center", linespacing=1.15)
    fig.text(0.05, 0.555, "Interpolación con splines cúbicos · Python", color=k.TENUE, fontsize=16)
    cadena = ["Pieza", "Puntos de control", "Spline cúbico", "Reconstrucción", "Animación"]
    for j, c in enumerate(cadena):
        a = suave((t - 0.6 - 0.45 * j) / 0.35)
        fig.text(0.05, 0.47 - 0.05 * j, ("→ " if j else "   ") + c, color=k.CIAN if j else k.ACENTO,
                 fontsize=15, alpha=a)
    kero3d([0.5, 0.15, 0.48, 0.74], -70 + 50 * t / d, bordes=False)


def e_ficha(t, d, g):
    foto([0.04, 0.2, 0.42, 0.62], "Fotografía de la pieza")
    tarjeta(0.52, 0.78, [("Pieza", "Kero (vaso ceremonial)", k.TEXTO),
                         ("Cultura", "Tiwanaku · Bolivia", k.TEXTO),
                         ("Material", "Cerámica pintada", k.TEXTO),
                         ("Altura", f"{med['altura']:.1f} cm", k.TEXTO),
                         ("Diámetro de boca", f"{2 * med['boca']:.1f} cm", k.TEXTO),
                         ("Decoración", "grecas escalonadas, rombos", k.DORADO),
                         ("Estado", "dos fragmentos", k.ROJO_NODO)], t, ancho=0.42, paso=0.35)


def e_zona(t, d, g):
    ax = foto([0.04, 0.2, 0.42, 0.62], "Zona faltante")
    a = suave(t / 1.0)
    capa = np.zeros(zona["faltante"].shape + (4,))
    capa[zona["faltante"]] = to_rgba(k.DORADO, 0.55 * a)
    ax.imshow(capa)
    ax.text(eje, (zona["v0"] + zona["v1"]) / 2, "FALTA", color="#16110e", fontsize=18, ha="center",
            va="center", weight="bold", alpha=a)
    tarjeta(0.52, 0.74, [("Zona perdida", "toda la cintura", k.DORADO),
                         ("Altura", f"z ≈ {za:.1f} – {zb:.1f} cm", k.TEXTO),
                         ("Área del hueco (vista frontal)", f"{zona['faltante'].sum() * esc ** 2:.1f} cm²", k.CIAN),
                         ("Fragmentos", "boca + base", k.TEXTO)], t, ancho=0.42)


def e_justifica(t, d, g):
    ax = foto([0.04, 0.2, 0.42, 0.62], "Límites de la zona")
    p = suave(t / (0.5 * d))
    for b in (BS, BI):
        n = max(2, int(len(b["u"]) * p))
        ax.plot(b["u"][:n], b["v"][:n], color=k.VERDE, lw=2.5)
    if t > 0.5 * d:
        costados_foto(ax, suave((t - 0.5 * d) / (0.3 * d)))
    fig.text(0.52, 0.8, "¿Por qué esta zona?", color=k.VERDE, fontsize=18, weight="bold")
    tarjeta(0.52, 0.71, [(None, "• Borde superior astillado (picos y valles)", k.TEXTO),
                         (None, "• Borde inferior astillado", k.TEXTO),
                         (None, "• Costados: el perfil del vaso", k.AZUL_SPLINE),
                         (None, "• Dentro: el material perdido", k.DORADO)], t, t0=0.6, paso=0.8,
            alto_fila=0.08, tam=14)


# ---------------------------------------------------------------- PARTE 2
def e_foto(t, d, g):
    ax = foto([0.04, 0.2, 0.42, 0.62], "Imagen original")
    a = suave((t - 0.5) / 0.8)
    xb = eje - recon.radio(recon.zmax) / esc - 25
    ax.add_patch(FancyArrowPatch((xb, abajo), (xb, arriba), arrowstyle="<->", mutation_scale=18,
                                 color=k.CIAN, lw=2, alpha=a))
    ax.text(xb - 8, (abajo + arriba) / 2, "13 cm", color=k.CIAN, fontsize=14, rotation=90,
            ha="right", va="center", alpha=a, weight="bold")
    alto, ancho = rgb.shape[:2]
    fig.text(0.52, 0.8, "Fuente de los datos", color=k.ACENTO, fontsize=18, weight="bold")
    tarjeta(0.52, 0.71, [("Archivo", os.path.basename(IMG), k.TEXTO),
                         ("Resolución", f"{ancho} × {alto} px", k.TEXTO),
                         ("Escala", f"1 px = {esc * 10:.3f} mm", k.CIAN),
                         ("Origen de x", "eje de simetría", k.TEXTO),
                         ("Origen de z", "base del vaso", k.TEXTO)], t, t0=0.8, ancho=0.42)


def e_barrido(t, d, g):
    ax = foto([0.03, 0.2, 0.4, 0.62], "OpenCV: barrido por columnas")
    for c in info["contornos"]:
        ax.plot(c[:, 0, 0], c[:, 0, 1], color=k.VERDE, lw=1.2, alpha=0.6)
    u0, u1 = min(BS["u"][0], BI["u"][0]), max(BS["u"][-1], BI["u"][-1])
    p = suave(t / (0.85 * d))
    uc = u0 + p * (u1 - u0)
    ax.axvline(uc, color=k.CIAN, lw=1.5)
    gx = grafico_borde([0.52, 0.28, 0.44, 0.52], "Bordes de fractura medidos", bordes=(BS, BI))
    gx.set_ylim(BI["z"].min() - 0.4, BS["z"].max() + 0.4)
    for b, col in ((BS, k.DORADO), (BI, k.ACENTO)):
        sel = b["u"] <= uc
        ax.plot(b["u"][sel], b["v"][sel], color=col, lw=2.5)
        x, z = borde_crudo(b)
        gx.plot(x[sel], z[sel], color=col, lw=2)
        j = np.searchsorted(b["u"], uc)
        if 0 < j < len(b["u"]):
            ax.plot(uc, b["v"][j], "o", color=col, ms=8, mec="white")
    gx.axhspan(BI["z"].max(), BS["z"].min(), color=k.DORADO, alpha=0.08)
    gx.text(0, (BI["z"].max() + BS["z"].min()) / 2, "hueco", color=k.DORADO, fontsize=14, ha="center",
            va="center")


def e_puntos(t, d, g):
    ax = foto([0.03, 0.2, 0.4, 0.62], "Puntos de control")
    p = suave(t / (0.7 * d))
    for b, col in ((BS, k.DORADO), (BI, k.ACENTO)):
        ax.plot(b["u"], b["v"], color=col, lw=1, alpha=0.6)
        puntos_foto(ax, b, 1 + (len(b["x"]) - 1) * p, color=col)
    perfil_foto(ax, 1 + (len(recon.z_nodos) - 1) * suave((t - 0.4 * d) / (0.4 * d)))
    gx = grafico_borde([0.52, 0.28, 0.44, 0.52], None, bordes=(BS, BI))
    gx.set_ylim(BI["z"].min() - 0.4, BS["z"].max() + 0.4)
    for b, col in ((BS, k.DORADO), (BI, k.ACENTO)):
        x, z = borde_crudo(b)
        gx.plot(x, z, color=col, lw=1, alpha=0.5)
        puntos_borde(gx, b, 1 + (len(b["x"]) - 1) * p, etiquetas=False, tam=7, color=col)
    leyenda(0.52, 0.84, [(k.DORADO, f"borde superior · {len(BS['x'])}")], tam=11)
    leyenda(0.69, 0.84, [(k.ACENTO, f"borde inferior · {len(BI['x'])}")], tam=11)
    leyenda(0.86, 0.84, [(k.ROJO_NODO, f"perfil · {len(recon.z_nodos)}")], tam=11)


def tabla(rect, b, titulo, color, t, t0=0.2):
    ax = fig.add_axes(rect)
    n = len(b["x"])
    ax.set_axis_off(), ax.set_xlim(0, 1), ax.set_ylim(0, n + 2)
    ax.text(0.5, n + 1.5, titulo, color=color, fontsize=12, ha="center", weight="bold")
    for c, x in zip(["i", "xᵢ (cm)", "zᵢ (cm)"], [0.12, 0.5, 0.85]):
        ax.text(x, n + 0.5, c, color=k.TENUE, fontsize=10.5, ha="center")
    for i in range(n):
        a = suave((t - t0 - 0.12 * i) / 0.25)
        yy = n - 0.5 - i
        for val, x, fam in [(f"P{ix(i)}", 0.12, "sans-serif"), (f"{b['x'][i]:+.2f}", 0.5, "monospace"),
                            (f"{b['z'][i]:.2f}", 0.85, "monospace")]:
            ax.text(x, yy, val, color=k.TEXTO, fontsize=10.5, ha="center", va="center", family=fam, alpha=a)


def e_tabla(t, d, g):
    fig.text(0.04, 0.84, "Coordenadas utilizadas   Pᵢ = (xᵢ, zᵢ)", color=k.TEXTO, fontsize=16, weight="bold")
    tabla([0.03, 0.17, 0.22, 0.64], BS, "Borde superior", k.DORADO, t)
    tabla([0.26, 0.17, 0.22, 0.64], BI, "Borde inferior", k.ACENTO, t, t0=0.5)
    ax = foto([0.52, 0.2, 0.45, 0.62], "x: horizontal desde el eje · z: altura")
    ax.axvline(eje, color=k.AMBAR, ls="-.", lw=1.3)
    for b, col in ((BS, k.DORADO), (BI, k.ACENTO)):
        puntos_foto(ax, b, color=col)
    u, v = px(BS["x"][4], BS["z"][4])
    ax.add_patch(FancyArrowPatch((eje, v), (u, v), arrowstyle="<->", mutation_scale=12, color=k.CIAN, lw=1.8))
    ax.text((eje + u) / 2, v - 8, "x", color=k.CIAN, fontsize=14, ha="center")
    ax.add_patch(FancyArrowPatch((u, abajo), (u, v), arrowstyle="<->", mutation_scale=12, color=k.CIAN, lw=1.8))
    ax.text(u - 8, (abajo + v) / 2, "z", color=k.CIAN, fontsize=14, ha="right")


# ---------------------------------------------------------------- PARTE 3 · algoritmo
def e_explicito(t, d, g):
    fig.text(0.04, 0.83, "Spline cúbico explícito por tramos", color=k.ACENTO, fontsize=19, weight="bold")
    fig.text(0.04, 0.73, r"$S_i(x)=a_i+b_i(x-x_i)+c_i(x-x_i)^2+d_i(x-x_i)^3$", color=k.TEXTO, fontsize=19)
    fig.text(0.04, 0.66, r"$x\in[x_i,\,x_{i+1}],\quad i=0,\dots," + str(NB - 1) + r",\quad a_i=z_i$",
             color=k.TENUE, fontsize=16)
    a = suave((t - 1.2) / 0.5)
    fig.text(0.04, 0.57, "Condición de función z(x):", color=k.TENUE, fontsize=15, alpha=a)
    fig.text(0.04, 0.505, r"$x_0<x_1<\dots<x_{" + str(NB) + "}$   ✓", color=k.VERDE, fontsize=19, alpha=a)
    cadena = " < ".join(f"{v:.2f}" for v in XB[:3]) + " < … < " + f"{XB[-1]:.2f}"
    fig.text(0.04, 0.445, cadena, color=k.TEXTO, fontsize=13, family="monospace", alpha=a)
    fig.text(0.04, 0.36, f"{NB + 1} puntos → {NB} tramos → {4 * NB} incógnitas", color=k.CIAN, fontsize=15,
             alpha=suave((t - 2.5) / 0.5))
    gx = grafico_borde([0.6, 0.28, 0.37, 0.52], "Borde superior")
    puntos_borde(gx, BS, etiquetas=False)
    gx.add_patch(FancyArrowPatch((-4, gx.get_ylim()[0] + 0.08), (4, gx.get_ylim()[0] + 0.08), arrowstyle="->",
                                 mutation_scale=18, color=k.VERDE, lw=2, alpha=a))


def e_continuidad(t, d, g):
    fig.text(0.04, 0.83, "Unión de los tramos en cada nodo interior", color=k.TEXTO, fontsize=16, weight="bold")
    conds = [(r"$C^0:\ S_i(x_{i+1}) = S_{i+1}(x_{i+1})$", "misma posición", SALTOS[0]),
             (r"$C^1:\ S'_i(x_{i+1}) = S'_{i+1}(x_{i+1})$", "misma pendiente", SALTOS[1]),
             (r"$C^2:\ S''_i(x_{i+1}) = S''_{i+1}(x_{i+1})$", "misma curvatura", SALTOS[2])]
    for j, (f_, nombre, s) in enumerate(conds):
        a = suave((t - 0.3 - 1.2 * j) / 0.4)
        y = 0.72 - 0.115 * j
        fig.text(0.04, y, f_, color=k.TEXTO, fontsize=18, alpha=a)
        fig.text(0.41, y, nombre, color=k.CIAN, fontsize=15, alpha=a)
        fig.text(0.41, y - 0.04, f"salto medido: {s:.1e}", color=k.VERDE, fontsize=11, alpha=a)
    a = suave((t - 4.2) / 0.4)
    fig.text(0.04, 0.35, f"Incógnitas: 4·{NB} = {4 * NB}", color=k.DORADO, fontsize=14, alpha=a)
    fig.text(0.04, 0.3, f"Interpolación 2·{NB} + C¹ y C² 2·{NB - 1} = {4 * NB - 2}  →  faltan 2",
             color=k.DORADO, fontsize=14, alpha=a)
    gx = fig.add_axes([0.66, 0.24, 0.31, 0.54])
    k.estilo_2d(gx)
    gx.tick_params(labelsize=10)
    j = NB // 2
    for i in (j - 1, j):
        xx, yy = seg_borde(BS, i)
        gx.plot(xx, yy, color=COL_SEG[i], lw=4, label=f"S{ix(i)}")
    gx.plot(XB[j], AB[j], "o", color=k.DORADO, ms=11, mec="black", mew=1.2, zorder=5)
    gx.legend(fontsize=11, facecolor=k.CARD, edgecolor=k.BORDE, labelcolor=k.TEXTO)
    gx.set_title(f"Nodo x{ix(j)} = {XB[j]:.2f}: sin quiebre", color=k.TEXTO, fontsize=12)


def e_sistema(t, d, g):
    fig.text(0.04, 0.83, "Extremos naturales  →  sistema tridiagonal", color=k.TEXTO, fontsize=16, weight="bold")
    fig.text(0.04, 0.745, r"$S''(x_0)=S''(x_n)=0\ \Rightarrow\ c_0=c_n=0$", color=k.CIAN, fontsize=18)
    fig.text(0.04, 0.655, r"$h_{i-1}c_{i-1}+2(h_{i-1}+h_i)c_i+h_ic_{i+1}=\alpha_i$", color=k.TEXTO, fontsize=17)
    fig.text(0.04, 0.575, r"$\alpha_i=\frac{3}{h_i}(a_{i+1}-a_i)-\frac{3}{h_{i-1}}(a_i-a_{i-1})$",
             color=k.TEXTO, fontsize=17)
    fig.text(0.04, 0.49, r"$h_i=x_{i+1}-x_i$", color=k.TENUE, fontsize=16)
    fig.text(0.04, 0.41, f"Matriz {NB + 1}×{NB + 1}: solo 3 diagonales\n→ se resuelve en O(n)",
             color=k.DORADO, fontsize=14, alpha=suave((t - 2.5) / 0.5))
    ax = fig.add_axes([0.53, 0.2, 0.44, 0.62])
    p = suave(t / (0.6 * d))
    vis = np.where(np.abs(MAT) > 0, np.abs(MAT), np.nan)
    filas = int(np.ceil(p * (NB + 1)))
    vis[filas:] = np.nan
    ax.imshow(vis, cmap="YlOrBr", vmin=0, vmax=np.nanmax(np.abs(MAT)) * 1.1)
    for i in range(min(filas, NB + 1)):
        for j in range(max(0, i - 1), min(NB + 1, i + 2)):
            if MAT[i, j]:
                ax.text(j, i, f"{MAT[i, j]:.2f}".rstrip("0").rstrip("."), ha="center", va="center",
                        fontsize=6.5, color="#16110e")
    ax.set_xticks([]), ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_color(k.BORDE)
    ax.set_title("A · c = α   (borde superior)", color=k.TEXTO, fontsize=13)


# ---------------------------------------------------------------- PARTE 4 · paso a paso
def e_paso12(t, d, g):
    paso2 = t > 0.45 * d
    ax = foto([0.04, 0.2, 0.42, 0.6], "Paso 2 · zona seleccionada" if paso2 else "Paso 1 · pieza original")
    if paso2:
        a = suave((t - 0.45 * d) / 0.6)
        capa = np.zeros(zona["faltante"].shape + (4,))
        capa[zona["faltante"]] = to_rgba(k.DORADO, 0.5 * a)
        ax.imshow(capa)
        for b in (BS, BI):
            ax.plot(b["u"], b["v"], color=k.VERDE, lw=2, alpha=a)
    kero3d([0.5, 0.15, 0.48, 0.66], -70 + 30 * t / d, prog=0, bordes=False,
           titulo="Los fragmentos en 3D")
    return 2 if paso2 else 1


def e_paso3(t, d, g):
    fig.text(0.04, 0.8, "hᵢ = xᵢ₊₁ − xᵢ     αᵢ: lado derecho", color=k.TEXTO, fontsize=15, weight="bold")
    ax = fig.add_axes([0.03, 0.2, 0.48, 0.57])
    n = NB + 1
    ax.set_axis_off(), ax.set_xlim(0, 1), ax.set_ylim(0, n + 1)
    cx = [0.07, 0.3, 0.52, 0.72, 0.92]
    for c, x in zip(["i", "xᵢ", "aᵢ = zᵢ", "hᵢ", "αᵢ"], cx):
        ax.text(x, n + 0.4, c, color=k.ACENTO, fontsize=11, ha="center", weight="bold")
    for i in range(n):
        a = suave((t - 0.3 - 0.2 * i) / 0.25)
        vals = [f"{i}", f"{XB[i]:+.2f}", f"{AB[i]:.3f}", f"{HB[i]:.3f}" if i < NB else "—",
                f"{ALFA[i]:+.3f}" if 0 < i < NB else "—"]
        for val, x in zip(vals, cx):
            ax.text(x, n - 0.5 - i, val, color=k.TEXTO, fontsize=10.5, ha="center", va="center",
                    family="monospace", alpha=a)
    gx = grafico_borde([0.58, 0.28, 0.39, 0.5], None)
    puntos_borde(gx, BS, etiquetas=True, tam=7)
    y0 = gx.get_ylim()[0] + 0.08
    m = int(np.clip((t / (0.8 * d)) * NB, 1, NB))
    for i in range(m):
        gx.add_patch(FancyArrowPatch((XB[i], y0), (XB[i + 1], y0), arrowstyle="<->", mutation_scale=8,
                                     color=COL_SEG[i % 15], lw=1.2))
    gx.text(np.mean(XB[:2]), y0 + 0.05, "h₀", color=k.TEXTO, fontsize=10, ha="center")
    return 3


def e_paso4(t, d, g):
    fig.text(0.04, 0.8, "Algoritmo de Thomas (ida y vuelta)", color=k.ACENTO, fontsize=15, weight="bold")
    formulas = [r"$l_i=2(x_{i+1}-x_{i-1})-h_{i-1}\mu_{i-1}$",
                r"$\mu_i=h_i/l_i,\quad z_i=(\alpha_i-h_{i-1}z_{i-1})/l_i$",
                r"$c_j=z_j-\mu_j\,c_{j+1}$",
                r"$b_j=\frac{a_{j+1}-a_j}{h_j}-\frac{h_j(c_{j+1}+2c_j)}{3}$",
                r"$d_j=\frac{c_{j+1}-c_j}{3h_j}$"]
    for j, f_ in enumerate(formulas):
        fig.text(0.04, 0.72 - 0.085 * j, f_, color=k.TEXTO, fontsize=15, alpha=suave((t - 0.2 - 0.5 * j) / 0.4))
    ax = fig.add_axes([0.37, 0.3, 0.2, 0.5])
    ax.set_axis_off(), ax.set_xlim(0, 1), ax.set_ylim(0, NB + 1)
    for c, x in zip(["i", "cᵢ", "bᵢ", "dᵢ"], [0.08, 0.35, 0.65, 0.95]):
        ax.text(x, NB + 0.4, c, color=k.ACENTO, fontsize=10, ha="center", weight="bold")
    for i in range(NB):
        a = suave((t - 1.5 - 0.15 * i) / 0.25)
        for val, x in zip([f"{i}", f"{CB[i]:+.2f}", f"{BB[i]:+.2f}", f"{DB[i]:+.2f}"], [0.08, 0.35, 0.65, 0.95]):
            ax.text(x, NB - 0.5 - i, val, color=COL_SEG[i] if x == 0.08 else k.TEXTO, fontsize=8.5,
                    ha="center", va="center", family="monospace", alpha=a)
    gx = grafico_borde([0.63, 0.44, 0.35, 0.36], None)
    puntos_borde(gx, BS, etiquetas=False, tam=6)
    hasta = 3 * suave((t - 0.3 * d) / (0.6 * d))
    for i in range(min(int(np.ceil(hasta)), NB)):
        xx, yy = seg_borde(BS, i, min(1.0, hasta - i))
        gx.plot(xx, yy, color=COL_SEG[i], lw=3)
    i = int(np.clip(hasta, 0, 2.999))
    a = suave((t - 0.3 * d) / 0.4)
    fig.text(0.63, 0.335, f"S{ix(i)}(x) = {AB[i]:.3f} {BB[i]:+.3f}t {CB[i]:+.3f}t² {DB[i]:+.3f}t³",
             color=COL_SEG[i], fontsize=12, family="monospace", alpha=a)
    fig.text(0.63, 0.29, f"t = x − ({XB[i]:+.2f})", color=k.TENUE, fontsize=11, alpha=a)
    return 4


def e_paso5(t, d, g):
    ax = foto([0.03, 0.18, 0.45, 0.64], "Paso 5 · spline completo y zona cerrada")
    p = suave(t / (0.6 * d))
    for b in (BS, BI):
        n = len(b["x"]) - 1
        hasta = n * p
        for i in range(min(int(np.ceil(hasta)), n)):
            xx, zz_ = seg_borde(b, i, min(1.0, hasta - i))
            u, v = px(xx, zz_)
            ax.plot(u, v, color=COL_SEG[i], lw=2.6)
        puntos_foto(ax, b, tam=4)
    if t > 0.55 * d:
        costados_foto(ax, suave((t - 0.55 * d) / (0.2 * d)))
    if t > 0.78 * d:
        capa_region(ax, 0.35 * suave((t - 0.78 * d) / (0.15 * d)))
    tarjeta(0.53, 0.76, [("Borde superior", f"{len(BS['x']) - 1} tramos", k.DORADO),
                         ("Borde inferior", f"{len(BI['x']) - 1} tramos", k.ACENTO),
                         ("Costados", "perfil r(z) y su simétrico", k.AZUL_SPLINE),
                         ("Zona delimitada", f"{zona['area_cm2']:.1f} cm²", k.CIAN),
                         ("Coincidencia con el hueco", f"{100 * zona['iou']:.1f} %", k.VERDE)],
            t, t0=0.5, paso=0.9, ancho=0.43)
    return 5


# colores suavizados para ilustrar el spline del color en una columna
_m = cv2.erode(info["mascara"].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0
_s = cv2.blur(rgb.astype(np.float32) * _m[..., None], (9, 5))
_p = cv2.blur(_m.astype(np.float32), (9, 5))[..., None]
RGB_SUAVE = np.where(_p > 0.2, _s / np.maximum(_p, 1e-6), rgb)


def spline_columna(u):
    from scipy.interpolate import CubicSpline
    filas, cols = [], []
    for b, signo in ((BS, -1), (BI, 1)):
        uc = int(np.clip(u, b["u"][0], b["u"][-1]))
        borde = b["v"][uc - b["u"][0]]
        for o in (6, 11, 16):
            f = int(round(borde + signo * o))
            if _m[f, uc]:
                filas.append(f)
                cols.append(RGB_SUAVE[f, uc])
    filas, cols = np.array(filas), np.array(cols, float)
    orden = np.argsort(filas)
    filas, cols = filas[orden], cols[orden]
    return filas, cols, CubicSpline(filas, cols, bc_type="natural")


COLS_OK = [u for u in np.flatnonzero(zona["relleno"].any(axis=0)) if len(spline_columna(u)[0]) == 6]


def e_paso6(t, d, g):
    p = suave(t / (0.85 * d))
    uc = int(COLS_OK[0] + p * (COLS_OK[-1] - COLS_OK[0]))
    img = rgb.copy()
    sel = zona["relleno"] & (np.arange(rgb.shape[1])[None, :] <= uc)
    img[sel] = zona["rgb_rec"][sel]
    ax = foto([0.03, 0.18, 0.42, 0.64], "Relleno columna por columna", imagen=img)
    ax.axvline(uc, color=k.CIAN, lw=1.5)
    filas, colores, sp = spline_columna(uc)
    ax.plot([uc] * len(filas), filas, "o", color="white", ms=5, mec="black")
    gx = fig.add_axes([0.53, 0.28, 0.43, 0.5])
    k.estilo_2d(gx)
    gx.tick_params(labelsize=10)
    vv = np.linspace(filas[0], filas[-1], 120)
    for c, col in enumerate(("#ff6b6b", "#8ce99a", "#74c0fc")):
        gx.plot(vv, np.clip(sp(vv)[:, c], 0, 255), color=col, lw=2.2, label="RGB"[c])
        gx.plot(filas, colores[:, c], "o", color=col, ms=6, mec="white")
    kh = int(np.argmax(np.diff(filas)))
    gx.axvspan(filas[kh] + 1, filas[kh + 1] - 1, color=k.CIAN, alpha=0.12)
    gx.text((filas[kh] + filas[kh + 1]) / 2, 250, "hueco", color=k.CIAN, ha="center", va="top", fontsize=12)
    gx.set_ylim(0, 260)
    gx.set_xlabel("fila de la imagen (v, de arriba hacia abajo)", fontsize=11)
    gx.set_ylabel("intensidad del color", fontsize=11)
    gx.legend(fontsize=10, facecolor=k.CARD, edgecolor=k.BORDE, labelcolor=k.TEXTO, loc="lower right")
    gx.set_title(f"Spline cúbico del color en la columna u = {uc}", color=k.TEXTO, fontsize=12)
    return 6


def e_capa(t, d, g):
    p = suave(t / (0.8 * d))
    ax = fig.add_axes([0.03, 0.18, 0.4, 0.62])
    k.dibujar_reconstruida(ax, recon, progreso=p)
    ax.set_title("Capa reconstruida (2D)", color=k.TEXTO, fontsize=13)
    kero3d([0.47, 0.14, 0.5, 0.66], -60 + 20 * t / d, prog=p, titulo="Capa reconstruida (3D)")
    return 6


# ---------------------------------------------------------------- PARTE 5
def e_astillas(t, d, g):
    kero3d([0.25, 0.12, 0.5, 0.7], -70 + 140 * t / d, prog=0, titulo="Astillas reales en 3D")
    leyenda(0.04, 0.68, [(k.ACENTO, "Fragmentos originales"), (k.CIAN, "Bordes de fractura\n(splines)")])
    return 7


def e_aparece(t, d, g):
    codigo([0.03, 0.2, 0.47, 0.6], [
        "# bordes rotos: spline explícito z = F(x)",
        "F = CubicSpline(x_pts, z_pts, bc_type=\"natural\")",
        "# zona: entre los bordes y los costados",
        "region = (z < F_sup(x)) & (z > F_inf(x))",
        "         & (abs(x) <= r(z))",
        "# capa: spline del color en cada columna",
        "s = CubicSpline(filas, colores, bc_type=\"natural\")",
        "rgb_rec[objetivo, u] = s(objetivo)",
        "# 3D: superficie de revolución texturizada",
        "ax.plot_surface(R*cos(T), R*sin(T), Z, ...)"], t, tam=10.5)
    fase = 0.4 * d
    prog = suave(t / fase)
    azim = 70 + (0 if t < fase else 220 * (t - fase) / (d - fase))
    kero3d([0.52, 0.13, 0.46, 0.68], azim, prog=prog, titulo="Aparece la capa reconstruida")
    return 7


def e_lado(t, d, g, metricas=False):
    foto([0.02, 0.2, 0.28, 0.56], "ANTES")
    ax = fig.add_axes([0.31, 0.2, 0.28, 0.56])
    k.dibujar_reconstruida(ax, recon, contorno=False)
    ax.set_title("DESPUÉS (2D)", color=k.TEXTO, fontsize=13)
    if metricas:
        err = abs(med["cintura"] - k.R_CINTURA)
        tarjeta(0.62, 0.76, [("Coincidencia zona / hueco", f"{100 * zona['iou']:.1f} %", k.VERDE),
                             ("Área reconstruida", f"{zona['area_cm2']:.1f} cm²", k.CIAN),
                             ("Radio cintura (spline)", f"{med['cintura']:.2f} cm", k.CIAN),
                             ("Radio cintura (referencia)", f"{k.R_CINTURA:.2f} cm", k.TEXTO),
                             ("Error", f"{err * 10:.1f} mm", k.VERDE),
                             ("Puntos de control", f"{len(BS['x'])} + {len(BI['x'])} + {len(recon.z_nodos)}",
                              k.TEXTO)], t, ancho=0.34, tam=14)
    else:
        kero3d([0.6, 0.14, 0.39, 0.66], 160 + 90 * t / d, titulo="DESPUÉS (3D)", bordes=False)
    return 7


def e_metricas(t, d, g):
    return e_lado(t, d, g, metricas=True)


# ---------------------------------------------------------------- PARTE 6
CONCL = [("Qué se reconstruyó", f"La cintura del kero ({za:.1f}–{zb:.1f} cm),\nsiguiendo cada astilla de los bordes.", k.CIAN),
         ("Utilidad de los splines", "Curvas irregulares con pocos puntos;\nsistema tridiagonal rápido y estable.", k.VERDE),
         ("Limitación", "El dibujo pintado perdido no se conoce:\nse reconstruyen forma y color base.", k.AMBAR),
         ("Aplicación futura", "Impresión 3D de las partes faltantes y\ncatálogo digital de piezas del museo.", k.VIOLETA)]


def e_concl(t, d, g):
    j_actual = int(g["escena"][1]) - 1
    kero3d([0.0, 0.12, 0.42, 0.72], -70 + 25 * (t + 6 * j_actual), bordes=False)
    for j, (tit, txt, color) in enumerate(CONCL[:j_actual + 1]):
        a = 1.0 if j < j_actual else suave(t / 0.5)
        y = 0.8 - 0.155 * j
        fig.add_artist(Rectangle((0.43, y - 0.085), 0.006, 0.11, color=color, alpha=a,
                                 transform=fig.transFigure))
        fig.text(0.45, y, tit, color=color, fontsize=16, weight="bold", alpha=a)
        fig.text(0.45, y - 0.012, txt, color=k.TEXTO, fontsize=13, alpha=a, va="top", linespacing=1.25)


ESCENAS = {"titulo": e_titulo, "ficha": e_ficha, "zona": e_zona, "justifica": e_justifica,
           "foto": e_foto, "barrido": e_barrido, "puntos": e_puntos, "tabla": e_tabla,
           "explicito": e_explicito, "continuidad": e_continuidad, "sistema": e_sistema,
           "paso12": e_paso12, "paso3": e_paso3, "paso4": e_paso4, "paso5": e_paso5,
           "paso6": e_paso6, "capa": e_capa, "astillas": e_astillas, "aparece": e_aparece,
           "lado": e_lado, "metricas": e_metricas, "c1": e_concl, "c2": e_concl, "c3": e_concl,
           "c4": e_concl}


def cuadro(t):
    i = min(int(np.searchsorted(inicio, t, side="right")) - 1, len(guion) - 1)
    g = guion[i]
    tl, d = t - inicio[i], dur[i]
    fig.clear()
    paso = ESCENAS[g["escena"]](tl, d, g)
    cabecera(g["parte"], t, paso)
    subtitulo(i, tl)
    lienzo.draw()
    img = np.asarray(lienzo.buffer_rgba())[..., :3]
    cambio_parte = i == 0 or guion[i - 1]["parte"] != g["parte"]
    fin_parte = i == len(guion) - 1 or guion[i + 1]["parte"] != g["parte"]
    f_in, f_out = (0.4 if cambio_parte else 0.12), (0.4 if fin_parte else 0.12)
    fundido = min(1.0, tl / f_in, (d - tl) / f_out)
    if fundido < 1:
        img = (img * max(fundido, 0) + np.array([18, 20, 24]) * (1 - max(fundido, 0))).astype(np.uint8)
    return img


PRUEBA = os.environ.get("PRUEBA")
if PRUEBA:
    from PIL import Image
    for t in map(float, PRUEBA.split(",")):
        Image.fromarray(cuadro(t)).save(os.path.join(os.environ.get("SALIDA", S), f"p4_{t:06.1f}.png"))
    sys.exit()

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
proc = subprocess.Popen(
    [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
     "-r", str(FPS), "-i", "-", "-i", AUDIO, "-c:v", "libx264", "-pix_fmt", "yuv420p",
     "-r", "30", "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-shortest",
     "-movflags", "+faststart", MP4], stdin=subprocess.PIPE)
n_frames = int(round(TOTAL * FPS))
for f in range(n_frames):
    proc.stdin.write(np.ascontiguousarray(cuadro(f / FPS)).tobytes())
    if f % 150 == 0:
        print(f"frame {f}/{n_frames}", flush=True)
proc.stdin.close()
proc.wait()
print("listo", MP4, proc.returncode)
