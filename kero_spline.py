"""
Reconstrucción 3D y anastilosis virtual de un Kero Tiwanaku con splines cúbicos.

Consigna: "Interpolación cúbica por splines. Animación de reconstrucción de un
objeto arqueológico aplicando splines boliviano".

Flujo:
  1. Foto del kero (roto o íntegro) o perfil sintético de respaldo.
  2. OpenCV: segmentación (canal alfa / GrabCut / color de fondo / brillo),
     contorno externo, perfil (r_i, z_i) por filas, detección de lagunas de
     fractura, daño lateral y bandas decorativas (patrones pintados).
  3. scipy.interpolate.CubicSpline (bc_type='natural') sobre los nodos supervivientes.
  4. Superficie de revolución X = r(z)cosθ, Y = r(z)sinθ, Z = z, texturizada
     con los colores de la propia foto.
  5. Animación en 3 fases exportada a GIF con PillowWriter(fps=15).

Uso:
  python kero_spline.py                          -> interfaz gráfica (tkinter, modo oscuro)
  python kero_spline.py --sin-gui                -> GIF con el perfil sintético
  python kero_spline.py --sin-gui --imagen foto.jpg [--metodo auto] [--umbral 0]
  python kero_spline.py --demo                   -> crea imágenes de prueba (rota e íntegra)
"""

import argparse
import os
import subprocess
import sys
import threading
from dataclasses import dataclass, field

import cv2
import matplotlib
import numpy as np
from scipy.interpolate import CubicSpline

if "--sin-gui" in sys.argv or "--demo" in sys.argv:
    matplotlib.use("Agg")
else:
    matplotlib.use("TkAgg")

from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import LightSource, to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402,F401  (registra la proyección 3D)

DIR_SCRIPT = os.path.dirname(os.path.abspath(__file__))
RUTA_GIF = os.path.join(DIR_SCRIPT, "reconstruccion_kero_tiwanaku.gif")
RUTA_DEMO_ROTO = os.path.join(DIR_SCRIPT, "kero_roto_demo.png")
RUTA_DEMO_INTEGRO = os.path.join(DIR_SCRIPT, "kero_integro_demo.png")

# Medidas arqueológicas de referencia (cm)
ALTURA_KERO = 13.0
R_BASE, R_CINTURA, R_BOCA = 4.1, 3.3, 6.85
Z_CINTURA = 6.5
FRACTURA = (4.5, 8.5)

# Tema oscuro (interfaz y GIF)
BG = "#121418"
PANEL = "#1a1d23"
CARD = "#23272f"
BORDE = "#323743"
TEXTO = "#e7e9ee"
TENUE = "#98a1b0"
ACENTO = "#e07a3f"        # terracota
ACENTO_HOVER = "#f08c50"
CIAN = "#2ec4d6"          # restauro
DORADO = "#e8c547"
AZUL_SPLINE = "#5b9bff"
ROJO_NODO = "#ff4d4d"
VERDE = "#3ecf8e"
AMBAR = "#f2b84b"
VIOLETA = "#b48cff"

# Paleta cerámica del perfil sintético
TERRACOTA = "#b5562b"
PINTURA_NEGRA = "#2b1a12"
PINTURA_OCRE = "#e09a3e"
PINTURA_CREMA = "#e9dcc0"

N_DENSO = 200
N_THETA = 60
FRAMES_F1, FRAMES_F2, FRAMES_F3 = 15, 20, 35  # 1–15, 16–35, 36–70
LADO_MAX = 800  # las fotos grandes se reducen a este lado máximo
N_PUNTOS = 12   # puntos de control P_i = (x_i, y_i); la consigna pide entre 8 y 15


class PerfilError(Exception):
    """La imagen no permite extraer un perfil fiable."""


@dataclass
class Reconstruccion:
    z_nodos: np.ndarray
    r_nodos: np.ndarray
    lagunas: list                      # [(za, zb), ...] tramos sin material
    fuente: str
    z_ref: np.ndarray | None = None    # perfil real (solo en el caso sintético)
    r_ref: np.ndarray | None = None
    imagen: dict = field(default_factory=dict)   # datos de OpenCV para vistas y textura
    laterales: list = field(default_factory=list)  # [(z0, z1)] daño en un solo costado
    notas: list = field(default_factory=list)
    zona: dict | None = None           # zona faltante delimitada por splines (ver reconstruir_zona)

    def __post_init__(self):
        self.spline = CubicSpline(self.z_nodos, self.r_nodos, bc_type="natural")
        self.z_dense = np.linspace(self.z_nodos[0], self.z_nodos[-1], N_DENSO)
        self.r_dense = np.clip(self.spline(self.z_dense), 0.05, None)

    @property
    def integro(self):
        return not self.lagunas

    @property
    def zmax(self):
        return float(self.z_dense[-1])

    def radio(self, z):
        return np.clip(self.spline(z), 0.05, None)

    def mascara_laguna(self):
        m = np.zeros(len(self.z_dense), bool)
        for za, zb in self.lagunas:
            m |= (self.z_dense > za) & (self.z_dense < zb)
        return m

    def tramos_originales(self):
        """Tramos contiguos de material original sobre z_dense (con una columna de solape)."""
        orig = ~self.mascara_laguna()
        n, tramos, j = len(orig), [], 0
        while j < n:
            if orig[j]:
                k = j
                while k < n and orig[k]:
                    k += 1
                tramos.append(slice(max(j - 1, 0), min(k + 1, n)))
                j = k
            else:
                j += 1
        return tramos

    def tramo_laguna(self, za, zb, hasta=None):
        z = self.z_dense
        sup = zb if hasta is None else min(zb, hasta)
        cols = np.flatnonzero((z >= za) & (z <= sup))
        if cols.size == 0:
            return None
        return slice(max(cols[0] - 1, 0), min(cols[-1] + 2, len(z)))

    def puntos_control(self):
        return list(enumerate(zip(self.z_nodos, self.r_nodos)))

    def coeficientes(self):
        """(x_i, x_{i+1}, a_i, b_i, c_i, d_i) de cada tramo del spline explícito."""
        d, c, b, a = self.spline.c
        return [(self.z_nodos[i], self.z_nodos[i + 1], a[i], b[i], c[i], d[i])
                for i in range(len(self.z_nodos) - 1)]

    def medidas(self):
        z, r = self.z_dense, self.r_dense
        medio = (z > 0.25 * self.zmax) & (z < 0.75 * self.zmax)
        k = np.flatnonzero(medio)[np.argmin(r[medio])] if medio.any() else int(np.argmin(r))
        return {"altura": self.zmax - z[0], "base": r[0], "boca": r[-1],
                "cintura": r[k], "z_cintura": z[k]}

    def resumen(self):
        m = self.medidas()
        lineas = [f"Fuente: {self.fuente}",
                  f"Puntos de control: {len(self.z_nodos)}  (x = altura z, y = radio r, cm)"]
        lineas += [f"  P{i:<2} = ({x:6.2f}, {y:5.2f})" for i, (x, y) in self.puntos_control()]
        lineas += ["Spline cúbico explícito S_i(x) = a_i + b_i(x−x_i) + c_i(x−x_i)² + d_i(x−x_i)³:"]
        for i, (x0, x1, a, b, c, d) in enumerate(self.coeficientes()):
            marca = "  ← laguna" if any(x0 >= za - 1e-6 and x1 <= zb + 1e-6 for za, zb in self.lagunas) else ""
            lineas.append(f"  S{i:<2} [{x0:5.2f},{x1:5.2f}]  a={a:6.3f} b={b:+7.4f} "
                          f"c={c:+7.4f} d={d:+8.5f}{marca}")
        lineas += [
                  f"Altura {m['altura']:.2f} cm · Ø base {2 * m['base']:.2f} · "
                  f"Ø cintura {2 * m['cintura']:.2f} · Ø boca {2 * m['boca']:.2f} cm"]
        if self.integro:
            lineas.append("Sin lagunas: el spline ajusta el perfil completo.")
        for za, zb in self.lagunas:
            # Cada laguna queda cubierta por un único polinomio cúbico S_i
            i = int(np.searchsorted(self.z_nodos, za + 1e-9)) - 1
            d, c, b, a = self.spline.c[:, i]
            lineas.append(f"\nLaguna z ∈ ({za:.2f}, {zb:.2f}) cm  [{zb - za:.2f} cm]")
            lineas.append(f"S_{i}(z) = {a:.4f} {b:+.4f}·t {c:+.4f}·t² {d:+.5f}·t³,"
                          f"  t = z − {za:.2f}")
        if self.zona is not None:
            lineas.append("\nZona faltante delimitada por splines (x = distancia al eje, z = altura, cm):")
            for b in self.zona["bordes"]:
                lineas.append(f"  Borde de fractura {b['nombre']}: {len(b['x'])} puntos (picos y valles)")
                lineas.append("    " + "  ".join(f"({x:.2f},{z:.2f})" for x, z in zip(b["x"], b["z"])))
            lineas.append(f"  Costados: spline del perfil r(z) y su simétrico.  Área: "
                          f"{self.zona['area_cm2']:.1f} cm²  ·  coincidencia con el hueco real "
                          f"(IoU): {100 * self.zona['iou']:.1f} %")
        for z0, z1 in self.laterales:
            lineas.append(f"\nDaño lateral z ∈ ({z0:.2f}, {z1:.2f}) cm: compensado por simetría.")
        if self.r_ref is not None:
            err = np.max(np.abs(self.radio(self.z_ref) - self.r_ref))
            lineas.append(f"\nError máx. vs. perfil de referencia: {err:.3f} cm")
        lineas += [f"\n{n}" for n in self.notas]
        return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Perfil morfométrico de respaldo e imágenes de prueba
# ---------------------------------------------------------------------------
def radio_kero_real(z):
    """Generatriz de referencia: base 4.1, cintura cóncava 3.3 (z=6.5), boca 6.85 (z=13)."""
    z = np.asarray(z, dtype=float)
    t_inf = (Z_CINTURA - z) / Z_CINTURA
    t_sup = (z - Z_CINTURA) / (ALTURA_KERO - Z_CINTURA)
    return np.where(z <= Z_CINTURA,
                    R_CINTURA + (R_BASE - R_CINTURA) * t_inf ** 2,
                    R_CINTURA + (R_BOCA - R_CINTURA) * t_sup ** 2)


def perfil_sintetico():
    """Kero Tiwanaku roto: 12 puntos de control solo en los tiestos base [0, 4.5] y borde [8.5, 13]."""
    za, zb = FRACTURA
    z_nodos = np.concatenate([np.linspace(0.0, za, N_PUNTOS // 2),
                              np.linspace(zb, ALTURA_KERO, N_PUNTOS - N_PUNTOS // 2)])
    z_ref = np.linspace(0, ALTURA_KERO, 400)
    return Reconstruccion(z_nodos, radio_kero_real(z_nodos), [(za, zb)],
                          "perfil sintético (medidas arqueológicas)",
                          z_ref=z_ref, r_ref=radio_kero_real(z_ref))


def crear_imagen_demo(ruta=None, roto=True, px_cm=40):
    """Foto simulada de un kero decorado: fondo degradado, sombra, boca elíptica,
    bandas y grecas escalonadas (incluida pintura crema de brillo parecido al fondo)."""
    margen = 60
    alto = int(ALTURA_KERO * px_cm) + 2 * margen
    ancho = int(2 * R_BOCA * px_cm) + 2 * margen + 80
    cx, fondo = ancho / 2, alto - margen
    yy, xx = np.mgrid[0:alto, 0:ancho].astype(float)
    z = (fondo - yy) / px_cm
    r = radio_kero_real(np.clip(z, 0, ALTURA_KERO)) * px_cm
    u = (xx - cx) / np.maximum(r, 1)                    # posición horizontal normalizada
    dentro = (np.abs(u) <= 1) & (z >= 0) & (z <= ALTURA_KERO)
    if roto:  # bordes de fractura dentados
        f_inf = FRACTURA[0] + 0.25 * np.sin(xx * 0.045) + 0.12 * np.sin(xx * 0.17)
        f_sup = FRACTURA[1] + 0.22 * np.sin(xx * 0.06 + 1.3) + 0.12 * np.sin(xx * 0.21)
        dentro &= (z <= f_inf) | (z >= f_sup)

    # Fondo de estudio: degradado vertical gris cálido + sombra suave bajo la pieza
    t = yy / alto
    img = np.empty((alto, ancho, 3), float)
    for c, (a, b) in enumerate([(70, 175), (72, 178), (78, 186)]):  # BGR
        img[..., c] = a + (b - a) * t
    sombra = np.exp(-(((xx - cx) / (R_BASE * px_cm * 1.3)) ** 2 + ((yy - fondo - 6) / 14) ** 2))
    img *= (1 - 0.45 * sombra)[..., None]

    # Decoración: ángulo alrededor del eje para que las grecas "giren" con el vaso
    ang = np.arcsin(np.clip(u, -1, 1))
    color = np.zeros_like(img)
    color[:] = (43, 86, 181)                            # terracota (BGR)

    def pinta(cond, bgr):
        color[cond] = bgr

    pinta((z >= 0.3) & (z <= 0.6), (20, 28, 45))
    pinta((z >= 1.3) & (z <= 2.6), (190, 220, 233))     # banda crema
    greca = np.floor((ang * 6 / np.pi) * 2) % 2         # escalonado tiwanakota
    pinta((z >= 1.45) & (z <= 2.45) & (((z - 1.45) * 2.2 + greca) % 2 < 1), (20, 28, 45))
    pinta((z >= 3.0) & (z <= 3.4), (62, 154, 224))
    pinta((z >= 9.6) & (z <= 10.0), (20, 28, 45))
    pinta((z >= 10.4) & (z <= 11.9), (190, 220, 233))
    rombo = (np.abs(((ang * 8 / np.pi) % 2) - 1) + np.abs((z - 11.15) / 0.75)) < 0.8
    pinta((z >= 10.4) & (z <= 11.9) & rombo, (40, 60, 160))
    pinta((z >= 12.3) & (z <= 12.7), (20, 28, 45))

    luz = 0.55 + 0.45 * np.sqrt(np.clip(1 - u ** 2, 0, 1)) * (1 - 0.25 * u)
    img[dentro] = (color * luz[..., None])[dentro]

    # Boca elíptica (perspectiva): interior oscuro sobre el labio
    ry = 0.16 * R_BOCA * px_cm
    boca = (((xx - cx) / (R_BOCA * px_cm)) ** 2 + ((yy - (fondo - ALTURA_KERO * px_cm)) / ry) ** 2) <= 1
    img[boca] = (40, 70, 140)
    interior = (((xx - cx) / (R_BOCA * px_cm * 0.93)) ** 2
                + ((yy - (fondo - ALTURA_KERO * px_cm)) / (ry * 0.85)) ** 2) <= 1
    img[interior] = (25, 40, 75)

    rng = np.random.default_rng(7)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    if ruta:
        cv2.imencode(".png", img)[1].tofile(ruta)
    return img


# ---------------------------------------------------------------------------
# Visión artificial: segmentación de la pieza
# ---------------------------------------------------------------------------
METODOS = {"Automático": "auto", "GrabCut": "grabcut",
           "Color de fondo": "fondo", "Brillo (umbral)": "brillo"}


def leer_imagen(ruta):
    """Lee la foto (admite tildes en la ruta) y la reduce a LADO_MAX. Devuelve (bgr, alfa)."""
    datos = np.fromfile(ruta, dtype=np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise PerfilError("No se pudo leer la imagen.")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(int(img.max()), 1))
    escala = LADO_MAX / max(img.shape[:2])
    if escala < 1:
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    alfa = None
    if img.shape[2] == 4:
        alfa = img[..., 3]
        if alfa.min() > 250:  # canal alfa sin recorte
            alfa = None
        img = img[..., :3]
    return img, alfa


def distancia_al_fondo(img):
    """Distancia de color (Lab) al fondo estimado en el marco de la imagen."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(3, int(0.02 * min(img.shape[:2])))
    marco = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                            lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    # El fondo puede ser un degradado: se compara con el color del marco en la misma fila
    filas_izq = lab[:, :b].mean(axis=1)
    filas_der = lab[:, -b:].mean(axis=1)
    ref_fila = (filas_izq + filas_der) / 2
    d_fila = np.linalg.norm(lab - ref_fila[:, None, :], axis=2)
    d_global = np.linalg.norm(lab - np.median(marco, axis=0), axis=2)
    d = np.minimum(d_fila, d_global)
    return cv2.GaussianBlur(np.clip(d * 2, 0, 255).astype(np.uint8), (5, 5), 0)


def limpiar_mascara(fg):
    alto, ancho = fg.shape
    k = max(3, int(0.012 * min(alto, ancho)) | 1)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, nucleo)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, nucleo)
    contornos, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:
        return np.zeros_like(fg), []
    areas = np.array([cv2.contourArea(c) for c in contornos])
    # Se conservan los tiestos grandes (pueden ser varios fragmentos separados)
    contornos = [c for c, a in zip(contornos, areas) if a >= max(0.08 * areas.max(), 0.004 * alto * ancho)]
    limpia = np.zeros_like(fg)
    cv2.drawContours(limpia, contornos, -1, 255, thickness=cv2.FILLED)  # rellena huecos de pintura
    return limpia, contornos


def segmentar(img, metodo="auto", umbral=0):
    """Devuelve (máscara, contornos, método usado)."""
    alto, ancho = img.shape[:2]

    def fraccion_ok(m):
        f = (m > 0).mean()
        return 0.03 < f < 0.9

    def por_fondo():
        d = distancia_al_fondo(img)
        if umbral > 0:
            _, m = cv2.threshold(d, umbral, 255, cv2.THRESH_BINARY)
        else:
            _, m = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return m

    def por_brillo():
        gris = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        marco = np.concatenate([gris[0], gris[-1], gris[:, 0], gris[:, -1]])
        tipo = cv2.THRESH_BINARY_INV if marco.mean() > gris.mean() else cv2.THRESH_BINARY
        if umbral > 0:
            _, m = cv2.threshold(gris, umbral, 255, tipo)
        else:
            _, m = cv2.threshold(gris, 0, 255, tipo | cv2.THRESH_OTSU)
        return m

    def por_grabcut():
        s = min(1.0, 450 / max(alto, ancho))
        peq = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
        h, w = peq.shape[:2]
        d = distancia_al_fondo(peq)
        _, pista = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
        gc[pista > 0] = cv2.GC_PR_FGD
        b = max(2, int(0.015 * min(h, w)))
        gc[:b], gc[-b:], gc[:, :b], gc[:, -b:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
        if not (gc == cv2.GC_PR_FGD).any():
            return np.zeros((alto, ancho), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(peq, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        return cv2.resize(m, (ancho, alto), interpolation=cv2.INTER_NEAREST)

    candidatos = {"grabcut": [("GrabCut", por_grabcut)],
                  "fondo": [("color de fondo", por_fondo)],
                  "brillo": [("brillo", por_brillo)],
                  "auto": [("GrabCut", por_grabcut), ("color de fondo", por_fondo),
                           ("brillo", por_brillo)]}[metodo]
    for nombre, funcion in candidatos:
        mascara, contornos = limpiar_mascara(funcion())
        if contornos and fraccion_ok(mascara):
            return mascara, contornos, nombre
    raise PerfilError("Sin contraste suficiente entre la pieza y el fondo.")


# ---------------------------------------------------------------------------
# Visión artificial: perfil, lagunas, daño lateral y patrones
# ---------------------------------------------------------------------------
def tendencia_local(r, w, tol):
    """Ajuste lineal local robusto: descarta déficits (el daño solo quita material)."""
    n = len(r)
    ajuste = np.full(n, np.nan)
    for i in range(n):
        a, b = max(0, i - w), min(n, i + w + 1)
        x = np.arange(a, b)
        y = r[a:b]
        ok = ~np.isnan(y)
        if ok.sum() < max(4, w // 2):
            continue
        x, y = x[ok], y[ok]
        for _ in range(3):
            p = np.polyfit(x, y, 1)
            res = y - np.polyval(p, x)
            quedan = res > -tol
            if quedan.all() or quedan.sum() < 4:
                break
            x, y = x[quedan], y[quedan]
        ajuste[i] = np.polyval(p, i)
    return ajuste


def rachas(marcas):
    """Índices (inicio, fin inclusive) de las rachas de True."""
    res, i, n = [], 0, len(marcas)
    while i < n:
        if marcas[i]:
            j = i
            while j + 1 < n and marcas[j + 1]:
                j += 1
            res.append((i, j))
            i = j + 1
        else:
            i += 1
    return res


def firma_cromatica(rgb, mascara, eje_x, r_px, filas):
    """Color mediano de una franja central por fila: la 'firma' de la decoración."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
    firma = np.full((len(filas), 3), np.nan)
    color = np.full((len(filas), 3), np.nan)
    for k, y in enumerate(filas):
        if np.isnan(r_px[k]):
            continue
        a = int(max(0, eje_x - 0.45 * r_px[k]))
        b = int(min(rgb.shape[1], eje_x + 0.45 * r_px[k] + 1))
        sel = mascara[y, a:b] > 0
        if sel.sum() < 3:
            continue
        firma[k] = np.median(lab[y, a:b][sel], axis=0)
        color[k] = np.median(rgb[y, a:b][sel], axis=0) / 255
    return firma, color


def detectar_bandas(firma, validas, n):
    """Transiciones cromáticas horizontales (bordes de bandas pintadas)."""
    f = firma.copy()
    f[~validas] = np.nan
    s = max(2, n // 150)
    suave = np.full_like(f, np.nan)
    for k in range(len(f)):
        v = f[max(0, k - s):k + s + 1]
        v = v[~np.isnan(v).any(axis=1)]
        if len(v):
            suave[k] = v.mean(axis=0)
    paso = max(2, n // 120)
    grad = np.full(len(f), 0.0)
    a, b = suave[:-paso], suave[paso:]
    g = np.linalg.norm(b - a, axis=1)
    grad[paso // 2: paso // 2 + len(g)] = np.nan_to_num(g)
    umbral = max(14.0, 3 * np.median(grad[grad > 0]) if (grad > 0).any() else 14.0)
    bordes, sep = [], max(4, int(0.02 * n))
    for k in np.argsort(-grad):
        if grad[k] < umbral:
            break
        if all(abs(k - j) >= sep for j in bordes):
            bordes.append(int(k))
    return sorted(bordes)


def extraer_perfil_imagen(ruta, metodo="auto", umbral=0, offset_px=0, altura_cm=ALTURA_KERO):
    img, alfa = leer_imagen(ruta)
    if alfa is not None and metodo == "auto":
        mascara, contornos = limpiar_mascara(np.where(alfa > 128, 255, 0).astype(np.uint8))
        usado = "canal alfa"
        if not contornos:
            raise PerfilError("El canal alfa está vacío.")
    else:
        mascara, contornos, usado = segmentar(img, metodo, umbral)

    alto, ancho = mascara.shape
    filas_obj = np.flatnonzero(mascara.any(axis=1))
    arriba, abajo = int(filas_obj.min()), int(filas_obj.max())
    n = abajo - arriba + 1
    if n < 0.2 * alto or n < 60:
        raise PerfilError("La silueta es demasiado pequeña para extraer un perfil.")

    m = mascara[arriba:abajo + 1] > 0
    hay = m.any(axis=1)
    x_min = np.where(hay, m.argmax(axis=1), np.nan).astype(float)
    x_max = np.where(hay, ancho - 1 - m[:, ::-1].argmax(axis=1), np.nan).astype(float)
    llenado = np.where(hay, m.sum(axis=1) / np.maximum(x_max - x_min + 1, 1), 0)

    llenas = llenado > 0.95
    base_eje = llenas if llenas.sum() >= 10 else hay
    eje_x = float(np.median((x_min[base_eje] + x_max[base_eje]) / 2)) + offset_px

    r_der, r_izq = x_max - eje_x, eje_x - x_min
    ambos = (r_der > 0) & (r_izq > 0)
    simetrica = ambos & (np.abs(r_der - r_izq) <= 0.08 * np.fmax(r_der, r_izq))
    # Si un costado está dañado se usa el otro (simetría de revolución)
    r_px = np.where(simetrica, (r_der + r_izq) / 2, np.where(ambos, np.fmax(r_der, r_izq), np.nan))

    # Perspectiva: la boca (y a veces la base) se ve como elipse; las filas que se
    # estrechan por encima del labio más ancho no pertenecen a la generatriz.
    sup = int(0.2 * n)
    k_top = int(np.nanargmax(r_px[:sup])) if np.isfinite(r_px[:sup]).any() else 0
    if r_px[0] >= 0.85 * r_px[k_top]:
        k_top = 0
    inf = n - int(0.12 * n)
    k_bot = inf + int(np.nanargmax(r_px[inf:])) if np.isfinite(r_px[inf:]).any() else n - 1
    if r_px[-1] >= 0.85 * r_px[k_bot]:
        k_bot = n - 1
    recorte = slice(k_top, k_bot + 1)
    r_px, r_der, r_izq = r_px[recorte], r_der[recorte], r_izq[recorte]
    ambos, simetrica, llenado = ambos[recorte], simetrica[recorte], llenado[recorte]
    arriba, abajo = arriba + k_top, arriba + k_bot
    n = abajo - arriba + 1

    tol =0.04 * np.nanmax(r_px) + 1
    tendencia = tendencia_local(r_px, max(5, n // 40), tol)
    danada = np.isnan(r_px) | np.isnan(tendencia) | (r_px < tendencia - tol) | (r_px > tendencia + 2 * tol)

    def borde_astillado(k, ref):
        """Fila junto a una fractura: con huecos (dientes) o más estrecha que la tendencia."""
        if np.isnan(r_px[k]) or llenado[k] < 0.97:
            return True
        ref = ref[(ref >= 0) & (ref < n)]
        ref = ref[~danada[ref]]
        if len(ref) < 4:
            return False
        p = np.polyfit(ref, r_px[ref], 1)
        return r_px[k] < np.polyval(p, k) - tol

    lagunas_k, notas = [], []
    validas = ~danada
    ventana, salto = max(6, int(0.05 * n)), max(3, int(0.02 * n))
    for i, j in rachas(danada):
        largo = j - i + 1
        if i == 0 or j == n - 1:
            if largo > 0.08 * n:
                notas.append(f"⚠ Falta material en {'la boca' if i == 0 else 'la base'}: "
                             "no se interpola (requeriría extrapolar).")
        elif largo >= max(4, 0.025 * n):
            while i > 1 and borde_astillado(i - 1, np.arange(i - 1 - salto - ventana, i - 1 - salto)):
                i -= 1
            while j < n - 2 and borde_astillado(j + 1, np.arange(j + 2 + salto, j + 2 + salto + ventana)):
                j += 1
            margen = int(0.01 * n)
            i, j = max(i - margen, 0), min(j + margen, n - 1)
            lagunas_k.append((i, j))
            validas[i:j + 1] = False

    escala = altura_cm / (n - 1)
    z_fila = (n - 1 - np.arange(n)) * escala    # fila k=0 es la boca (z máxima)

    # Puntos de control: N_PUNTOS (8–15) repartidos entre los fragmentos según su
    # altura, incluyendo siempre los extremos de cada fragmento (bordes de la laguna)
    cortes = [-1] + [c for lk in lagunas_k for c in lk] + [n]
    tramos_idx = []
    for a, b in zip(cortes[0::2], cortes[1::2]):
        idx = np.arange(a + 1, b)
        idx = idx[validas[idx]] if idx.size else idx
        if idx.size >= 2:
            tramos_idx.append(idx)
    total_validas = max(sum(i.size for i in tramos_idx), 1)
    nodos_k, fragmentos = [], []
    for idx in tramos_idx:
        cuantos = int(np.clip(round(idx.size / total_validas * N_PUNTOS), 3, idx.size))
        sel = idx[np.linspace(0, idx.size - 1, cuantos).round().astype(int)]
        nodos_k.append(np.unique(sel))
        fragmentos.append(sel)
    if not nodos_k or sum(len(s) for s in nodos_k) < 4:
        raise PerfilError("Muy pocos nodos supervivientes para el spline.")
    nodos_k = np.unique(np.concatenate(nodos_k))[::-1]   # z creciente
    z_nodos, r_nodos = z_fila[nodos_k], r_px[nodos_k] * escala

    # Lagunas en z: entre el nodo más alto de un fragmento y el más bajo del siguiente
    lagunas = []
    fr_z = sorted(([z_fila[s].min(), z_fila[s].max()] for s in fragmentos), key=lambda t: t[0])
    for (lo1, hi1), (lo2, hi2) in zip(fr_z, fr_z[1:]):
        lagunas.append((float(hi1), float(lo2)))

    laterales = []
    lateral = validas & ambos & ~simetrica
    cerca = int(0.04 * n)  # los dientes del borde de fractura no cuentan como daño lateral
    for a, b in lagunas_k:
        lateral[max(a - cerca, 0):b + cerca + 1] = False
    for i, j in rachas(lateral):
        if j - i + 1 >= 0.025 * n:
            laterales.append((float(z_fila[j]), float(z_fila[i])))

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    filas = np.arange(arriba, abajo + 1)
    firma, color_fila = firma_cromatica(rgb, mascara, eje_x, r_px, filas)
    bordes = detectar_bandas(firma, validas, n)
    piel = rgb[mascara > 0]
    info = dict(rgb=rgb, mascara=mascara > 0, contornos=contornos, eje_x=eje_x,
                abajo=abajo, arriba=arriba, escala=escala, metodo=usado,
                nodos_px=np.column_stack([eje_x + r_px[nodos_k], arriba + nodos_k]),
                z_fila=z_fila, r_obs_der=r_der * escala, r_obs_izq=r_izq * escala,
                danada=danada, color_fila=color_fila,
                bandas_z=[float(z_fila[k]) for k in bordes],
                color_medio=np.median(piel, axis=0) / 255 if len(piel) else np.array([0.7, 0.35, 0.2]))
    notas.insert(0, f"Segmentación: {usado}. Transiciones cromáticas (bandas/patrones): {len(bordes)}.")
    recon = Reconstruccion(z_nodos, r_nodos, lagunas, f"imagen {os.path.basename(ruta)}",
                           imagen=info, laterales=laterales, notas=notas)
    if lagunas:
        try:
            recon.zona = reconstruir_zona(recon)
        except PerfilError as e:
            recon.notas.append(f"⚠ Zona faltante no delimitada: {e}")
    return recon


# ---------------------------------------------------------------------------
# Zona faltante: bordes de fractura (astillas) + costados, todo con splines
# ---------------------------------------------------------------------------
N_BORDE_MIN, N_BORDE_MAX = 8, 15


def puntos_borde(e, prominencia=2.0):
    """Índices de control sobre un borde astillado: extremos, picos y valles (elevaciones)."""
    n = len(e)
    w = max(4, n // 40)
    cand = []
    for i in range(1, n - 1):
        v = e[max(0, i - w):i + w + 1]
        if e[i] in (v.max(), v.min()):
            prom = max(abs(e[i] - v.min()), abs(e[i] - v.max()))
            if prom >= prominencia:
                cand.append((prom, i))
    elegidos, sep = [], max(3, n // 30)
    for prom, i in sorted(cand, reverse=True):
        if len(elegidos) >= N_BORDE_MAX - 2:
            break
        if all(abs(i - j) >= sep for j in elegidos) and sep <= i <= n - 1 - sep:
            elegidos.append(i)
    idx = sorted(set(elegidos) | {0, n - 1})
    while len(idx) < N_BORDE_MIN:  # borde casi recto: se completa con puntos equiespaciados
        huecos = np.diff(idx)
        k = int(np.argmax(huecos))
        idx.insert(k + 1, idx[k] + huecos[k] // 2)
    return np.array(idx)


def reconstruir_zona(recon):
    """Delimita con splines la zona que falta entre los fragmentos y la rellena.

    - Bordes de fractura (astillas) superior e inferior: spline cúbico explícito z = F(x),
      con x = distancia horizontal al eje (cm), estrictamente creciente. Los puntos de
      control son los picos y valles del borde (las elevaciones de las astillas).
    - Costados: el spline del perfil r(z) (derecha) y su simétrico (izquierda).
    - Capa reconstruida: en cada columna, spline cúbico natural del color entre el
      material de arriba y el de abajo.
    """
    info = recon.imagen
    mascara, rgb = info["mascara"], info["rgb"]
    esc, eje, abajo = info["escala"], info["eje_x"], info["abajo"]
    alto, ancho = mascara.shape
    za, zb = recon.lagunas[0]
    v0 = int(np.floor(abajo - zb / esc))
    v1 = int(np.ceil(abajo - za / esc))
    banda = mascara[v0:v1 + 1]

    sup = np.full(ancho, np.nan)
    inf = np.full(ancho, np.nan)
    for u in range(ancho):
        col = banda[:, u]
        if col.all() or not col.any():
            continue
        if col[0]:
            sup[u] = v0 + int(np.argmin(col)) - 1
        if col[-1]:
            inf[u] = v1 - int(np.argmin(col[::-1])) + 1

    def tramo_central(valores):
        ok = np.isfinite(valores)
        mejor = None
        for i, j in rachas(ok):
            if i <= eje <= j or mejor is None or (j - i) > (mejor[1] - mejor[0]):
                mejor = (i, j)
                if i <= eje <= j:
                    break
        if mejor is None or mejor[1] - mejor[0] < 20:
            raise PerfilError("no se encontró el borde de fractura")
        return np.arange(mejor[0], mejor[1] + 1)

    bordes = []
    for nombre, valores in [("superior", sup), ("inferior", inf)]:
        u = tramo_central(valores)
        v = cv2.medianBlur(valores[u].astype(np.float32).reshape(-1, 1), 5).ravel()
        idx = puntos_borde(v)
        x_cm = (u[idx] - eje) * esc
        z_cm = (abajo - v[idx]) * esc
        bordes.append(dict(nombre=nombre, u=u, v=v, x=x_cm, z=z_cm,
                           spline=CubicSpline(x_cm, z_cm, bc_type="natural"),
                           dominio=(float(x_cm[0]), float(x_cm[-1]))))

    def F(b, x):
        return b["spline"](np.clip(x, *b["dominio"]))

    # Región delimitada por los splines (en píxeles de la foto)
    vv, uu = np.mgrid[v0:v1 + 1, 0:ancho]
    x = (uu - eje) * esc
    z = (abajo - vv) * esc
    dentro = np.abs(x) <= recon.radio(z) * 0.995
    region_b = (z < F(bordes[0], x)) & (z > F(bordes[1], x)) & dentro
    faltante_b = dentro & ~banda
    region = np.zeros_like(mascara)
    region[v0:v1 + 1] = region_b
    faltante = np.zeros_like(mascara)
    faltante[v0:v1 + 1] = faltante_b
    relleno = (region | faltante) & ~mascara
    # El borde roto (1–2 px) suele mezclar fondo y cerámica: se incluye en la capa
    ancho_borde = cv2.dilate(relleno.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    banda_sil = np.zeros_like(mascara)
    banda_sil[v0:v1 + 1] = dentro
    relleno = ancho_borde & banda_sil

    # Colores de referencia suavizados solo con material (sin mezclar el fondo)
    nucleo_m = cv2.erode(mascara.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0
    m = nucleo_m.astype(np.float32)
    suma = cv2.blur(rgb.astype(np.float32) * m[..., None], (9, 5))
    peso = cv2.blur(m, (9, 5))[..., None]
    rgb_suave = np.where(peso > 0.2, suma / np.maximum(peso, 1e-6), rgb)
    grano = float(np.std((rgb.astype(np.float32) - rgb_suave)[nucleo_m])) if nucleo_m.any() else 0.0
    rng = np.random.default_rng(3)

    # Capa reconstruida: spline cúbico del color, columna por columna
    rgb_rec = rgb.copy()
    offs = np.array([6, 11, 16])

    def nodos_columna(u, b, signo):
        uc = int(np.clip(u, b["u"][0], b["u"][-1]))
        borde = b["v"][uc - b["u"][0]]
        filas = np.round(borde + signo * offs).astype(int)
        filas = filas[(filas >= 0) & (filas < alto)]
        return filas[nucleo_m[filas, uc]], uc

    for u in np.flatnonzero(relleno.any(axis=0)):
        fa, ua = nodos_columna(u, bordes[0], -1)
        fb, ub = nodos_columna(u, bordes[1], +1)
        filas = np.concatenate([fa, fb])
        if len(filas) == 0:
            continue
        colores = np.concatenate([rgb_suave[fa, ua], rgb_suave[fb, ub]]).astype(float)
        orden = np.argsort(filas)
        filas, colores = filas[orden], colores[orden]
        filas, unicos = np.unique(filas, return_index=True)
        colores = colores[unicos]
        objetivo = np.flatnonzero(relleno[:, u])
        if len(filas) >= 3:
            s = CubicSpline(filas, colores, bc_type="natural")
            val = np.clip(s(objetivo), colores.min(axis=0), colores.max(axis=0))
        else:
            val = np.repeat(colores.mean(axis=0)[None], len(objetivo), axis=0)
        val = val + rng.normal(0, min(grano, 6.0), val.shape)  # grano de la superficie
        rgb_rec[objetivo, u] = np.clip(val, 0, 255).astype(np.uint8)

    inter = (region & faltante).sum()
    union = (region | faltante).sum()
    return dict(v0=v0, v1=v1, bordes=bordes, region=region, faltante=faltante, relleno=relleno,
                rgb_rec=rgb_rec, mascara_rec=mascara | relleno,
                iou=inter / max(union, 1), area_cm2=float(region.sum() * esc ** 2))


_cache = {}


def obtener_reconstruccion(ruta=None, metodo="auto", umbral=0, offset_px=0, altura_cm=ALTURA_KERO):
    """Devuelve (reconstrucción, aviso). Con imagen inválida recurre al perfil sintético."""
    if not ruta:
        return perfil_sintetico(), ""
    clave = (ruta, os.path.getmtime(ruta) if os.path.exists(ruta) else 0,
             metodo, umbral, offset_px, altura_cm)
    if clave in _cache:
        return _cache[clave]
    try:
        res = (extraer_perfil_imagen(ruta, metodo, umbral, offset_px, altura_cm), "")
    except PerfilError as e:
        res = (perfil_sintetico(), f"⚠ {e} Se muestra el perfil sintético de respaldo.")
    _cache.clear()
    _cache[clave] = res
    return res


# ---------------------------------------------------------------------------
# Dibujo 2D / 3D
# ---------------------------------------------------------------------------
LUZ = LightSource(azdeg=300, altdeg=40)


def malla(recon, sl):
    """Malla paramétrica θ × z para las columnas sl de z_dense."""
    theta = np.linspace(0, 2 * np.pi, N_THETA)
    Z_mesh, Theta_mesh = np.meshgrid(recon.z_dense[sl], theta)
    R_mesh = recon.radio(Z_mesh)
    return R_mesh * np.cos(Theta_mesh), R_mesh * np.sin(Theta_mesh), Z_mesh, Theta_mesh


def textura(recon, Z, Theta, usar_foto=True):
    """Colores de la foto proyectados sobre la superficie (vista frontal → cilindro)."""
    info = recon.imagen
    rgba = np.ones(Z.shape + (4,))
    if info and usar_foto:
        R = recon.radio(Z)
        px = info["eje_x"] + (R / info["escala"]) * np.cos(Theta) * 0.93
        py = info["abajo"] - Z / info["escala"]
        h, w = info["mascara"].shape
        xi = np.clip(np.round(px).astype(int), 0, w - 1)
        yi = np.clip(np.round(py).astype(int), 0, h - 1)
        rgba[..., :3] = info["rgb"][yi, xi] / 255
        rgba[~info["mascara"][yi, xi], :3] = info["color_medio"]
        return rgba
    escala = recon.zmax / ALTURA_KERO
    rgba[..., :3] = to_rgba(TERRACOTA)[:3]
    for z0, z1, color in [(1.6, 2.1, PINTURA_OCRE), (2.6, 3.0, PINTURA_NEGRA),
                          (10.4, 11.0, PINTURA_CREMA), (11.6, 12.1, PINTURA_NEGRA)]:
        rgba[(Z >= z0 * escala) & (Z <= z1 * escala), :3] = to_rgba(color)[:3]
    return rgba


def dibujar_3d(ax, recon, azim, elev=18, progreso_restauro=1.0, usar_foto=True,
               titulo="", calidad=1.0):
    """progreso_restauro ∈ [0, 1]: fracción de cada laguna ya reconstruida."""
    if recon.zona is not None and usar_foto:
        return dibujar_3d_zona(ax, recon, azim, elev, progreso_restauro, titulo, calidad)
    ax.cla()
    ax.set_facecolor(BG)
    cc = max(10, int(90 * calidad))
    rc = max(24, int(N_THETA * min(1.0, calidad + 0.2)))
    for sl in recon.tramos_originales():
        X, Y, Z, T = malla(recon, sl)
        ax.plot_surface(X, Y, Z, facecolors=textura(recon, Z, T, usar_foto), shade=True,
                        lightsource=LUZ, rcount=rc, ccount=min(cc, Z.shape[1]),
                        linewidth=0, antialiased=False)

    # Fondo del vaso
    t = np.linspace(0, 2 * np.pi, N_THETA)
    rr = np.linspace(0, float(recon.radio(recon.z_dense[0])), 5)
    T, RR = np.meshgrid(t, rr)
    ax.plot_surface(RR * np.cos(T), RR * np.sin(T), np.full_like(T, recon.z_dense[0]),
                    color="#5a2a14", linewidth=0, shade=False)

    if progreso_restauro > 0:
        for za, zb in recon.lagunas:
            sl = recon.tramo_laguna(za, zb, za + progreso_restauro * (zb - za))
            if sl is None:
                continue
            X, Y, Z, _ = malla(recon, sl)
            if Z.shape[1] < 2:
                continue
            ax.plot_surface(X, Y, Z, color=DORADO, alpha=0.22, linewidth=0, shade=False)
            ax.plot_wireframe(X, Y, Z, color=CIAN, linewidth=0.7,
                              rcount=30, ccount=max(2, min(10, Z.shape[1])))

    lim = float(np.max(recon.r_dense)) * 1.02
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(recon.z_dense[0], recon.zmax)
    ax.set_box_aspect((1, 1, (recon.zmax - recon.z_dense[0]) / (2 * lim)), zoom=1.15)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if titulo:
        ax.set_title(titulo, fontsize=10, color=TEXTO, pad=2)


def ejes_3d(ax, recon, azim, elev, titulo):
    lim = float(np.max(recon.r_dense)) * 1.02
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(recon.z_dense[0], recon.zmax)
    ax.set_box_aspect((1, 1, (recon.zmax - recon.z_dense[0]) / (2 * lim)), zoom=1.15)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if titulo:
        ax.set_title(titulo, fontsize=10, color=TEXTO, pad=2)


def borde_3d(recon, b, n=90):
    """Curva 3D de un borde de fractura z = F(x) sobre la superficie (ambas caras)."""
    xs = np.linspace(*b["dominio"], n)
    zs = b["spline"](xs)
    r = recon.radio(zs)
    c = np.clip(xs / (0.93 * r), -1, 1)
    s = np.sqrt(1 - c ** 2)
    return r * c, r * s, -r * s, zs


def dibujar_3d_zona(ax, recon, azim, elev=18, progreso=1.0, titulo="", calidad=1.0,
                    bordes=True):
    """Kero con las astillas reales (huecos transparentes) y la capa reconstruida.

    progreso ∈ [0, 1]: la capa reconstruida aparece de abajo hacia arriba."""
    ax.cla()
    ax.set_facecolor(BG)
    info, zona = recon.imagen, recon.zona
    nz = max(50, int(170 * calidad))
    nt = max(48, int(100 * calidad))
    Z, T = np.meshgrid(np.linspace(recon.z_dense[0], recon.zmax, nz), np.linspace(0, 2 * np.pi, nt))
    R = recon.radio(Z)
    h, w = info["mascara"].shape
    xi = np.clip(np.round(info["eje_x"] + R / info["escala"] * np.cos(T) * 0.93).astype(int), 0, w - 1)
    yi = np.clip(np.round(info["abajo"] - Z / info["escala"]).astype(int), 0, h - 1)
    material = info["mascara"][yi, xi]
    capa = zona["relleno"][yi, xi]
    en_banda = (yi >= zona["v0"]) & (yi <= zona["v1"])
    za, zb = recon.lagunas[0]
    visible_capa = capa & (Z <= za + progreso * (zb - za) + 1e-9) & (progreso > 0)
    rgba = np.ones(Z.shape + (4,))
    rgba[..., :3] = zona["rgb_rec"][yi, xi] / 255
    fuera = ~material & ~capa
    rgba[fuera & ~en_banda, :3] = info["color_medio"]
    rgba[..., 3] = np.where(material | visible_capa | (fuera & ~en_banda), 1.0, 0.0)
    ax.plot_surface(R * np.cos(T), R * np.sin(T), Z, facecolors=rgba, shade=True, lightsource=LUZ,
                    rcount=nt, ccount=nz, linewidth=0, antialiased=False)
    t = np.linspace(0, 2 * np.pi, N_THETA)
    rr = np.linspace(0, float(recon.radio(recon.z_dense[0])), 5)
    TT, RR = np.meshgrid(t, rr)
    ax.plot_surface(RR * np.cos(TT), RR * np.sin(TT), np.full_like(TT, recon.z_dense[0]),
                    color="#5a2a14", linewidth=0, shade=False)
    if bordes:  # bordes de fractura (splines) en la cara visible
        vista = np.array([np.cos(np.radians(azim)), np.sin(np.radians(azim))])
        for b in zona["bordes"]:
            x, y1, y2, zs = borde_3d(recon, b)
            for y in (y1, y2):
                frente = (x * vista[0] + y * vista[1]) > 0
                ax.plot(np.where(frente, x, np.nan), np.where(frente, y, np.nan), zs,
                        color=CIAN, lw=1.6, zorder=10)
    ejes_3d(ax, recon, azim, elev, titulo)


def zona_a_px(recon, x, z):
    info = recon.imagen
    return info["eje_x"] + np.asarray(x) / info["escala"], info["abajo"] - np.asarray(z) / info["escala"]


def dibujar_seleccion(ax, recon, progreso=1.0, puntos=True, region=True, titulo="", tam=4):
    """Foto con la zona faltante delimitada por splines: bordes astillados y costados."""
    ax.cla()
    ax.set_facecolor(BG)
    ax.set_axis_off()
    info, zona = recon.imagen, recon.zona
    ax.imshow(info["rgb"])
    if zona is None:
        if titulo:
            ax.set_title(titulo, fontsize=10, color=TEXTO)
        return
    za, zb = recon.lagunas[0]
    if region and progreso >= 1:
        capa = np.zeros(zona["region"].shape + (4,))
        capa[zona["region"]] = to_rgba(CIAN, 0.32)
        ax.imshow(capa)
    for b in zona["bordes"]:
        if puntos:
            u, v = zona_a_px(recon, b["x"], b["z"])
            ax.plot(u, v, "o", color=DORADO, ms=tam, mec="black", mew=0.5, zorder=6)
        xs = np.linspace(b["dominio"][0], b["dominio"][0] + progreso * (b["dominio"][1] - b["dominio"][0]), 150)
        u, v = zona_a_px(recon, xs, b["spline"](xs))
        ax.plot(u, v, color=CIAN, lw=1.8, zorder=5)
    zs = np.linspace(za, za + progreso * (zb - za), 80)
    for signo in (1, -1):
        u, v = zona_a_px(recon, signo * recon.radio(zs), zs)
        ax.plot(u, v, color=AZUL_SPLINE, lw=1.8, zorder=5)
    if titulo:
        ax.set_title(titulo, fontsize=10, color=TEXTO)


def imagen_reconstruida(recon, progreso=1.0):
    zona = recon.zona
    img = recon.imagen["rgb"].copy()
    if zona is None or progreso <= 0:
        return img
    filas = np.arange(img.shape[0])[:, None]
    corte = zona["v1"] - progreso * (zona["v1"] - zona["v0"])
    sel = zona["relleno"] & (filas >= corte)
    img[sel] = zona["rgb_rec"][sel]
    return img


def dibujar_reconstruida(ax, recon, progreso=1.0, contorno=True, titulo=""):
    ax.cla()
    ax.set_facecolor(BG)
    ax.set_axis_off()
    ax.imshow(imagen_reconstruida(recon, progreso))
    if contorno and recon.zona is not None and progreso > 0:
        cs, _ = cv2.findContours(recon.zona["relleno"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
        for c in cs:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color=CIAN, lw=1, ls="--", alpha=0.8)
    if titulo:
        ax.set_title(titulo, fontsize=10, color=TEXTO)


def estilo_2d(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(BORDE)
    ax.tick_params(colors=TENUE, labelsize=7)
    ax.xaxis.label.set_color(TENUE)
    ax.yaxis.label.set_color(TENUE)
    ax.grid(color=BORDE, alpha=0.6, lw=0.6)


def dibujar_2d(ax, recon, progreso_spline=1.0, mostrar_spline=True, titulo="", leyenda=True):
    """Perfil generatriz r(z) con z vertical. progreso_spline avanza la curva azul."""
    ax.cla()
    estilo_2d(ax)
    z, r = recon.z_dense, recon.r_dense
    lim = float(np.max(r)) * 1.18
    for za, zb in recon.lagunas:
        ax.axhspan(za, zb, color=DORADO, alpha=0.16, lw=0)
    for z0, z1 in recon.laterales:
        ax.axhspan(z0, z1, color=VIOLETA, alpha=0.14, lw=0)
    ax.axvline(0, color=TENUE, ls="-.", lw=0.7)

    info = recon.imagen
    if info:
        # Silueta observada en la foto (ambos costados) y firma cromática de la decoración
        ax.plot(info["r_obs_der"], info["z_fila"], color=TENUE, lw=0.8, alpha=0.6)
        ax.plot(-info["r_obs_izq"], info["z_fila"], color=TENUE, lw=0.8, alpha=0.6)
        col = np.nan_to_num(info["color_fila"], nan=0.1)[:, None, :]
        ax.imshow(col, extent=(-lim, -lim * 0.9, info["z_fila"][-1], info["z_fila"][0]),
                  aspect="auto", zorder=3, interpolation="nearest")
        for zb_ in info["bandas_z"]:
            ax.plot([-lim * 0.9, -lim * 0.82], [zb_, zb_], color=AMBAR, lw=1.2, zorder=4)
    if recon.r_ref is not None:
        ax.plot(recon.r_ref, recon.z_ref, color=TENUE, ls="--", lw=1, label="perfil de referencia")

    if mostrar_spline:
        orig = ~recon.mascara_laguna()
        if recon.integro:
            hasta = z[0] + progreso_spline * (z[-1] - z[0])
            sel = z <= hasta
            ax.plot(r[sel], z[sel], color=AZUL_SPLINE, lw=2.2, label="spline cúbico natural")
            ax.plot(-r[sel], z[sel], color=AZUL_SPLINE, lw=1, alpha=0.35)
        else:
            rr = np.where(orig, r, np.nan)
            ax.plot(rr, z, color=AZUL_SPLINE, lw=2.2, label="spline cúbico natural")
            ax.plot(-rr, z, color=AZUL_SPLINE, lw=1, alpha=0.35)
            for za, zb in recon.lagunas:
                sel = (z >= za) & (z <= za + progreso_spline * (zb - za))
                ax.plot(r[sel], z[sel], color=CIAN, lw=2.6, label="tramo reconstruido")
                ax.plot(-r[sel], z[sel], color=CIAN, lw=1, alpha=0.35)
    ax.plot(recon.r_nodos, recon.z_nodos, "o", color=ROJO_NODO, ms=4.5, mec="white", mew=0.4,
            label="puntos de control", zorder=5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(z[0] - 0.3, z[-1] + 0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("r (cm)", fontsize=8)
    ax.set_ylabel("z (cm)", fontsize=8)
    if leyenda:
        h, l = ax.get_legend_handles_labels()
        unicos = dict(zip(l, h))
        lg = ax.legend(unicos.values(), unicos.keys(), fontsize=7, loc="lower right",
                       facecolor=CARD, edgecolor=BORDE, labelcolor=TEXTO)
        lg.set_zorder(10)
    if titulo:
        ax.set_title(titulo, fontsize=10, color=TEXTO)


def imagen_original(recon):
    info = recon.imagen
    if info:
        return info["rgb"]
    return cv2.cvtColor(crear_imagen_demo(roto=True), cv2.COLOR_BGR2RGB)


def dibujar_imagen(ax, recon, superposicion=False, titulo=""):
    ax.cla()
    ax.set_facecolor(BG)
    ax.set_axis_off()
    ax.imshow(imagen_original(recon))
    info = recon.imagen
    if superposicion and info:
        for c in info["contornos"]:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color=VERDE, lw=1.2)
        ax.axvline(info["eje_x"], color=AMBAR, ls="-.", lw=1)
        for za, zb in recon.lagunas:
            y0 = info["abajo"] - za / info["escala"]
            y1 = info["abajo"] - zb / info["escala"]
            ax.axhspan(y1, y0, color=DORADO, alpha=0.22, lw=0)
        ax.plot(info["nodos_px"][:, 0], info["nodos_px"][:, 1], "o", color=ROJO_NODO,
                ms=4, mec="white", mew=0.4)
    if titulo:
        ax.set_title(titulo, fontsize=10, color=TEXTO)


# ---------------------------------------------------------------------------
# Animación GIF
# ---------------------------------------------------------------------------
def generar_gif(recon, ruta=RUTA_GIF, azim0=-70.0, elev=18, usar_foto=True, progreso=None):
    fig = Figure(figsize=(13, 5.4), dpi=80, facecolor=BG)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.9, 1.25], left=0.02, right=0.99,
                          top=0.84, bottom=0.07, wspace=0.08)
    ax_img = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2], projection="3d")
    total = FRAMES_F1 + FRAMES_F2 + FRAMES_F3
    estado = "pieza íntegra" if recon.integro else f"{len(recon.lagunas)} laguna(s) de fractura"

    def actualizar_zona(f):
        """Animación con zona faltante: astillas → selección por splines → capa reconstruida."""
        for txt in list(fig.texts):
            txt.remove()
        if f < FRAMES_F1:
            fase = "Fase 1 · Diagnóstico: fragmentos, astillas y puntos de control"
            if f == 0:
                dibujar_seleccion(ax_img, recon, progreso=0, region=False, titulo="Foto + puntos de control")
                dibujar_reconstruida(ax2, recon, progreso=0, titulo="Pieza conservada")
            dibujar_3d(ax3, recon, azim0 + 2 * f, elev, progreso_restauro=0, titulo="Astillas reales",
                       calidad=0.5)
        elif f < FRAMES_F1 + FRAMES_F2:
            k = (f - FRAMES_F1 + 1) / FRAMES_F2
            fase = "Fase 2 · Splines cúbicos delimitan la zona faltante y la rellenan"
            dibujar_seleccion(ax_img, recon, progreso=k, titulo="Selección por splines")
            dibujar_reconstruida(ax2, recon, progreso=k, titulo="Capa reconstruida")
            dibujar_3d(ax3, recon, azim0 + 2 * FRAMES_F1, elev, progreso_restauro=k,
                       titulo="Anastilosis virtual en curso", calidad=0.5)
        else:
            k = (f - FRAMES_F1 - FRAMES_F2) / FRAMES_F3
            fase = "Fase 3 · Revolución 3D con la capa reconstruida (360°)"
            dibujar_3d(ax3, recon, azim0 + 2 * FRAMES_F1 + 360 * k, elev,
                       titulo="Original + capa reconstruida", calidad=0.5)
        fig.text(0.5, 0.95, "Reconstrucción de un Kero Tiwanaku por splines cúbicos",
                 ha="center", fontsize=14, weight="bold", color=TEXTO)
        fig.text(0.5, 0.895, fase, ha="center", fontsize=10.5, color=ACENTO)
        return []

    def actualizar(f):
        if recon.zona is not None and usar_foto:
            return actualizar_zona(f)
        for txt in list(fig.texts):
            txt.remove()
        # Los paneles 2D solo se redibujan cuando cambian (el 3D cambia en cada fotograma)
        if f < FRAMES_F1:
            fase = f"Fase 1 · Diagnóstico: {estado} y nodos supervivientes"
            if f == 0:
                dibujar_imagen(ax_img, recon, superposicion=True, titulo="Foto original + contorno")
                dibujar_2d(ax2, recon, mostrar_spline=False, titulo="Perfil r(z)")
            dibujar_3d(ax3, recon, azim0 + 2 * f, elev, progreso_restauro=0, usar_foto=usar_foto,
                       titulo="Pieza tal como se conserva", calidad=0.5)
        elif f < FRAMES_F1 + FRAMES_F2:
            k = (f - FRAMES_F1 + 1) / FRAMES_F2
            fase = ("Fase 2 · Spline cúbico C² cerrando la fractura" if not recon.integro
                    else "Fase 2 · Spline cúbico C² ajustando el perfil íntegro")
            dibujar_2d(ax2, recon, progreso_spline=k, titulo="S''(z₀) = S''(zₙ) = 0")
            dibujar_3d(ax3, recon, azim0 + 2 * FRAMES_F1, elev, progreso_restauro=k,
                       usar_foto=usar_foto, titulo="Anastilosis virtual en curso", calidad=0.5)
        else:
            k = (f - FRAMES_F1 - FRAMES_F2) / FRAMES_F3
            fase = "Fase 3 · Revolución 3D completa (360°)"
            if f == FRAMES_F1 + FRAMES_F2:
                dibujar_imagen(ax_img, recon, titulo="Foto original")
                dibujar_2d(ax2, recon, titulo="Perfil reconstruido")
            dibujar_3d(ax3, recon, azim0 + 2 * FRAMES_F1 + 360 * k, elev, usar_foto=usar_foto,
                       titulo="Original texturizado · malla cian = restauro", calidad=0.5)
        fig.text(0.5, 0.95, "Reconstrucción de un Kero Tiwanaku por splines cúbicos",
                 ha="center", fontsize=14, weight="bold", color=TEXTO)
        fig.text(0.5, 0.895, fase, ha="center", fontsize=10.5, color=ACENTO)
        return []

    anim = FuncAnimation(fig, actualizar, frames=total, blit=False)
    anim.save(ruta, writer=PillowWriter(fps=15), savefig_kwargs={"facecolor": BG},
              progress_callback=(lambda i, n: progreso(i + 1, n)) if progreso else None)
    return ruta


def abrir_gif(ruta_gif):
    if sys.platform.startswith("win"):
        os.startfile(ruta_gif)
    elif sys.platform.startswith("darwin"):
        subprocess.run(["open", ruta_gif])
    else:
        subprocess.run(["xdg-open", ruta_gif])


# ---------------------------------------------------------------------------
# Interfaz gráfica (modo oscuro)
# ---------------------------------------------------------------------------
def aplicar_tema(raiz):
    from tkinter import ttk
    st = ttk.Style(raiz)
    st.theme_use("clam")
    fuente = ("Segoe UI", 10)
    st.configure(".", background=PANEL, foreground=TEXTO, fieldbackground=CARD,
                 bordercolor=BORDE, lightcolor=PANEL, darkcolor=PANEL, troughcolor=CARD,
                 focuscolor=ACENTO, font=fuente, insertcolor=TEXTO)
    st.configure("TFrame", background=PANEL)
    st.configure("Fondo.TFrame", background=BG)
    st.configure("Tarjeta.TFrame", background=CARD)
    st.configure("TLabel", background=PANEL, foreground=TEXTO)
    st.configure("Tenue.TLabel", background=PANEL, foreground=TENUE, font=("Segoe UI", 9))
    st.configure("Seccion.TLabel", background=PANEL, foreground=ACENTO, font=("Segoe UI", 8, "bold"))
    st.configure("Titulo.TLabel", background=PANEL, foreground=TEXTO, font=("Segoe UI Semibold", 15))
    st.configure("Valor.TLabel", background=PANEL, foreground=TEXTO, font=("Consolas", 9))
    st.configure("Barra.TLabel", background=BG, foreground=TENUE, font=("Segoe UI", 9))
    st.configure("TarjetaK.TLabel", background=CARD, foreground=TENUE, font=("Segoe UI", 9))
    st.configure("TarjetaV.TLabel", background=CARD, foreground=TEXTO, font=("Segoe UI Semibold", 10))
    st.configure("TButton", background=CARD, foreground=TEXTO, borderwidth=0, padding=(10, 7),
                 relief="flat")
    st.map("TButton", background=[("disabled", PANEL), ("pressed", BORDE), ("active", BORDE)],
           foreground=[("disabled", "#5b6270")])
    st.configure("Chico.TButton", padding=(4, 5), font=("Segoe UI", 9))
    st.configure("Acento.TButton",background=ACENTO, foreground="#16110e",
                 font=("Segoe UI Semibold", 10))
    st.map("Acento.TButton", background=[("disabled", "#4a3226"), ("pressed", ACENTO_HOVER),
                                         ("active", ACENTO_HOVER)],
           foreground=[("disabled", "#8a776c")])
    st.configure("Horizontal.TScale", background=TENUE, troughcolor=CARD, bordercolor=PANEL,
                 lightcolor=TENUE, darkcolor=TENUE, sliderthickness=14)
    st.map("Horizontal.TScale", background=[("active", ACENTO)])
    st.configure("TCheckbutton", background=PANEL, foreground=TEXTO, indicatorbackground=CARD,
                 indicatorforeground=TEXTO)
    st.map("TCheckbutton", background=[("active", PANEL)],
           indicatorbackground=[("selected", ACENTO), ("!selected", CARD)])
    st.configure("TCombobox", fieldbackground=CARD, background=CARD, foreground=TEXTO,
                 arrowcolor=TEXTO, selectbackground=CARD, selectforeground=TEXTO, padding=4)
    st.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", TEXTO)],
           selectbackground=[("readonly", CARD)], selectforeground=[("readonly", TEXTO)])
    st.configure("TSpinbox", fieldbackground=CARD, background=CARD, foreground=TEXTO,
                 arrowcolor=TEXTO, padding=4)
    st.configure("Horizontal.TProgressbar", background=CIAN, troughcolor=CARD,
                 bordercolor=PANEL, lightcolor=CIAN, darkcolor=CIAN, thickness=6)
    st.configure("Vertical.TScrollbar", background=CARD, troughcolor=PANEL, arrowcolor=TENUE,
                 bordercolor=PANEL)
    raiz.option_add("*TCombobox*Listbox.background", CARD)
    raiz.option_add("*TCombobox*Listbox.foreground", TEXTO)
    raiz.option_add("*TCombobox*Listbox.selectBackground", ACENTO)
    raiz.option_add("*TCombobox*Listbox.selectForeground", "#16110e")
    raiz.configure(bg=BG)


def barra_titulo_oscura(raiz):
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes
        raiz.update()
        hwnd = ctypes.windll.user32.GetParent(raiz.winfo_id())
        valor = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(valor), ctypes.sizeof(valor))
    except Exception:
        pass


def lanzar_gui():
    import tkinter as tk
    from tkinter import filedialog, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    raiz = tk.Tk()
    raiz.title("Kero Tiwanaku · Anastilosis virtual con splines cúbicos")
    ancho_p, alto_p = raiz.winfo_screenwidth(), raiz.winfo_screenheight()
    raiz.geometry(f"{int(ancho_p * 0.9)}x{int(alto_p * 0.86)}+{int(ancho_p * 0.05)}+{int(alto_p * 0.04)}")
    raiz.minsize(1100, 680)
    aplicar_tema(raiz)
    barra_titulo_oscura(raiz)

    estado = {"ruta": None, "recon": None, "tarea": None, "progreso": (0, 1),
              "hilo": None, "error": None}

    # ---- Barra lateral ---------------------------------------------------
    lateral = ttk.Frame(raiz, padding=(16, 14, 16, 10), width=330)
    lateral.pack(side=tk.LEFT, fill=tk.Y)
    lateral.pack_propagate(False)
    ttk.Label(lateral, text="Kero Tiwanaku", style="Titulo.TLabel").pack(anchor="w")
    ttk.Label(lateral, text="Anastilosis virtual · spline cúbico natural C²",
              style="Tenue.TLabel").pack(anchor="w", pady=(0, 10))

    def seccion(texto):
        ttk.Label(lateral, text=texto.upper(), style="Seccion.TLabel").pack(anchor="w", pady=(12, 4))

    seccion("1 · Imagen")
    btn_examinar = ttk.Button(lateral, text="📂  Examinar imagen…   Ctrl+O", style="Acento.TButton")
    btn_examinar.pack(fill=tk.X)
    fila_demo = ttk.Frame(lateral)
    fila_demo.pack(fill=tk.X, pady=(6, 0))
    for c in range(3):
        fila_demo.columnconfigure(c, weight=1)
    lbl_archivo = ttk.Label(lateral, text="Perfil sintético (sin imagen)", style="Tenue.TLabel",
                            wraplength=290)
    lbl_archivo.pack(anchor="w", pady=(6, 0))

    seccion("2 · Detección")
    var_metodo = tk.StringVar(value="Automático")
    var_umbral = tk.IntVar(value=0)
    var_offset = tk.IntVar(value=0)
    var_altura = tk.DoubleVar(value=ALTURA_KERO)
    var_theta = tk.IntVar(value=-70)
    var_elev = tk.IntVar(value=18)
    var_textura = tk.BooleanVar(value=True)
    var_superp = tk.BooleanVar(value=False)
    var_capa = tk.BooleanVar(value=True)

    fila = ttk.Frame(lateral)
    fila.pack(fill=tk.X, pady=2)
    ttk.Label(fila, text="Método").pack(side=tk.LEFT)
    combo = ttk.Combobox(fila, textvariable=var_metodo, values=list(METODOS), state="readonly", width=17)
    combo.pack(side=tk.RIGHT)

    def deslizador(texto, var, desde, hasta, al_cambiar, formato="{}"):
        marco = ttk.Frame(lateral)
        marco.pack(fill=tk.X, pady=(6, 0))
        cab = ttk.Frame(marco)
        cab.pack(fill=tk.X)
        ttk.Label(cab, text=texto).pack(side=tk.LEFT)
        valor = ttk.Label(cab, text="", style="Valor.TLabel")
        valor.pack(side=tk.RIGHT)

        def refrescar(*_):
            valor.config(text=formato.format(var.get()))

        def mover(v):
            entero = int(round(float(v)))
            if entero != var.get():
                var.set(entero)
                refrescar()
                al_cambiar()

        ttk.Scale(marco, from_=desde, to=hasta, variable=var, orient=tk.HORIZONTAL,
                  command=mover).pack(fill=tk.X, pady=(2, 0))
        var.trace_add("write", refrescar)
        refrescar()

    deslizador("Umbral de binarización", var_umbral, 0, 255,
               lambda: programar_recalculo(), "{}")
    deslizador("Offset del eje Z (px)", var_offset, -120, 120, lambda: programar_recalculo(), "{:+d}")

    fila = ttk.Frame(lateral)
    fila.pack(fill=tk.X, pady=(8, 0))
    ttk.Label(fila, text="Altura real del kero (cm)").pack(side=tk.LEFT)
    spin = ttk.Spinbox(fila, from_=3, to=40, increment=0.5, textvariable=var_altura, width=6,
                       command=lambda: programar_recalculo())
    spin.pack(side=tk.RIGHT)
    ttk.Label(lateral, text="Umbral 0 = automático (Otsu). Solo aplica a «Color de fondo» y «Brillo».",
              style="Tenue.TLabel", wraplength=290).pack(anchor="w", pady=(4, 0))

    seccion("3 · Vista 3D")
    deslizador("Rotación θ (°)", var_theta, -180, 180, lambda: actualizar_vista(), "{}°")
    deslizador("Elevación (°)", var_elev, -10, 60, lambda: actualizar_vista(), "{}°")
    ttk.Checkbutton(lateral, text="Textura de la foto sobre el modelo", variable=var_textura,
                    command=lambda: redibujar()).pack(anchor="w", pady=(8, 0))
    ttk.Checkbutton(lateral, text="Mostrar contorno y nodos sobre la foto", variable=var_superp,
                    command=lambda: redibujar()).pack(anchor="w", pady=(4, 0))
    ttk.Checkbutton(lateral, text="Mostrar capa reconstruida en 3D", variable=var_capa,
                    command=lambda: redibujar()).pack(anchor="w", pady=(4, 0))

    seccion("4 · Animación")
    btn_gif = ttk.Button(lateral, text="⚙  Generar animación GIF   Ctrl+G", style="Acento.TButton")
    btn_gif.pack(fill=tk.X)
    barra = ttk.Progressbar(lateral, maximum=100)
    barra.pack(fill=tk.X, pady=(8, 2))
    lbl_prog = ttk.Label(lateral, text="", style="Tenue.TLabel")
    lbl_prog.pack(anchor="w")
    btn_abrir = ttk.Button(lateral, text="🎬  Abrir GIF reconstruido",
                           command=lambda: abrir_gif(RUTA_GIF), state=tk.DISABLED)
    btn_abrir.pack(fill=tk.X, pady=(4, 0))
    if os.path.exists(RUTA_GIF):
        btn_abrir.config(state=tk.NORMAL)

    # ---- Zona principal -------------------------------------------------
    principal = ttk.Frame(raiz, style="Fondo.TFrame", padding=(10, 10, 12, 0))
    principal.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    cabecera = ttk.Frame(principal, style="Fondo.TFrame")
    cabecera.pack(fill=tk.X)
    insignia = tk.Label(cabecera, text="", font=("Segoe UI Semibold", 10), padx=12, pady=4,
                        fg="#111", bg=TENUE)
    insignia.pack(side=tk.LEFT)
    tarjetas = {}
    for clave, titulo in [("altura", "Altura"), ("base", "Ø base"), ("cintura", "Ø cintura"),
                          ("boca", "Ø boca"), ("nodos", "Puntos"), ("bandas", "Patrones")]:
        t = ttk.Frame(cabecera, style="Tarjeta.TFrame", padding=(10, 3))
        t.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(t, text=titulo, style="TarjetaK.TLabel").pack(side=tk.LEFT)
        v = ttk.Label(t, text="—", style="TarjetaV.TLabel")
        v.pack(side=tk.LEFT, padx=(6, 0))
        tarjetas[clave] = v

    fig = Figure(facecolor=BG)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.35, 0.85], height_ratios=[1, 1],
                          left=0.01, right=0.99, top=0.95, bottom=0.05, wspace=0.06, hspace=0.18)
    ax_img = fig.add_subplot(gs[:, 0])
    ax_3d = fig.add_subplot(gs[:, 1], projection="3d")
    ax_det = fig.add_subplot(gs[0, 2])
    ax_2d = fig.add_subplot(gs[1, 2])
    lienzo = FigureCanvasTkAgg(fig, master=principal)
    lienzo.get_tk_widget().configure(bg=BG, highlightthickness=0)
    lienzo.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=(8, 0))

    pie = ttk.Frame(principal, style="Fondo.TFrame")
    pie.pack(fill=tk.X)
    txt_info = tk.Text(pie, height=6, wrap="word", font=("Consolas", 9), bg=PANEL, fg=TEXTO,
                       relief="flat", insertbackground=TEXTO, padx=10, pady=6,
                       highlightthickness=1, highlightbackground=BORDE)
    txt_info.pack(fill=tk.X, pady=(6, 4))
    barra_estado = ttk.Label(principal, text="Listo", style="Barra.TLabel")
    barra_estado.pack(fill=tk.X, pady=(0, 6))

    # ---- Lógica ---------------------------------------------------------
    def mostrar_info(texto):
        txt_info.config(state=tk.NORMAL)
        txt_info.delete("1.0", tk.END)
        txt_info.insert(tk.END, texto)
        txt_info.config(state=tk.DISABLED)

    def actualizar_cabecera(recon, aviso):
        if aviso:
            insignia.config(text="  RESPALDO SINTÉTICO  ", bg=AMBAR)
        elif recon.integro and not recon.laterales:
            insignia.config(text="  ✔ PIEZA ÍNTEGRA  ", bg=VERDE)
        elif recon.integro:
            insignia.config(text="  ◐ DAÑO LATERAL  ", bg=VIOLETA)
        else:
            insignia.config(text=f"  ✖ FRACTURADO · {len(recon.lagunas)} laguna(s)  ", bg=AMBAR)
        m = recon.medidas()
        tarjetas["altura"].config(text=f"{m['altura']:.1f} cm")
        tarjetas["base"].config(text=f"{2 * m['base']:.1f} cm")
        tarjetas["cintura"].config(text=f"{2 * m['cintura']:.1f} cm")
        tarjetas["boca"].config(text=f"{2 * m['boca']:.1f} cm")
        tarjetas["nodos"].config(text=str(len(recon.z_nodos)))
        bandas = recon.imagen.get("bandas_z") if recon.imagen else None
        tarjetas["bandas"].config(text=f"{len(bandas)} transic." if bandas is not None else "—")

    def redibujar():
        recon = estado["recon"]
        if recon is None:
            return
        titulo_img = "Foto original" + (" · contorno OpenCV" if var_superp.get() else "")
        dibujar_imagen(ax_img, recon, superposicion=var_superp.get(), titulo=titulo_img)
        dibujar_3d(ax_3d, recon, var_theta.get(), var_elev.get(),
                   progreso_restauro=1.0 if var_capa.get() else 0.0, usar_foto=var_textura.get(),
                   titulo="Reconstrucción 3D  ·  arrastra para rotar")
        if recon.zona is not None:
            dibujar_seleccion(ax_det, recon, titulo="Zona faltante · splines")
            dibujar_reconstruida(ax_2d, recon, titulo="Capa reconstruida")
        else:
            dibujar_imagen(ax_det, recon, superposicion=True, titulo="Detección")
            dibujar_2d(ax_2d, recon, titulo="Perfil r(z) + spline", leyenda=True)
        lienzo.draw_idle()

    def recalcular():
        estado["tarea"] = None
        raiz.config(cursor="watch")
        barra_estado.config(text="Analizando imagen…")
        raiz.update_idletasks()
        try:
            altura = float(var_altura.get())
        except (tk.TclError, ValueError):
            altura = ALTURA_KERO
        recon, aviso = obtener_reconstruccion(estado["ruta"], METODOS[var_metodo.get()],
                                              var_umbral.get(), var_offset.get(), altura)
        estado["recon"] = recon
        redibujar()
        actualizar_cabecera(recon, aviso)
        mostrar_info((aviso + "\n" if aviso else "") + recon.resumen())
        raiz.config(cursor="")
        barra_estado.config(text=aviso or ("Pieza íntegra: no se detectaron lagunas."
                                           if recon.integro else
                                           "Fractura detectada y reconstruida con spline cúbico."))

    def programar_recalculo():
        if estado["tarea"]:
            raiz.after_cancel(estado["tarea"])
        estado["tarea"] = raiz.after(350, recalcular)

    def actualizar_vista():
        ax_3d.view_init(elev=var_elev.get(), azim=var_theta.get())
        lienzo.draw_idle()

    def cargar(ruta, nombre=None):
        estado["ruta"] = ruta
        lbl_archivo.config(text=nombre or (os.path.basename(ruta) if ruta else "Perfil sintético (sin imagen)"))
        recalcular()

    def examinar(_=None):
        ruta = filedialog.askopenfilename(
            title="Foto del kero (roto o íntegro)",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"), ("Todos", "*.*")])
        if ruta:
            cargar(ruta)

    def demo(roto):
        ruta = RUTA_DEMO_ROTO if roto else RUTA_DEMO_INTEGRO
        crear_imagen_demo(ruta, roto=roto)
        cargar(ruta)

    def restablecer():
        var_metodo.set("Automático")
        var_umbral.set(0)
        var_offset.set(0)
        var_altura.set(ALTURA_KERO)
        recalcular()

    btn_examinar.config(command=examinar)
    ttk.Label(fila_demo, text="Ejemplos", style="Tenue.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
    for col, (texto, accion) in enumerate([("Roto", lambda: demo(True)), ("Íntegro", lambda: demo(False)),
                                           ("Sintético", lambda: cargar(None))]):
        ttk.Button(fila_demo, text=texto, style="Chico.TButton", command=accion).grid(
            row=1, column=col, sticky="ew", padx=(0 if col == 0 else 3, 0 if col == 2 else 3), pady=(2, 0))
    combo.bind("<<ComboboxSelected>>", lambda _: recalcular())
    spin.bind("<Return>", lambda _: recalcular())
    ttk.Button(lateral, text="↺  Restablecer detección", command=restablecer).pack(fill=tk.X, pady=(10, 0))

    def generar(_=None):
        if estado["hilo"] is not None and estado["hilo"].is_alive():
            return
        recon = estado["recon"]
        btn_gif.config(state=tk.DISABLED)
        btn_abrir.config(state=tk.DISABLED)
        estado["error"] = None
        estado["progreso"] = (0, FRAMES_F1 + FRAMES_F2 + FRAMES_F3)
        barra_estado.config(text="Renderizando animación… puedes seguir explorando el modelo.")

        def trabajo():
            try:
                generar_gif(recon, RUTA_GIF, var_theta.get(), var_elev.get(), var_textura.get(),
                            progreso=lambda i, n: estado.__setitem__("progreso", (i, n)))
            except Exception as e:  # se informa en la GUI
                estado["error"] = e

        estado["hilo"] = threading.Thread(target=trabajo, daemon=True)
        estado["hilo"].start()
        vigilar()

    def vigilar():
        i, n = estado["progreso"]
        barra["value"] = 100 * i / max(n, 1)
        lbl_prog.config(text=f"Fotograma {i}/{n}")
        if estado["hilo"].is_alive():
            raiz.after(150, vigilar)
            return
        btn_gif.config(state=tk.NORMAL)
        if estado["error"]:
            lbl_prog.config(text="Error al generar el GIF")
            barra_estado.config(text=f"Error: {estado['error']}")
        else:
            btn_abrir.config(state=tk.NORMAL)
            lbl_prog.config(text="✔ GIF listo")
            barra_estado.config(text=f"GIF exportado en {RUTA_GIF}")

    btn_gif.config(command=generar)
    raiz.bind("<Control-o>", examinar)
    raiz.bind("<Control-g>", generar)
    cargar(None)
    raiz.mainloop()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # consola cp1252 de Windows
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sin-gui", action="store_true", help="genera el GIF sin abrir la interfaz")
    p.add_argument("--demo", action="store_true", help="crea las imágenes de prueba (rota e íntegra)")
    p.add_argument("--imagen", help="foto del kero")
    p.add_argument("--metodo", default="auto", choices=sorted(set(METODOS.values())))
    p.add_argument("--umbral", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--altura", type=float, default=ALTURA_KERO)
    p.add_argument("--theta", type=float, default=-70.0)
    args = p.parse_args()

    if args.demo:
        crear_imagen_demo(RUTA_DEMO_ROTO, roto=True)
        crear_imagen_demo(RUTA_DEMO_INTEGRO, roto=False)
        print("Imágenes demo:", RUTA_DEMO_ROTO, RUTA_DEMO_INTEGRO)
    if args.sin_gui:
        recon, aviso = obtener_reconstruccion(args.imagen, args.metodo, args.umbral,
                                              args.offset, args.altura)
        if aviso:
            print(aviso)
        print(recon.resumen())
        generar_gif(recon, RUTA_GIF, args.theta,
                    progreso=lambda i, n: print(f"\rFotograma {i}/{n}", end="", flush=True))
        print("\nGIF exportado:", RUTA_GIF)
    elif not args.demo:
        lanzar_gui()


if __name__ == "__main__":
    main()
