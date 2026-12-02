# Kero Tiwanaku — Reconstrucción digital con splines cúbicos

Reconstruye la zona faltante de un kero (vaso ceremonial Tiwanaku) roto en dos fragmentos:

1. **OpenCV** separa la pieza del fondo y detecta, columna por columna, el borde de fractura de cada fragmento.
2. **Splines cúbicos naturales** (continuidad C⁰, C¹ y C²) interpolan la silueta entre ambos bordes.
3. En cada columna, **otro spline interpola el color** (R, G, B) entre el fragmento superior e inferior.
4. La superficie reconstruida se texturiza y se anima en 3D: cada fotograma sale del modelo matemático.

## Ejecutar
```bash
pip install opencv-python numpy scipy matplotlib
python kero_spline.py
```

Resultados: `reconstruccion_kero_tiwanaku.gif` y `video_reconstruccion_kero.mp4` (con subtítulos `.srt`).

---
Métodos Numéricos · UMSA · **Luis Alejandro Zeballos Quiroz** · luis.zeballos.quiroz@gmail.com
