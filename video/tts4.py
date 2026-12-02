"""Narración con voz neural natural (Microsoft Edge TTS, voz boliviana es-BO-SofiaNeural).

Uso: python tts4.py [velocidad]   p. ej. python tts4.py +5%
Requiere internet y el paquete edge-tts (pip install edge-tts). Genera audio4/s{i}.wav.
"""
import asyncio
import json
import os
import subprocess
import sys

import edge_tts
import imageio_ffmpeg

S = os.path.dirname(os.path.abspath(__file__))
VOZ = os.environ.get("VOZ", "es-BO-SofiaNeural")
RATE = sys.argv[1] if len(sys.argv) > 1 else "+0%"
OUT = os.path.join(S, "audio4")
os.makedirs(OUT, exist_ok=True)
guion = json.load(open(os.path.join(S, "guion4.json"), encoding="utf-8"))
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()


async def una(i, texto):
    mp3 = os.path.join(OUT, f"s{i}.mp3")
    await edge_tts.Communicate(texto, VOZ, rate=RATE).save(mp3)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", mp3, "-ac", "1", "-ar", "24000",
                    # recorta silencios del principio y del final
                    "-af", "silenceremove=start_periods=1:start_threshold=-50dB,"
                           "areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse",
                    os.path.join(OUT, f"s{i}.wav")], check=True)


async def main():
    for i, g in enumerate(guion):
        await una(i, g["voz"])
        print(i, g["escena"], flush=True)


asyncio.run(main())
