#!/usr/bin/env python3
"""Motor de medición y ejecución para Agente DJ.

Este módulo SOLO mide audios y ejecuta las recetas declaradas en ronda.json.
No toma decisiones artísticas ni modifica reglas.md, casos.json o votos.csv.
No lee la carpeta examen/ salvo en Fase 4 con permitir_examen=true.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

# Perfiles Krumhansl-Schmuckler para estimación tonal (estimación heurística).
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_CAMELOT_MAJOR = {
    "C": "8B", "C#": "3B", "D": "10B", "D#": "5B", "E": "12B", "F": "7B",
    "F#": "2B", "G": "9B", "G#": "4B", "A": "11B", "A#": "6B", "B": "1B",
}
_CAMELOT_MINOR = {
    "C": "5A", "C#": "12A", "D": "7A", "D#": "2A", "E": "9A", "F": "4A",
    "F#": "11A", "G": "6A", "G#": "1A", "A": "8A", "A#": "3A", "B": "10A",
}

_DEFAULT_EXTS = (".wav", ".mp3")
_EVENT_KEYWORDS = {
    "sirena": "sirena",
    "corneta": "corneta",
    "horn": "corneta",
    "airhorn": "corneta",
    "voz": "voz_dj",
    "grito": "voz_dj",
    "frase": "voz_dj",
    "acappella": "voz_dj",
    "acapella": "voz_dj",
    "pisada": "voz_dj",
    "bajo": "corte_bajo",
    "grave": "corte_bajo",
    "sub": "corte_bajo",
    "corte": "corte",
    "cut": "corte",
    "drop": "drop",
    "pausa": "pausa",
    "silencio": "pausa",
    "frenada": "frenada",
    "brake": "frenada",
    "rewind": "rewind",
    "loop": "loop",
    "percusion": "percusion_agregada",
    "percusión": "percusion_agregada",
    "redoble": "percusion_agregada",
    "rulo": "percusion_agregada",
    "base": "percusion_agregada",
    "bateria": "percusion_agregada",
    "batería": "percusion_agregada",
    "riser": "sweep_riser",
    "sweep": "sweep_riser",
    "subida": "sweep_riser",
    "delay": "efecto_delay",
    "echo": "efecto_delay",
    "eco": "efecto_delay",
    "reverb": "efecto_reverb",
    "efecto": "efecto",
    "fx": "efecto",
    "scratch": "scratch",
    "edit": "edicion",
    "remix": "edicion",
}


# ---------------------------------------------------------------------------
# Utilidades generales y seguridad de rutas
# ---------------------------------------------------------------------------

def _scalar_float(val: Any) -> float:
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    return float(arr[0]) if arr.size else 0.0


def fmt_tiempo(segundos: float) -> str:
    segundos = max(0.0, float(segundos))
    horas = int(segundos // 3600)
    mins = int((segundos % 3600) // 60)
    segs = segundos % 60
    if horas > 0:
        return f"{horas:02d}:{mins:02d}:{segs:05.2f}"
    return f"{mins:02d}:{segs:05.2f}"


def _db(x: float, floor_db: float = -80.0) -> float:
    return float(max(floor_db, 20.0 * math.log10(max(float(x), 1e-12))))


def _normalizar_texto(s: str) -> str:
    return s.lower().strip()


def verificar_sin_examen(drive_root: Path, ruta: Path, fase: int, permitir_examen: bool) -> None:
    """Impide leer examen/ antes de Fase 4 o sin permiso explícito."""
    if fase == 4 and permitir_examen:
        return
    try:
        rel = ruta.resolve().relative_to(drive_root.resolve())
    except ValueError:
        return
    partes = [p.lower() for p in rel.parts]
    if "examen" in partes:
        raise PermissionError(
            f"Acceso bloqueado a '{rel}': examen/ no se puede usar en Fase {fase} "
            f"(permitir_examen={permitir_examen})."
        )


def buscar_audio(
    carpeta: Path,
    nombre_base: str,
    formatos: tuple[str, ...] = _DEFAULT_EXTS,
) -> Path | None:
    """Busca un archivo de audio aceptando .wav y .mp3 sin distinguir mayúsculas."""
    if not carpeta.exists():
        return None
    exts = tuple(e.lower() for e in formatos)
    objetivo = nombre_base.lower()

    # Si ya vino con extensión explícita.
    p_directo = carpeta / nombre_base
    if p_directo.is_file() and p_directo.suffix.lower() in exts:
        return p_directo

    # Orden de preferencia según `formatos`.
    candidatos = [f for f in carpeta.iterdir() if f.is_file()]
    for f in candidatos:
        if f.name.lower() == objetivo and f.suffix.lower() in exts:
            return f
    for ext in exts:
        for f in candidatos:
            if f.stem.lower() == objetivo and f.suffix.lower() == ext:
                return f
    return None


def listar_audios(
    carpeta: Path,
    formatos: tuple[str, ...] = _DEFAULT_EXTS,
) -> list[Path]:
    if not carpeta.exists():
        return []
    exts = {e.lower() for e in formatos}
    return sorted(
        f for f in carpeta.iterdir()
        if f.is_file() and f.suffix.lower() in exts
    )


# ---------------------------------------------------------------------------
# E/S de audio (.wav y .mp3)
# ---------------------------------------------------------------------------

def _to_stereo_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.shape[0] in (1, 2) and arr.shape[1] >= arr.shape[0]:
        out = arr
    else:
        out = arr.T
    if out.shape[0] == 1:
        return np.repeat(out, 2, axis=0)
    if out.shape[0] > 2:
        return out[:2, :]
    return out


def _resample_stereo(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio.astype(np.float32, copy=False)
    g = math.gcd(int(sr_in), int(sr_out))
    up = int(sr_out) // g
    down = int(sr_in) // g
    chans = [
        signal.resample_poly(audio[c].astype(np.float64), up, down).astype(np.float32)
        for c in range(audio.shape[0])
    ]
    return np.stack(chans, axis=0)


def _leer_con_ffmpeg(
    ruta: Path,
    sr_objetivo: int | None = None,
    mono: bool = False,
    inicio_s: float | None = None,
    duracion_s: float | None = None,
) -> tuple[np.ndarray, int]:
    """Decodifica .mp3 o .wav usando ffmpeg directo a float32 (soporta recorte por ventana)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"No se encontró ffmpeg para leer {ruta.name}.")
    sr_real = sr_objetivo
    if sr_real is None:
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            proc_p = subprocess.run(
                [
                    ffprobe, "-v", "error", "-select_streams", "a:0",
                    "-show_entries", "stream=sample_rate",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(ruta),
                ],
                capture_output=True, text=True, check=False,
            )
            if proc_p.returncode == 0 and proc_p.stdout.strip().isdigit():
                sr_real = int(proc_p.stdout.strip())
    if sr_real is None:
        sr_real = 44100

    canales = 1 if mono else 2
    cmd = [ffmpeg, "-v", "error"]
    if inicio_s is not None and inicio_s > 0:
        cmd += ["-ss", f"{float(inicio_s):.3f}"]
    cmd += ["-i", str(ruta)]
    if duracion_s is not None and duracion_s > 0:
        cmd += ["-t", f"{float(duracion_s):.3f}"]
    cmd += [
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", str(canales), "-ar", str(sr_real), "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg falló leyendo {ruta.name}: {err}")
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if canales == 1:
        return raw.copy(), sr_real
    if raw.size % 2 != 0:
        raw = raw[:-1]
    stereo = raw.reshape(-1, 2).T.copy()
    return stereo, sr_real


def cargar_audio(
    ruta: Path,
    sr_objetivo: int | None = None,
    mono: bool = False,
    inicio_s: float | None = None,
    duracion_s: float | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Carga .wav o .mp3 y devuelve (audio, sr, metadata).

    Si mono=True, audio tiene forma (N,). Si mono=False, forma (2, N).
    Si se pasan inicio_s/duracion_s, lee solo esa ventana para ahorrar memoria.
    """
    ext = ruta.suffix.lower()
    if ext not in _DEFAULT_EXTS:
        raise ValueError(f"Formato no soportado para {ruta.name}: {ext} (se aceptan .wav y .mp3)")

    meta: dict[str, Any] = {
        "archivo": ruta.name,
        "formato": ext.lstrip("."),
    }

    sr_orig: int
    audio: np.ndarray
    if ext == ".wav":
        import soundfile as sf
        with sf.SoundFile(str(ruta)) as f:
            sr_orig = int(f.samplerate)
            meta["canales_originales"] = int(f.channels)
            meta["sr_original"] = sr_orig
            if inicio_s is not None and inicio_s > 0:
                f.seek(min(len(f), int(float(inicio_s) * sr_orig)))
            frames = -1 if duracion_s is None else max(0, int(float(duracion_s) * sr_orig))
            data = f.read(frames=frames, dtype="float32", always_2d=True)
        audio = _to_stereo_f32(data.T)
    else:
        try:
            dec, sr_orig = _leer_con_ffmpeg(
                ruta, sr_objetivo=sr_objetivo, mono=mono,
                inicio_s=inicio_s, duracion_s=duracion_s,
            )
            meta["canales_originales"] = 1 if mono else 2
            meta["sr_original"] = int(sr_orig)
            audio = dec if mono else _to_stereo_f32(dec)
        except Exception:
            import librosa
            off = float(inicio_s) if inicio_s else 0.0
            data, sr_orig = librosa.load(
                str(ruta), sr=sr_objetivo, mono=mono, offset=off, duration=duracion_s
            )
            arr = np.asarray(data, dtype=np.float32)
            meta["canales_originales"] = 1 if arr.ndim == 1 else int(arr.shape[0])
            meta["sr_original"] = int(sr_orig)
            audio = arr if mono else _to_stereo_f32(arr)

    if sr_objetivo is not None and sr_orig != sr_objetivo:
        if audio.ndim == 1:
            g = math.gcd(int(sr_orig), int(sr_objetivo))
            audio = signal.resample_poly(
                audio.astype(np.float64), int(sr_objetivo) // g, int(sr_orig) // g
            ).astype(np.float32)
        else:
            audio = _resample_stereo(audio, sr_orig, sr_objetivo)
        sr_out = int(sr_objetivo)
    else:
        sr_out = int(sr_orig)

    n_samples = audio.shape[0] if audio.ndim == 1 else audio.shape[1]
    duracion = float(n_samples) / float(sr_out) if sr_out > 0 else 0.0
    meta["duracion_s"] = round(duracion, 3)
    meta["duracion_fmt"] = fmt_tiempo(duracion)

    if mono:
        if audio.ndim == 1:
            return audio.astype(np.float32, copy=False), sr_out, meta
        return np.mean(audio, axis=0).astype(np.float32), sr_out, meta
    return _to_stereo_f32(audio), sr_out, meta


def obtener_duracion_rapida(ruta: Path) -> float | None:
    """Obtiene duración en segundos sin cargar todo el archivo si es posible."""
    ext = ruta.suffix.lower()
    if ext == ".wav":
        try:
            import soundfile as sf
            return float(sf.info(str(ruta)).duration)
        except Exception:
            pass
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(ruta),
            ],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0:
            try:
                return float(proc.stdout.strip())
            except ValueError:
                pass
    try:
        _, _, meta = cargar_audio(ruta, sr_objetivo=8000, mono=True)
        return float(meta["duracion_s"])
    except Exception:
        return None


def guardar_audio(
    audio_stereo: np.ndarray,
    sr: int,
    ruta_base_sin_ext: Path,
    exportar_mp3: bool = True,
    bitrate_mp3: str = "192k",
) -> dict[str, Any]:
    """Guarda .wav y opcionalmente .mp3 (vía ffmpeg)."""
    import soundfile as sf

    ruta_base_sin_ext.parent.mkdir(parents=True, exist_ok=True)
    stereo = _to_stereo_f32(audio_stereo)
    stereo = np.clip(stereo, -1.0, 1.0)
    ruta_wav = ruta_base_sin_ext.with_suffix(".wav")
    sf.write(str(ruta_wav), stereo.T, sr, subtype="PCM_16")

    resultado: dict[str, Any] = {"wav": str(ruta_wav), "mp3": None, "advertencias": []}
    if exportar_mp3:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            ruta_mp3 = ruta_base_sin_ext.with_suffix(".mp3")
            proc = subprocess.run(
                [
                    ffmpeg, "-y", "-v", "error",
                    "-i", str(ruta_wav),
                    "-codec:a", "libmp3lame",
                    "-b:a", bitrate_mp3,
                    str(ruta_mp3),
                ],
                capture_output=True, check=False,
            )
            if proc.returncode == 0 and ruta_mp3.exists():
                resultado["mp3"] = str(ruta_mp3)
            else:
                err = proc.stderr.decode("utf-8", errors="ignore").strip()
                resultado["advertencias"].append(f"No se pudo exportar MP3: {err}")
        else:
            resultado["advertencias"].append(
                "ffmpeg no está disponible; se exportó solo WAV."
            )
    return resultado


# ---------------------------------------------------------------------------
# Parser de info.txt
# ---------------------------------------------------------------------------

_TS_PATTERN = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.(\d+))?\b")


def _ts_a_segundos(match: re.Match[str]) -> float:
    h = int(match.group(1)) if match.group(1) else 0
    m = int(match.group(2))
    s = int(match.group(3))
    frac = float("0." + match.group(4)) if match.group(4) else 0.0
    return h * 3600.0 + m * 60.0 + s + frac


def parsear_info_txt(ruta: Path) -> dict[str, Any]:
    """Extrae texto crudo, temas, timestamps de transición y eventos anotados."""
    if not ruta.exists():
        return {
            "existe": False,
            "raw": "",
            "temas": [],
            "transiciones_s": [],
            "eventos_anotados": [],
            "notas": ["No se encontró info.txt en la carpeta del caso."],
        }

    raw = ruta.read_text(encoding="utf-8", errors="replace").strip()
    temas: list[str] = []
    transiciones: list[dict[str, Any]] = []
    eventos: list[dict[str, Any]] = []

    for linea in raw.splitlines():
        l_clean = linea.strip()
        if not l_clean:
            continue
        l_low = _normalizar_texto(l_clean)

        if any(k in l_low for k in ("tema", "track", "sale", "entra", "song")):
            temas.append(l_clean)

        matches = list(_TS_PATTERN.finditer(l_clean))
        es_transicion = any(
            k in l_low for k in ("transic", "mezcla", "mix", "cambia", "cambio", "pasa", "entra")
        )
        if matches and es_transicion:
            if len(matches) >= 2:
                ini = _ts_a_segundos(matches[0])
                fin = _ts_a_segundos(matches[1])
                if fin < ini:
                    ini, fin = fin, ini
                transiciones.append({
                    "inicio_s": round(ini, 3),
                    "fin_s": round(fin, 3),
                    "texto": l_clean,
                    "origen": "info.txt",
                    "estimacion": False,
                })
            else:
                t = _ts_a_segundos(matches[0])
                transiciones.append({
                    "inicio_s": round(t, 3),
                    "fin_s": None,
                    "texto": l_clean,
                    "origen": "info.txt",
                    "estimacion": True,
                    "nota": "Solo se anotó un minuto puntual; el ancho de ventana es estimado.",
                })

        for palabra, tipo in _EVENT_KEYWORDS.items():
            if palabra in l_low:
                ts_vals = [_ts_a_segundos(m) for m in matches]
                eventos.append({
                    "tipo": tipo,
                    "palabra_clave": palabra,
                    "segundo_s": round(ts_vals[0], 3) if ts_vals else None,
                    "segundo_fin_s": round(ts_vals[1], 3) if len(ts_vals) >= 2 else None,
                    "texto": l_clean,
                    "origen": "info.txt",
                    "estimacion": False if ts_vals else True,
                })
                break

    # Si no hubo línea explícita de transición pero sí timestamps sueltos en el texto, los guardamos como pista.
    if not transiciones:
        todos_ts = [_ts_a_segundos(m) for m in _TS_PATTERN.finditer(raw)]
        if len(todos_ts) == 2 and todos_ts[1] > todos_ts[0]:
            transiciones.append({
                "inicio_s": round(todos_ts[0], 3),
                "fin_s": round(todos_ts[1], 3),
                "texto": "Timestamps detectados en info.txt",
                "origen": "info.txt",
                "estimacion": True,
                "nota": "No tenían la palabra 'transición'; se infirió el rango.",
            })
        elif len(todos_ts) == 1:
            transiciones.append({
                "inicio_s": round(todos_ts[0], 3),
                "fin_s": None,
                "texto": "Timestamp único detectado en info.txt",
                "origen": "info.txt",
                "estimacion": True,
                "nota": "Se tomó como centro estimado de la transición.",
            })

    return {
        "existe": True,
        "raw": raw,
        "temas": temas,
        "transiciones_s": transiciones,
        "eventos_anotados": eventos,
    }


# ---------------------------------------------------------------------------
# Análisis de audio y mediciones (con estimaciones claramente marcadas)
# ---------------------------------------------------------------------------

def _energia_banda_rms(
    y: np.ndarray,
    sr: int,
    f_low: float,
    f_high: float,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula RMS por frame en una banda de frecuencias [f_low, f_high]."""
    nyq = 0.5 * sr
    lo = max(10.0, float(f_low)) / nyq
    hi = min(nyq * 0.98, float(f_high)) / nyq
    if lo >= hi:
        n_frames = max(1, 1 + (len(y) - frame_length) // hop_length)
        t = np.arange(n_frames) * hop_length / sr
        return t, np.zeros(n_frames, dtype=np.float32)
    sos = signal.butter(4, [lo, hi], btype="bandpass", output="sos")
    y_filt = signal.sosfiltfilt(sos, y.astype(np.float64)).astype(np.float32)
    n_frames = max(1, 1 + max(0, len(y_filt) - frame_length) // hop_length)
    padded = y_filt if len(y_filt) >= frame_length else np.pad(y_filt, (0, frame_length - len(y_filt)))
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = padded[i * hop_length : i * hop_length + frame_length]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    t = (np.arange(n_frames) * hop_length + frame_length * 0.5) / sr
    return t, rms


def estimar_bpm_y_beats(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Estima BPM y grilla de beats usando librosa."""
    import librosa

    if len(y) < sr * 2:
        return {
            "bpm": None,
            "bpm_alternativos": [],
            "beats_s": [],
            "cantidad_beats": 0,
            "compases_4_4_est": None,
            "estimacion": True,
            "nota": "Segmento demasiado corto (<2s) para estimar BPM de forma confiable.",
        }
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    bpm = round(_scalar_float(tempo), 2)
    beats_s = [round(float(x), 3) for x in librosa.frames_to_time(beat_frames, sr=sr)]
    alternativos = []
    if bpm > 0:
        if bpm < 95:
            alternativos.append(round(bpm * 2.0, 2))
        elif bpm > 155:
            alternativos.append(round(bpm * 0.5, 2))
        else:
            alternativos.append(round(bpm * 0.5, 2))
            alternativos.append(round(bpm * 2.0, 2))

    return {
        "bpm": bpm if bpm > 0 else None,
        "bpm_alternativos": alternativos,
        "beats_s": beats_s,
        "cantidad_beats": len(beats_s),
        "compases_4_4_est": round(len(beats_s) / 4.0, 2) if beats_s else None,
        "estimacion": True,
        "nota": "BPM y compases estimados (asumiendo 4/4). Verificar posible doble/medio tiempo en cumbia/RKT/reggaetón/cuarteto.",
    }


def estimar_tono(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Estima tonalidad mayor/menor y código Camelot con perfiles Krumhansl-Schmuckler."""
    import librosa

    if len(y) < sr * 1.5 or np.sqrt(np.mean(y * y)) < 1e-4:
        return {
            "tono": None,
            "camelot": None,
            "confianza": 0.0,
            "estimacion": True,
            "nota": "Audio insuficiente o silencioso para estimar tono.",
        }
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    perfil = np.mean(chroma, axis=1)
    if np.std(perfil) < 1e-6:
        return {
            "tono": None,
            "camelot": None,
            "confianza": 0.0,
            "estimacion": True,
            "nota": "Croma plano; no se pudo estimar tono.",
        }

    mejor_corr = -2.0
    segunda_corr = -2.0
    mejor_label = None
    mejor_camelot = None

    for shift in range(12):
        maj_rot = np.roll(_KS_MAJOR, shift)
        min_rot = np.roll(_KS_MINOR, shift)
        c_maj = float(np.corrcoef(perfil, maj_rot)[0, 1])
        c_min = float(np.corrcoef(perfil, min_rot)[0, 1])
        for corr, mode in ((c_maj, "major"), (c_min, "minor")):
            nota = _PITCH_NAMES[shift]
            label = f"{nota} {'maj' if mode == 'major' else 'min'}"
            camelot = _CAMELOT_MAJOR[nota] if mode == "major" else _CAMELOT_MINOR[nota]
            if corr > mejor_corr:
                segunda_corr = mejor_corr
                mejor_corr = corr
                mejor_label = label
                mejor_camelot = camelot
            elif corr > segunda_corr:
                segunda_corr = corr

    margen = max(0.0, mejor_corr - max(segunda_corr, -1.0))
    confianza = float(np.clip(0.5 * max(0.0, mejor_corr) + 0.5 * min(1.0, margen * 4.0), 0.0, 1.0))
    return {
        "tono": mejor_label,
        "camelot": mejor_camelot,
        "correlacion": round(mejor_corr, 3),
        "confianza": round(confianza, 3),
        "estimacion": True,
        "nota": "Tono estimado por perfil cromático Krumhansl-Schmuckler; puede verse afectado por percusión, pitch-shift o efectos.",
    }


def _agrupar_tramos(
    mask: np.ndarray,
    tiempos: np.ndarray,
    min_duracion_s: float,
    offset_s: float = 0.0,
) -> list[tuple[float, float, int, int]]:
    """Convierte una máscara booleana en tramos continuos (ini_s, fin_s, idx_ini, idx_fin)."""
    if len(mask) == 0 or not np.any(mask):
        return []
    dt = float(np.median(np.diff(tiempos))) if len(tiempos) > 1 else 0.023
    tramos: list[tuple[float, float, int, int]] = []
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    for i0, i1 in zip(starts, ends):
        t0 = float(tiempos[i0]) + offset_s
        t1 = float(tiempos[i1]) + dt + offset_s
        if (t1 - t0) >= min_duracion_s:
            tramos.append((t0, t1, int(i0), int(i1)))
    return tramos


def detectar_cortes_bajo(
    t: np.ndarray,
    low_rms: np.ndarray,
    umbral_db: float,
    min_duracion_s: float,
    offset_s: float = 0.0,
) -> tuple[list[dict[str, Any]], float]:
    """Detecta caídas sostenidas de la banda grave (<150 Hz) respecto a la mediana/p75."""
    low_db = np.array([_db(v) for v in low_rms], dtype=np.float64)
    # Usamos percentil 75 como referencia "con bajo presente" para no sesgarnos si el corte es largo.
    ref_db = float(np.percentile(low_db, 75)) if len(low_db) else -80.0
    if ref_db <= -55.0:
        return [], round(ref_db, 2)

    mask = low_db < (ref_db - float(umbral_db))
    tramos = _agrupar_tramos(mask, t, min_duracion_s=min_duracion_s, offset_s=offset_s)
    cortes: list[dict[str, Any]] = []
    for t0, t1, i0, i1 in tramos:
        profundidad = ref_db - float(np.min(low_db[i0 : i1 + 1]))
        media_caida = ref_db - float(np.mean(low_db[i0 : i1 + 1]))
        cortes.append({
            "inicio_s": round(t0, 3),
            "fin_s": round(t1, 3),
            "duracion_s": round(t1 - t0, 3),
            "profundidad_max_db": round(profundidad, 2),
            "profundidad_media_db": round(media_caida, 2),
            "origen": "estimacion_audio",
            "estimacion": True,
            "nota": f"Caída de energía grave respecto a referencia ({ref_db:.1f} dBFS).",
        })
    return cortes, round(ref_db, 2)


def detectar_eventos_estimados(
    y: np.ndarray,
    sr: int,
    t_bands: np.ndarray,
    low_rms: np.ndarray,
    mid_rms: np.ndarray,
    high_rms: np.ndarray,
    cfg: dict[str, Any],
    offset_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Detecta candidatos heurísticos de eventos propios de DJ sets argentinos.

    Todo se marca explícitamente como `estimacion: true`.
    """
    import librosa

    eventos: list[dict[str, Any]] = []
    hop = 512
    n_fft = 2048

    # 1. Pausas / silencios breves ("corte seco" / respiro).
    full_rms = np.sqrt(low_rms**2 + mid_rms**2 + high_rms**2)
    full_db = np.array([_db(v) for v in full_rms], dtype=np.float64)
    umbral_sil = float(cfg.get("umbral_silencio_db", -38.0))
    min_pausa = float(cfg.get("min_duracion_pausa_s", 0.25))
    for t0, t1, _, _ in _agrupar_tramos(full_db < umbral_sil, t_bands, min_pausa, offset_s=offset_s):
        eventos.append({
            "tipo": "pausa_o_corte_seco",
            "inicio_s": round(t0, 3),
            "fin_s": round(t1, 3),
            "duracion_s": round(t1 - t0, 3),
            "origen": "estimacion_audio",
            "estimacion": True,
            "nota": f"Energía total bajo {umbral_sil:.1f} dBFS.",
        })

    if len(y) < sr:
        return eventos

    # 2. Sirenas / cornetas / sweeps (picos tonales agudos o barridos de centroide espectral).
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    t_stft = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(S=S)[0]

    # Energía en banda de sirena/corneta (700–5000 Hz) tonal (baja flatness).
    mask_f = (freqs >= 700.0) & (freqs <= 5000.0)
    band_e = np.sqrt(np.mean(S[mask_f, :] ** 2, axis=0) + 1e-12) if np.any(mask_f) else np.zeros(S.shape[1])
    band_db = np.array([_db(v) for v in band_e], dtype=np.float64)
    med_b = float(np.median(band_db))
    std_b = float(np.std(band_db)) + 1e-6
    mask_tonal_fx = (band_db > max(med_b + 8.0, med_b + 2.0 * std_b)) & (flatness < 0.12)
    for t0, t1, i0, i1 in _agrupar_tramos(mask_tonal_fx, t_stft, min_duracion_s=0.35, offset_s=offset_s):
        c_seg = centroid[i0 : i1 + 1]
        c_delta = float(c_seg[-1] - c_seg[0]) if len(c_seg) >= 2 else 0.0
        subtipo = "sirena_o_corneta_est"
        if abs(c_delta) > 600.0:
            subtipo = "sweep_o_sirena_est"
        eventos.append({
            "tipo": subtipo,
            "inicio_s": round(t0, 3),
            "fin_s": round(t1, 3),
            "duracion_s": round(t1 - t0, 3),
            "centroide_prom_hz": round(float(np.mean(c_seg)), 1),
            "delta_centroide_hz": round(c_delta, 1),
            "origen": "estimacion_audio",
            "estimacion": True,
            "nota": "Candidato tonal agudo (puede ser sirena, corneta, synth lead o riser).",
        })

    # 3. Percusión agregada / bursts de transientes.
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    t_on = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop)
    if len(onset_env) > 10:
        med_on = float(np.median(onset_env))
        p95_on = float(np.percentile(onset_env, 95))
        umbral_on = max(med_on * 2.6, p95_on * 1.05)
        peaks, _ = signal.find_peaks(onset_env, height=umbral_on, distance=max(1, int(0.08 * sr / hop)))
        # Agrupar picos densos (posible redoble / rulo / percusión agregada, más rápido que el pulso base).
        if len(peaks) >= 4:
            peak_times = t_on[peaks]
            grupo = [peak_times[0]]
            for pt in peak_times[1:]:
                if (pt - grupo[-1]) <= 0.30:
                    grupo.append(pt)
                else:
                    if len(grupo) >= 4:
                        eventos.append({
                            "tipo": "percusion_agregada_o_rulo_est",
                            "inicio_s": round(float(grupo[0]) + offset_s, 3),
                            "fin_s": round(float(grupo[-1]) + offset_s, 3),
                            "duracion_s": round(float(grupo[-1] - grupo[0]), 3),
                            "cantidad_golpes": len(grupo),
                            "origen": "estimacion_audio",
                            "estimacion": True,
                            "nota": "Ráfaga densa de transientes (puede ser redoble, rulo o percusión agregada).",
                        })
                    grupo = [pt]
            if len(grupo) >= 4:
                eventos.append({
                    "tipo": "percusion_agregada_o_rulo_est",
                    "inicio_s": round(float(grupo[0]) + offset_s, 3),
                    "fin_s": round(float(grupo[-1]) + offset_s, 3),
                    "duracion_s": round(float(grupo[-1] - grupo[0]), 3),
                    "cantidad_golpes": len(grupo),
                    "origen": "estimacion_audio",
                    "estimacion": True,
                    "nota": "Ráfaga densa de transientes (puede ser redoble, rulo o percusión agregada).",
                })

    # 4. Posible voz del DJ (energía concentrada en banda vocal 300–3400 Hz cuando el bajo está bajo o el centro armónico domina).
    _, vox_rms = _energia_banda_rms(y, sr, 300.0, 3400.0, frame_length=n_fft, hop_length=hop)
    min_len = min(len(vox_rms), len(low_rms), len(full_rms), len(t_bands))
    if min_len > 5:
        vox_ratio = vox_rms[:min_len] / (full_rms[:min_len] + 1e-8)
        low_ratio = low_rms[:min_len] / (full_rms[:min_len] + 1e-8)
        mask_vox = (
            (vox_ratio > 0.62)
            & (low_ratio < 0.38)
            & (full_db[:min_len] > umbral_sil + 6.0)
        )
        for t0, t1, i0, i1 in _agrupar_tramos(mask_vox, t_bands[:min_len], min_duracion_s=0.45, offset_s=offset_s):
            eventos.append({
                "tipo": "posible_voz_dj_est",
                "inicio_s": round(t0, 3),
                "fin_s": round(t1, 3),
                "duracion_s": round(t1 - t0, 3),
                "proporcion_banda_vocal": round(float(np.mean(vox_ratio[i0 : i1 + 1])), 3),
                "origen": "estimacion_audio",
                "estimacion": True,
                "nota": "Candidato heurístico de voz (o vocal del tema/acapella); requiere confirmación escuchando.",
            })

    eventos.sort(key=lambda e: (e.get("inicio_s", 0.0), e.get("tipo", "")))
    return eventos


def estimar_momento_musical(
    cortes_bajo: list[dict[str, Any]],
    eventos: list[dict[str, Any]],
    low_rms: np.ndarray,
    full_rms: np.ndarray,
    duracion_s: float,
) -> dict[str, Any]:
    """Clasificación heurística del tipo de momento musical en la ventana."""
    if len(full_rms) == 0:
        return {"etiqueta": "indeterminado", "estimacion": True, "nota": "Sin energía medida."}
    n = len(full_rms)
    mitad = max(1, n // 2)
    e_ini = float(np.mean(full_rms[:mitad]))
    e_fin = float(np.mean(full_rms[mitad:]))
    low_ratio = float(np.mean(low_rms)) / (float(np.mean(full_rms)) + 1e-8)

    tiene_corte_bajo = len(cortes_bajo) > 0
    tiene_pausa = any(e["tipo"] == "pausa_o_corte_seco" for e in eventos)
    tiene_fx = any("sirena" in e["tipo"] or "sweep" in e["tipo"] for e in eventos)

    if tiene_pausa and tiene_corte_bajo:
        etiqueta = "corte_seco_o_drop"
    elif tiene_corte_bajo and e_fin > e_ini * 1.15:
        etiqueta = "build_up_a_drop"
    elif tiene_corte_bajo:
        etiqueta = "breakdown_o_corte_de_bajo"
    elif low_ratio < 0.35 and tiene_fx:
        etiqueta = "puente_con_efectos_o_voz"
    elif e_fin > e_ini * 1.25:
        etiqueta = "subida_de_energia"
    elif e_ini > e_fin * 1.25:
        etiqueta = "bajada_o_outro"
    elif duracion_s <= 20.0:
        etiqueta = "transicion_corta_o_groove"
    else:
        etiqueta = "groove_sostenido"

    return {
        "etiqueta": etiqueta,
        "relacion_energia_fin_vs_inicio": round(e_fin / (e_ini + 1e-8), 3),
        "proporcion_bajo_media": round(low_ratio, 3),
        "estimacion": True,
        "nota": "Etiqueta heurística basada en energía, proporción grave y eventos detectados.",
    }


def escanear_set_completo(
    y: np.ndarray,
    sr: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Escaneo liviano de un set completo en .mp3/.wav para ubicar energía, BPM y posibles transiciones."""
    import librosa

    duracion_s = len(y) / float(sr)
    paso_s = float(cfg.get("paso_escaneo_completo_s", 15.0))
    max_cand = int(cfg.get("max_candidatos_transicion", 8))

    b_low = cfg.get("banda_bajo_hz", [20, 150])
    hop_fast = 2048
    n_fft_fast = 4096
    t_b, low_rms = _energia_banda_rms(y, sr, b_low[0], b_low[1], frame_length=n_fft_fast, hop_length=hop_fast)
    n_frames = len(t_b)
    padded = y if len(y) >= n_fft_fast else np.pad(y, (0, n_fft_fast - len(y)))
    full_rms = np.array([
        float(np.sqrt(np.mean(padded[i * hop_fast : i * hop_fast + n_fft_fast] ** 2) + 1e-12))
        for i in range(n_frames)
    ], dtype=np.float32)

    # Tramos cada paso_s segundos.
    tramos: list[dict[str, Any]] = []
    t_cur = 0.0
    while t_cur < duracion_s:
        t_fin = min(duracion_s, t_cur + paso_s)
        i0 = int(t_cur * sr)
        i1 = int(t_fin * sr)
        seg = y[i0:i1]
        if len(seg) < sr:
            break
        rms_seg = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        # Estimar BPM solo en tramos de al menos 12s para mantener buena velocidad.
        bpm_seg = None
        if len(seg) >= sr * 12:
            oenv = librosa.onset.onset_strength(y=seg, sr=sr, hop_length=1024)
            tempo_seg, _ = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=1024)
            bpm_seg = round(_scalar_float(tempo_seg), 1)
        tramos.append({
            "inicio_s": round(t_cur, 1),
            "fin_s": round(t_fin, 1),
            "inicio_fmt": fmt_tiempo(t_cur),
            "rms_db": round(_db(rms_seg), 2),
            "bpm_est": bpm_seg,
            "estimacion": True,
        })
        t_cur += paso_s

    # Candidatos de transición: saltos locales de energía grave o energía total entre ventanas de 4s.
    win_f = max(1, int(4.0 * sr / hop_fast))
    candidatos: list[dict[str, Any]] = []
    if len(full_rms) > 2 * win_f:
        score = np.zeros(len(full_rms), dtype=np.float64)
        low_db = np.array([_db(v) for v in low_rms], dtype=np.float64)
        full_db = np.array([_db(v) for v in full_rms], dtype=np.float64)
        for i in range(win_f, len(full_rms) - win_f):
            dl = abs(float(np.mean(low_db[i : i + win_f]) - np.mean(low_db[i - win_f : i])))
            df = abs(float(np.mean(full_db[i : i + win_f]) - np.mean(full_db[i - win_f : i])))
            score[i] = 0.65 * dl + 0.35 * df
        min_dist = max(1, int(15.0 * sr / hop_fast))
        peaks, props = signal.find_peaks(score, distance=min_dist, prominence=2.5)
        orden = np.argsort(score[peaks])[::-1][:max_cand]
        for idx in orden:
            p = int(peaks[idx])
            t_p = float(t_b[p])
            candidatos.append({
                "segundo_s": round(t_p, 2),
                "tiempo_fmt": fmt_tiempo(t_p),
                "score_cambio": round(float(score[p]), 2),
                "origen": "estimacion_audio",
                "estimacion": True,
                "nota": "Cambio brusco de graves/energía (posible transición o drop).",
            })
        candidatos.sort(key=lambda c: c["segundo_s"])

    bpms_validos = [t["bpm_est"] for t in tramos if t["bpm_est"] and t["bpm_est"] > 0]
    return {
        "es_set_completo": True,
        "duracion_s": round(duracion_s, 3),
        "duracion_fmt": fmt_tiempo(duracion_s),
        "bpm_mediana_est": round(float(np.median(bpms_validos)), 1) if bpms_validos else None,
        "bpm_min_est": round(float(min(bpms_validos)), 1) if bpms_validos else None,
        "bpm_max_est": round(float(max(bpms_validos)), 1) if bpms_validos else None,
        "tramos": tramos,
        "candidatos_transicion": candidatos,
        "estimacion": True,
        "nota": "Escaneo global estimado de set completo; usar info.txt para confirmar qué minutos importan.",
    }


def seleccionar_ventana_transicion(
    duracion_total_s: float,
    info: dict[str, Any],
    escaneo_completo: dict[str, Any] | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Determina la ventana [inicio_s, fin_s] a analizar en detalle."""
    margen = float(cfg.get("margen_ventana_s", 8.0))
    umbral_largo = float(cfg.get("umbral_set_completo_s", 120.0))

    if cfg.get("ventana_desde_info_txt", True) and info.get("transiciones_s"):
        tr = info["transiciones_s"][0]
        if tr.get("fin_s") is not None:
            ini = max(0.0, float(tr["inicio_s"]) - margen)
            fin = min(duracion_total_s, float(tr["fin_s"]) + margen)
            return {
                "inicio_s": round(ini, 3),
                "fin_s": round(fin, 3),
                "transicion_core_inicio_s": round(float(tr["inicio_s"]), 3),
                "transicion_core_fin_s": round(float(tr["fin_s"]), 3),
                "origen": "info.txt",
                "estimacion": bool(tr.get("estimacion", False)),
                "nota": "Ventana tomada de info.txt con margen agregado.",
            }
        centro = float(tr["inicio_s"])
        ini = max(0.0, centro - 16.0)
        fin = min(duracion_total_s, centro + 16.0)
        return {
            "inicio_s": round(ini, 3),
            "fin_s": round(fin, 3),
            "transicion_core_inicio_s": round(max(0.0, centro - 8.0), 3),
            "transicion_core_fin_s": round(min(duracion_total_s, centro + 8.0), 3),
            "origen": "info.txt",
            "estimacion": True,
            "nota": "info.txt dio un solo minuto; se tomó ventana de ±16 s alrededor.",
        }

    if duracion_total_s <= umbral_largo:
        return {
            "inicio_s": 0.0,
            "fin_s": round(duracion_total_s, 3),
            "transicion_core_inicio_s": 0.0,
            "transicion_core_fin_s": round(duracion_total_s, 3),
            "origen": "archivo_completo",
            "estimacion": False,
            "nota": "El clip es corto; se analizó completo.",
        }

    if escaneo_completo and escaneo_completo.get("candidatos_transicion"):
        mejor = max(escaneo_completo["candidatos_transicion"], key=lambda c: c["score_cambio"])
        centro = float(mejor["segundo_s"])
        ini = max(0.0, centro - 20.0)
        fin = min(duracion_total_s, centro + 20.0)
        return {
            "inicio_s": round(ini, 3),
            "fin_s": round(fin, 3),
            "transicion_core_inicio_s": round(max(0.0, centro - 8.0), 3),
            "transicion_core_fin_s": round(min(duracion_total_s, centro + 8.0), 3),
            "origen": "estimacion_audio",
            "estimacion": True,
            "nota": "No había timestamps en info.txt; se eligió el candidato con mayor cambio de graves/energía.",
        }

    centro = duracion_total_s * 0.5
    ini = max(0.0, centro - 20.0)
    fin = min(duracion_total_s, centro + 20.0)
    return {
        "inicio_s": round(ini, 3),
        "fin_s": round(fin, 3),
        "transicion_core_inicio_s": round(ini, 3),
        "transicion_core_fin_s": round(fin, 3),
        "origen": "estimacion_audio",
        "estimacion": True,
        "nota": "Sin timestamps ni candidatos claros; se analizó una ventana central.",
    }


def analizar_ventana(
    y_full: np.ndarray,
    sr: int,
    ventana: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Extrae la ficha técnica completa de la ventana de transición."""
    ini_s = float(ventana["inicio_s"])
    fin_s = float(ventana["fin_s"])
    i0 = max(0, int(ini_s * sr))
    i1 = min(len(y_full), int(fin_s * sr))
    y = y_full[i0:i1]
    dur_s = len(y) / float(sr)

    rms_total = float(np.sqrt(np.mean(y * y) + 1e-12)) if len(y) else 0.0
    pico_total = float(np.max(np.abs(y))) if len(y) else 0.0

    b_low = cfg.get("banda_bajo_hz", [20, 150])
    b_mid = cfg.get("banda_medios_hz", [150, 2500])
    b_high = cfg.get("banda_agudos_hz", [2500, 10000])

    t_b, low_rms = _energia_banda_rms(y, sr, b_low[0], b_low[1])
    _, mid_rms = _energia_banda_rms(y, sr, b_mid[0], b_mid[1])
    _, high_rms = _energia_banda_rms(y, sr, b_high[0], b_high[1])
    full_rms = np.sqrt(low_rms**2 + mid_rms**2 + high_rms**2)

    # BPM global y por mitades (lado A vs lado B).
    mitad = len(y) // 2
    bpm_global = estimar_bpm_y_beats(y, sr)
    bpm_lado_a = estimar_bpm_y_beats(y[:mitad], sr) if mitad >= sr * 2 else None
    bpm_lado_b = estimar_bpm_y_beats(y[mitad:], sr) if (len(y) - mitad) >= sr * 2 else None

    # Tono global y por mitades.
    tono_global = estimar_tono(y, sr)
    tono_a = estimar_tono(y[:mitad], sr) if mitad >= sr * 1.5 else None
    tono_b = estimar_tono(y[mitad:], sr) if (len(y) - mitad) >= sr * 1.5 else None

    # Cortes de bajo.
    cortes_bajo, ref_low_db = detectar_cortes_bajo(
        t_b, low_rms,
        umbral_db=float(cfg.get("umbral_corte_bajo_db", 6.0)),
        min_duracion_s=float(cfg.get("min_duracion_corte_bajo_s", 0.4)),
        offset_s=ini_s,
    )

    # Eventos estimados (voz, sirenas, cornetas, percusión agregada, pausas).
    eventos_est: list[dict[str, Any]] = []
    if cfg.get("detectar_eventos_estimados", True):
        eventos_est = detectar_eventos_estimados(
            y, sr, t_b, low_rms, mid_rms, high_rms, cfg, offset_s=ini_s
        )

    momento = estimar_momento_musical(cortes_bajo, eventos_est, low_rms, full_rms, dur_s)

    ficha_ventana = {
        "segundos": {
            "inicio_s": round(ini_s, 3),
            "fin_s": round(fin_s, 3),
            "duracion_s": round(dur_s, 3),
            "inicio_fmt": fmt_tiempo(ini_s),
            "fin_fmt": fmt_tiempo(fin_s),
            "origen": ventana["origen"],
            "estimacion": ventana["estimacion"],
        },
        "niveles": {
            "rms_dbfs": round(_db(rms_total), 2),
            "pico_dbfs": round(_db(pico_total), 2),
            "bajo_referencia_p75_dbfs": ref_low_db,
            "estimacion": False,
        },
        "momento_musical": momento,
        "bpm": {
            "global": bpm_global,
            "lado_a": bpm_lado_a,
            "lado_b": bpm_lado_b,
        },
        "tono": {
            "global": tono_global,
            "lado_a": tono_a,
            "lado_b": tono_b,
        },
        "compases": {
            "compases_4_4_est": bpm_global.get("compases_4_4_est"),
            "cantidad_beats_est": bpm_global.get("cantidad_beats"),
            "estimacion": True,
            "nota": "Calculado como beats / 4 (asumiendo compás 4/4).",
        },
        "cortes_de_bajo": cortes_bajo,
        "eventos_estimados": eventos_est,
    }

    series = {
        "t_rel": t_b,
        "t_abs": t_b + ini_s,
        "y": y,
        "sr": np.array([sr]),
        "low_db": np.array([_db(v) for v in low_rms], dtype=np.float32),
        "mid_db": np.array([_db(v) for v in mid_rms], dtype=np.float32),
        "high_db": np.array([_db(v) for v in high_rms], dtype=np.float32),
    }
    return ficha_ventana, series


# ---------------------------------------------------------------------------
# Ejecución de reconstrucción (solo cuando existen a y b)
# ---------------------------------------------------------------------------

def _aplicar_highpass_en_rango(
    audio: np.ndarray,
    sr: int,
    inicio_s: float,
    fin_s: float,
    freq_hz: float,
    orden: int = 4,
    fade_s: float = 0.015,
) -> np.ndarray:
    """Aplica corte de bajo suave (high-pass Butterworth) en [inicio_s, fin_s]."""
    out = audio.copy()
    n = out.shape[1]
    i0 = max(0, int(inicio_s * sr))
    i1 = min(n, int(fin_s * sr))
    if i1 - i0 < 64:
        return out
    nyq = 0.5 * sr
    wn = min(0.95, max(20.0, freq_hz) / nyq)
    sos = signal.butter(orden, wn, btype="highpass", output="sos")
    # Filtramos el clip entero para evitar transitorios de borde en i0/i1 y mezclamos con rampa.
    hp = np.stack(
        [signal.sosfiltfilt(sos, out[c].astype(np.float64)).astype(np.float32) for c in range(out.shape[0])],
        axis=0,
    )
    mask = np.zeros(n, dtype=np.float32)
    mask[i0:i1] = 1.0
    fade_n = min(int(fade_s * sr), max(1, (i1 - i0) // 4))
    if fade_n > 1:
        rampa = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        mask[i0 : i0 + fade_n] = rampa
        mask[i1 - fade_n : i1] = rampa[::-1]
    out = out * (1.0 - mask[None, :]) + hp * mask[None, :]
    return out


def _estirar_tempo_stereo(audio: np.ndarray, rate: float) -> np.ndarray:
    import librosa

    if abs(rate - 1.0) < 0.005:
        return audio
    chans = [
        librosa.effects.time_stretch(y=audio[c].astype(np.float32), rate=float(rate))
        for c in range(audio.shape[0])
    ]
    min_len = min(len(c) for c in chans)
    return np.stack([c[:min_len] for c in chans], axis=0).astype(np.float32)


def _ratio_tempo_seguro(bpm_src: float | None, bpm_dst: float | None) -> tuple[float, str | None]:
    """Calcula rate = bpm_dst / bpm_src contemplando doble/medio tiempo."""
    if not bpm_src or not bpm_dst or bpm_src <= 0 or bpm_dst <= 0:
        return 1.0, "Sin BPM confiable para ajustar tempo."
    candidatos = [
        (bpm_dst / bpm_src, "directo"),
        (bpm_dst / (bpm_src * 2.0), "doble_tiempo"),
        ((bpm_dst * 2.0) / bpm_src, "medio_tiempo"),
    ]
    # Elegimos el ratio más cercano a 1.0 dentro de [0.75, 1.35].
    validos = [(r, modo) for r, modo in candidatos if 0.75 <= r <= 1.35]
    if not validos:
        return 1.0, f"Diferencia de tempo muy grande ({bpm_src} -> {bpm_dst} BPM); no se estiró."
    mejor_r, modo = min(validos, key=lambda x: abs(math.log(x[0])))
    if modo != "directo":
        return float(mejor_r), f"Ajustado considerando {modo} ({bpm_src:.2f} -> {bpm_dst:.2f} BPM, estimación)."
    return float(mejor_r), None


def _estimar_offset_por_envolvente(
    y_mix_win: np.ndarray,
    y_track: np.ndarray,
    sr_mix: int,
    sr_track: int,
) -> tuple[float | None, float]:
    """Estima en qué segundo de `y_track` arranca el tramo que mejor correlaciona con `y_mix_win`."""
    import librosa

    if sr_track != sr_mix:
        y_track = librosa.resample(y_track, orig_sr=sr_track, target_sr=sr_mix)
    hop = 512
    env_m = librosa.onset.onset_strength(y=y_mix_win, sr=sr_mix, hop_length=hop)
    env_t = librosa.onset.onset_strength(y=y_track, sr=sr_mix, hop_length=hop)
    if len(env_m) < 10 or len(env_t) < 10:
        return None, 0.0
    env_m = (env_m - np.mean(env_m)) / (np.std(env_m) + 1e-8)
    env_t = (env_t - np.mean(env_t)) / (np.std(env_t) + 1e-8)

    # Usar segmento de mezcla representativo (hasta 12s).
    max_seg = min(len(env_m), int(12.0 * sr_mix / hop))
    seg_m = env_m[:max_seg]
    if len(env_t) < len(seg_m):
        return 0.0, 0.0
    corr = signal.correlate(env_t, seg_m, mode="valid") / float(len(seg_m))
    best_i = int(np.argmax(corr))
    best_score = float(corr[best_i])
    return float(best_i * hop / sr_mix), round(best_score, 3)


def ejecutar_reconstruccion(
    ruta_mix: Path,
    ruta_a: Path,
    ruta_b: Path,
    carpeta_efectos: Path,
    ficha_ventana: dict[str, Any],
    rec_cfg: dict[str, Any],
    salidas_dir: Path,
    receta_id: str,
) -> dict[str, Any]:
    """Ejecuta la receta de reconstrucción usando a, b y efectos indicados."""
    sr_out = int(rec_cfg.get("sample_rate_salida", 44100))
    exportar_mp3 = bool(rec_cfg.get("exportar_mp3", True))
    bitrate = str(rec_cfg.get("bitrate_mp3", "192k"))

    ini_win = float(ficha_ventana["segundos"]["inicio_s"])
    fin_win = float(ficha_ventana["segundos"]["fin_s"])
    dur_win = max(1.0, fin_win - ini_win)

    ref_mix, _, meta_mix = cargar_audio(
        ruta_mix, sr_objetivo=sr_out, mono=False,
        inicio_s=ini_win, duracion_s=dur_win,
    )
    a_stereo, _, meta_a = cargar_audio(ruta_a, sr_objetivo=sr_out, mono=False)
    b_stereo, _, meta_b = cargar_audio(ruta_b, sr_objetivo=sr_out, mono=False)

    notas: list[str] = []

    # 1. Tempo.
    bpm_obj = rec_cfg.get("bpm_objetivo")
    if bpm_obj is None and rec_cfg.get("ajustar_tempo_a_mix", True):
        bpm_obj = ficha_ventana["bpm"]["global"].get("bpm")

    a_mono_an = np.mean(a_stereo, axis=0)
    b_mono_an = np.mean(b_stereo, axis=0)
    sr_an = 22050
    a_22 = signal.resample_poly(a_mono_an, 1, 2) if sr_out == 44100 else a_mono_an
    b_22 = signal.resample_poly(b_mono_an, 1, 2) if sr_out == 44100 else b_mono_an
    sr_eff = sr_an if sr_out == 44100 else sr_out

    bpm_a_info = estimar_bpm_y_beats(a_22, sr_eff)
    bpm_b_info = estimar_bpm_y_beats(b_22, sr_eff)
    rate_a, nota_a = _ratio_tempo_seguro(bpm_a_info.get("bpm"), bpm_obj) if rec_cfg.get("ajustar_tempo_a_mix", True) or rec_cfg.get("bpm_objetivo") else (1.0, None)
    rate_b, nota_b = _ratio_tempo_seguro(bpm_b_info.get("bpm"), bpm_obj) if rec_cfg.get("ajustar_tempo_a_mix", True) or rec_cfg.get("bpm_objetivo") else (1.0, None)
    if nota_a:
        notas.append(f"Tema A: {nota_a}")
    if nota_b:
        notas.append(f"Tema B: {nota_b}")

    a_proc = _estirar_tempo_stereo(a_stereo, rate_a)
    b_proc = _estirar_tempo_stereo(b_stereo, rate_b)

    # 2. Alineación temporal de a y b dentro de la ventana objetivo.
    ini_a_s = rec_cfg.get("inicio_a_s")
    ini_b_s = rec_cfg.get("inicio_b_s")
    corr_a = None
    corr_b = None
    alineacion_es_estimacion = False

    if ini_a_s is None:
        if rec_cfg.get("auto_alinear_con_mix", True):
            mix_22_ini = np.mean(ref_mix[:, : min(ref_mix.shape[1], int(12 * sr_out))], axis=0)
            mix_22_ini = signal.resample_poly(mix_22_ini, 1, 2) if sr_out == 44100 else mix_22_ini
            a_p_22 = signal.resample_poly(np.mean(a_proc, axis=0), 1, 2) if sr_out == 44100 else np.mean(a_proc, axis=0)
            off_a, corr_a = _estimar_offset_por_envolvente(mix_22_ini, a_p_22, sr_eff, sr_eff)
            if off_a is not None and corr_a >= 0.25:
                ini_a_s = off_a
                alineacion_es_estimacion = True
                notas.append(f"Inicio de A alineado por correlación con mix (offset={off_a:.2f}s, corr={corr_a:.3f}, estimación).")
            else:
                ini_a_s = max(0.0, (a_proc.shape[1] / sr_out) - dur_win)
                alineacion_es_estimacion = True
                notas.append(f"Correlación baja en A (corr={corr_a}); se tomó el tramo final de A (estimación).")
        else:
            ini_a_s = 0.0
            alineacion_es_estimacion = True

    if ini_b_s is None:
        if rec_cfg.get("auto_alinear_con_mix", True):
            half_m = ref_mix.shape[1] // 2
            mix_22_fin = np.mean(ref_mix[:, half_m:], axis=0)
            mix_22_fin = signal.resample_poly(mix_22_fin, 1, 2) if sr_out == 44100 else mix_22_fin
            b_p_22 = signal.resample_poly(np.mean(b_proc, axis=0), 1, 2) if sr_out == 44100 else np.mean(b_proc, axis=0)
            off_b, corr_b = _estimar_offset_por_envolvente(mix_22_fin, b_p_22, sr_eff, sr_eff)
            if off_b is not None and corr_b >= 0.25:
                ini_b_s = max(0.0, off_b - (dur_win * 0.5))
                alineacion_es_estimacion = True
                notas.append(f"Inicio de B alineado por correlación con mix (offset={ini_b_s:.2f}s, corr={corr_b:.3f}, estimación).")
            else:
                ini_b_s = 0.0
                alineacion_es_estimacion = True
                notas.append(f"Correlación baja en B (corr={corr_b}); se tomó el comienzo de B (estimación).")
        else:
            ini_b_s = 0.0
            alineacion_es_estimacion = True

    # Recortar o rellenar a `dur_win` (misma duración que el recorte de referencia).
    n_target = ref_mix.shape[1]

    def _recortar_a_target(arr: np.ndarray, start_s: float) -> np.ndarray:
        s0 = max(0, int(float(start_s) * sr_out))
        seg = arr[:, s0 : s0 + n_target]
        if seg.shape[1] < n_target:
            seg = np.pad(seg, ((0, 0), (0, n_target - seg.shape[1])))
        return seg.astype(np.float32)

    seg_a = _recortar_a_target(a_proc, float(ini_a_s))
    seg_b = _recortar_a_target(b_proc, float(ini_b_s))

    # 3. Corte de bajo medido (o especificado) en los mismos segundos relativos.
    cortes_aplicados: list[dict[str, Any]] = []
    if rec_cfg.get("aplicar_corte_bajo_medido", True):
        freq_hp = float(rec_cfg.get("frecuencia_corte_bajo_hz", 160.0))
        orden_hp = int(rec_cfg.get("orden_filtro_bajo", 4))
        en_donde = str(rec_cfg.get("aplicar_corte_bajo_en", "a")).lower()
        for corte in ficha_ventana.get("cortes_de_bajo", []):
            rel_ini = max(0.0, float(corte["inicio_s"]) - ini_win)
            rel_fin = min(dur_win, float(corte["fin_s"]) - ini_win)
            if rel_fin - rel_ini < 0.1:
                continue
            if en_donde == "a":
                seg_a = _aplicar_highpass_en_rango(seg_a, sr_out, rel_ini, rel_fin, freq_hp, orden_hp)
            elif en_donde == "b":
                seg_b = _aplicar_highpass_en_rango(seg_b, sr_out, rel_ini, rel_fin, freq_hp, orden_hp)
            else:
                seg_a = _aplicar_highpass_en_rango(seg_a, sr_out, rel_ini, rel_fin, freq_hp, orden_hp)
                seg_b = _aplicar_highpass_en_rango(seg_b, sr_out, rel_ini, rel_fin, freq_hp, orden_hp)
            cortes_aplicados.append({
                "inicio_rel_s": round(rel_ini, 3),
                "fin_rel_s": round(rel_fin, 3),
                "frecuencia_hz": freq_hp,
                "aplicado_en": en_donde,
                "estimacion": True,
            })

    # 4. Curva de transición (crossfade o corte seco según ronda.json).
    curva = str(rec_cfg.get("curva_crossfade", "equal_power")).lower()
    t_trans_ini = rec_cfg.get("inicio_transicion_en_mezcla_s")
    t_trans_dur = rec_cfg.get("duracion_transicion_s")
    if t_trans_ini is None:
        t_trans_ini = dur_win * 0.35
    if t_trans_dur is None:
        t_trans_dur = dur_win * 0.30
    k0 = max(0, min(n_target - 1, int(float(t_trans_ini) * sr_out)))
    k1 = max(k0 + 1, min(n_target, int((float(t_trans_ini) + float(t_trans_dur)) * sr_out)))

    gain_a = np.ones(n_target, dtype=np.float32)
    gain_b = np.zeros(n_target, dtype=np.float32)
    if curva == "corte_seco":
        mid_k = (k0 + k1) // 2
        gain_a[mid_k:] = 0.0
        gain_b[mid_k:] = 1.0
    elif curva == "lineal":
        x = np.linspace(0.0, 1.0, k1 - k0, dtype=np.float32)
        gain_a[k0:k1] = 1.0 - x
        gain_a[k1:] = 0.0
        gain_b[k0:k1] = x
        gain_b[k1:] = 1.0
    else:  # equal_power
        x = np.linspace(0.0, 0.5 * math.pi, k1 - k0, dtype=np.float32)
        gain_a[k0:k1] = np.cos(x)
        gain_a[k1:] = 0.0
        gain_b[k0:k1] = np.sin(x)
        gain_b[k1:] = 1.0

    mezcla = seg_a * gain_a[None, :] + seg_b * gain_b[None, :]

    # 5. Efectos explícitamente configurados en ronda.json (NO se inventan).
    efectos_aplicados: list[dict[str, Any]] = []
    for fx in rec_cfg.get("efectos", []):
        nombre_fx = str(fx.get("archivo", "")).strip()
        if not nombre_fx:
            continue
        ruta_fx = buscar_audio(carpeta_efectos, nombre_fx)
        if ruta_fx is None:
            notas.append(f"Efecto no encontrado en efectos/: {nombre_fx}")
            continue
        fx_stereo, _, _ = cargar_audio(ruta_fx, sr_objetivo=sr_out, mono=False)
        dur_max = fx.get("duracion_max_s")
        if dur_max is not None:
            fx_stereo = fx_stereo[:, : int(float(dur_max) * sr_out)]
        gan_db = float(fx.get("ganancia_db", 0.0))
        gan_lin = 10.0 ** (gan_db / 20.0)
        pan = float(np.clip(fx.get("pan", 0.0), -1.0, 1.0))
        l_gain = math.cos((pan + 1.0) * 0.25 * math.pi)
        r_gain = math.sin((pan + 1.0) * 0.25 * math.pi)
        fx_stereo[0] *= gan_lin * l_gain
        fx_stereo[1] *= gan_lin * r_gain

        pos_s = float(fx.get("en_segundo", 0.0))
        p0 = max(0, int(pos_s * sr_out))
        if p0 < n_target:
            take = min(fx_stereo.shape[1], n_target - p0)
            mezcla[:, p0 : p0 + take] += fx_stereo[:, :take]
            efectos_aplicados.append({
                "archivo": ruta_fx.name,
                "en_segundo_s": round(pos_s, 3),
                "ganancia_db": gan_db,
                "pan": pan,
            })

    # 6. Normalización de pico segura.
    target_db = float(rec_cfg.get("normalizar_pico_db", -1.0))
    pico_antes = float(np.max(np.abs(mezcla))) if mezcla.size else 0.0
    if pico_antes > 1e-6:
        target_lin = 10.0 ** (target_db / 20.0)
        mezcla = mezcla * (target_lin / pico_antes)
    pico_despues = float(np.max(np.abs(mezcla))) if mezcla.size else 0.0

    # Exportar reconstrucción y recorte de referencia.
    out_rec = guardar_audio(
        mezcla, sr_out, salidas_dir / f"reconstruccion_{receta_id}",
        exportar_mp3=exportar_mp3, bitrate_mp3=bitrate,
    )
    ref_norm = ref_mix.copy()
    p_ref = float(np.max(np.abs(ref_norm))) if ref_norm.size else 0.0
    if p_ref > 1e-6:
        ref_norm = ref_norm * ((10.0 ** (target_db / 20.0)) / p_ref)
    out_ref = guardar_audio(
        ref_norm, sr_out, salidas_dir / f"referencia_mix_{receta_id}",
        exportar_mp3=exportar_mp3, bitrate_mp3=bitrate,
    )

    return {
        "realizada": True,
        "modo": "reconstruccion_y_comparacion",
        "archivos_entrada": {
            "mix": meta_mix,
            "a": meta_a,
            "b": meta_b,
        },
        "bpm_a_est": bpm_a_info.get("bpm"),
        "bpm_b_est": bpm_b_info.get("bpm"),
        "bpm_objetivo": bpm_obj,
        "rate_stretch_a": round(rate_a, 4),
        "rate_stretch_b": round(rate_b, 4),
        "inicio_a_s": round(float(ini_a_s), 3),
        "inicio_b_s": round(float(ini_b_s), 3),
        "correlacion_alineacion_a": corr_a,
        "correlacion_alineacion_b": corr_b,
        "alineacion_estimacion": alineacion_es_estimacion,
        "curva_crossfade": curva,
        "transicion_rel_inicio_s": round(float(t_trans_ini), 3),
        "transicion_rel_duracion_s": round(float(t_trans_dur), 3),
        "cortes_bajo_aplicados": cortes_aplicados,
        "efectos_aplicados": efectos_aplicados,
        "pico_antes_dbfs": round(_db(pico_antes), 2),
        "pico_despues_dbfs": round(_db(pico_despues), 2),
        "salidas_reconstruccion": out_rec,
        "salidas_referencia": out_ref,
        "notas": notas,
        "estimacion": True,
    }


# ---------------------------------------------------------------------------
# Gráfico de diagnóstico
# ---------------------------------------------------------------------------

def generar_grafico_ficha(
    series: dict[str, np.ndarray],
    ficha_ventana: dict[str, Any],
    ruta_png: Path,
    titulo: str,
) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    t_abs = series["t_abs"]
    y = series["y"]
    sr = int(series["sr"][0])
    ini_s = float(ficha_ventana["segundos"]["inicio_s"])
    t_wave = np.linspace(ini_s, ini_s + len(y) / float(sr), len(y))
    step = max(1, len(y) // 12000)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t_wave[::step], y[::step], color="#2a6fdb", linewidth=0.5, alpha=0.85)
    axes[0].set_title(titulo)
    axes[0].set_ylabel("Amplitud")
    axes[0].grid(alpha=0.25)

    for c in ficha_ventana.get("cortes_de_bajo", []):
        axes[0].axvspan(c["inicio_s"], c["fin_s"], color="#e74c3c", alpha=0.18, label="Corte de bajo (est.)")
        axes[1].axvspan(c["inicio_s"], c["fin_s"], color="#e74c3c", alpha=0.18)

    colores_ev = {
        "posible_voz_dj_est": "#f39c12",
        "sirena_o_corneta_est": "#9b59b6",
        "sweep_o_sirena_est": "#8e44ad",
        "percusion_agregada_o_rulo_est": "#16a085",
        "pausa_o_corte_seco": "#34495e",
    }
    vistos = set()
    for ev in ficha_ventana.get("eventos_estimados", []):
        col = colores_ev.get(ev["tipo"], "#7f8c8d")
        lbl = ev["tipo"] if ev["tipo"] not in vistos else None
        vistos.add(ev["tipo"])
        axes[0].axvline(ev["inicio_s"], color=col, linestyle="--", linewidth=0.9, alpha=0.75, label=lbl)

    axes[1].plot(t_abs, series["low_db"], label="Bajo (20-150 Hz)", color="#e74c3c", linewidth=1.2)
    axes[1].plot(t_abs, series["mid_db"], label="Medios (150-2500 Hz)", color="#2ecc71", linewidth=1.0, alpha=0.85)
    axes[1].plot(t_abs, series["high_db"], label="Agudos (2.5-10 kHz)", color="#3498db", linewidth=0.9, alpha=0.75)
    axes[1].set_ylabel("Energía (dBFS)")
    axes[1].set_xlabel("Tiempo en el mix (segundos)")
    axes[1].grid(alpha=0.25)

    handles0, labels0 = axes[0].get_legend_handles_labels()
    if handles0:
        uniq = dict(zip(labels0, handles0))
        axes[0].legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=8)
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(ruta_png), dpi=130)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Inventario (solo listar, sin analizar ni aprender otros casos en Fase 1)
# ---------------------------------------------------------------------------

def inventariar_casos(drive_root: Path, formatos: tuple[str, ...]) -> list[dict[str, Any]]:
    carpeta_casos = drive_root / "casos"
    if not carpeta_casos.exists():
        return []
    items: list[dict[str, Any]] = []
    for sub in sorted(carpeta_casos.iterdir()):
        if not sub.is_dir():
            continue
        f_mix = buscar_audio(sub, "mix", formatos)
        f_a = buscar_audio(sub, "a", formatos)
        f_b = buscar_audio(sub, "b", formatos)
        f_info = sub / "info.txt"
        extras = [
            f.name for f in listar_audios(sub, formatos)
            if f not in {f_mix, f_a, f_b}
        ]
        dur_mix = obtener_duracion_rapida(f_mix) if f_mix else None
        items.append({
            "caso": sub.name,
            "mix": f_mix.name if f_mix else None,
            "duracion_mix_s": round(dur_mix, 1) if dur_mix is not None else None,
            "duracion_mix_fmt": fmt_tiempo(dur_mix) if dur_mix is not None else None,
            "info_txt": f_info.exists(),
            "a": f_a.name if f_a else None,
            "b": f_b.name if f_b else None,
            "otros_audios": extras,
        })
    return items


# ---------------------------------------------------------------------------
# Resumen legible para pegar en chat
# ---------------------------------------------------------------------------

def construir_resumen_texto(reporte: dict[str, Any]) -> str:
    lineas: list[str] = []
    lineas.append(f"RONDA: {reporte['ronda_id']} | FASE: {reporte['fase']}")
    lineas.append("=" * 60)

    for res in reporte.get("resultados", []):
        lineas.append(f"\nCASO: {res['id']} | ESTADO: {res['estado']}")
        if res.get("error"):
            lineas.append(f"  ERROR: {res['error']}")
            continue

        arch = res["archivos"]
        mix_info = arch.get("mix")
        if isinstance(mix_info, dict):
            mix_txt = f"{mix_info.get('archivo')} ({mix_info.get('duracion_fmt')}, {mix_info.get('formato')})"
        else:
            mix_txt = str(mix_info or "NO")
        lineas.append(
            f"  Archivos: mix={mix_txt} | info.txt={'SI' if arch['info_txt'] else 'NO'} | "
            f"a={arch['a'] or 'NO'} | b={arch['b'] or 'NO'}"
        )
        if res.get("efectos_disponibles"):
            lineas.append(f"  Efectos en carpeta efectos/: {', '.join(res['efectos_disponibles'])}")
        else:
            lineas.append("  Efectos en carpeta efectos/: (ninguno o carpeta vacía)")

        esc = res.get("escaneo_set_completo")
        if esc:
            lineas.append(
                f"  Set completo ({esc['duracion_fmt']}): "
                f"BPM med~{esc['bpm_mediana_est']} (rango {esc['bpm_min_est']}–{esc['bpm_max_est']}) [EST.]"
            )
            if esc.get("candidatos_transicion"):
                c_txt = ", ".join(
                    f"{c['tiempo_fmt']} (score {c['score_cambio']})"
                    for c in esc["candidatos_transicion"][:6]
                )
                lineas.append(f"  Posibles transiciones [EST.]: {c_txt}")

        f = res.get("ficha_transicion")
        if f:
            seg = f["segundos"]
            marca_seg = " [EST.]" if seg.get("estimacion") else ""
            lineas.append(
                f"  Ventana analizada: {seg['inicio_fmt']} ({seg['inicio_s']}s) -> "
                f"{seg['fin_fmt']} ({seg['fin_s']}s) | dur={seg['duracion_s']}s | origen={seg['origen']}{marca_seg}"
            )
            mm = f["momento_musical"]
            lineas.append(f"  Momento musical [EST.]: {mm['etiqueta']} (bajo_ratio={mm['proporcion_bajo_media']})")
            bg = f["bpm"]["global"]
            ba = f["bpm"]["lado_a"]
            bb = f["bpm"]["lado_b"]
            lineas.append(
                f"  BPM [EST.]: global={bg['bpm']} (alt={bg['bpm_alternativos']}) | "
                f"lado A={ba['bpm'] if ba else None} | lado B={bb['bpm'] if bb else None}"
            )
            tg = f["tono"]["global"]
            ta = f["tono"]["lado_a"]
            tb = f["tono"]["lado_b"]
            lineas.append(
                f"  Tono [EST.]: global={tg['tono']} ({tg['camelot']}, conf={tg['confianza']}) | "
                f"lado A={ta['tono'] if ta else None} | lado B={tb['tono'] if tb else None}"
            )
            cp = f["compases"]
            lineas.append(
                f"  Compases 4/4 [EST.]: {cp['compases_4_4_est']} ({cp['cantidad_beats_est']} beats)"
            )
            cortes = f.get("cortes_de_bajo", [])
            if cortes:
                lineas.append(f"  Cortes de bajo detectados [EST.] ({len(cortes)}):")
                for c in cortes[:8]:
                    lineas.append(
                        f"    - {c['inicio_s']}s a {c['fin_s']}s ({c['duracion_s']}s) "
                        f"caida_max={c['profundidad_max_db']} dB"
                    )
            else:
                lineas.append("  Cortes de bajo detectados [EST.]: ninguno bajo el umbral")

            evs_info = res.get("info_txt", {}).get("eventos_anotados", [])
            if evs_info:
                lineas.append(f"  Eventos anotados en info.txt ({len(evs_info)}):")
                for ev in evs_info[:10]:
                    t_lbl = f"{ev['segundo_s']}s" if ev.get("segundo_s") is not None else "sin hora"
                    lineas.append(f"    - [{t_lbl}] {ev['tipo']}: {ev['texto']}")

            evs = f.get("eventos_estimados", [])
            if evs:
                lineas.append(f"  Eventos estimados por audio [EST.] ({len(evs)}):")
                for ev in evs[:15]:
                    lineas.append(
                        f"    - {ev['inicio_s']}s–{ev['fin_s']}s ({ev['duracion_s']}s): {ev['tipo']}"
                    )
            else:
                lineas.append("  Eventos estimados por audio [EST.]: ninguno")

        rec = res.get("reconstruccion")
        if rec:
            if rec.get("realizada"):
                lineas.append("  RECONSTRUCCIÓN: GENERADA (para comparar contra referencia_mix)")
                lineas.append(
                    f"    BPM A={rec['bpm_a_est']} -> stretch x{rec['rate_stretch_a']} | "
                    f"BPM B={rec['bpm_b_est']} -> stretch x{rec['rate_stretch_b']} | obj={rec['bpm_objetivo']}"
                )
                lineas.append(
                    f"    Inicio A={rec['inicio_a_s']}s (corr={rec['correlacion_alineacion_a']}) | "
                    f"Inicio B={rec['inicio_b_s']}s (corr={rec['correlacion_alineacion_b']}) [EST.]"
                )
                lineas.append(
                    f"    Crossfade={rec['curva_crossfade']} | cortes bajo aplicados={len(rec['cortes_bajo_aplicados'])} | "
                    f"efectos aplicados={len(rec['efectos_aplicados'])}"
                )
                for n in rec.get("notas", []):
                    lineas.append(f"    Nota: {n}")
            else:
                lineas.append(f"  RECONSTRUCCIÓN: OMITIDA ({rec.get('motivo')})")

        if res.get("info_txt", {}).get("raw"):
            lineas.append("  info.txt (texto crudo):")
            for ln in res["info_txt"]["raw"].splitlines()[:15]:
                lineas.append(f"    | {ln}")

    inv = reporte.get("inventario_casos")
    if inv:
        lineas.append("\nINVENTARIO DE CASOS EN DRIVE (solo listado, no analizados en Fase 1):")
        for item in inv:
            lineas.append(
                f"  - {item['caso']}: mix={item['mix'] or 'NO'} "
                f"({item['duracion_mix_fmt'] or '-'}) | info={'SI' if item['info_txt'] else 'NO'} | "
                f"a={item['a'] or 'NO'} | b={item['b'] or 'NO'}"
                + (f" | otros={item['otros_audios']}" if item.get("otros_audios") else "")
            )

    if reporte.get("salidas_dir"):
        lineas.append(f"\nGuardado en Drive: {reporte['salidas_dir']}")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Ejecución principal de ronda.json
# ---------------------------------------------------------------------------

def ejecutar_ronda(drive_root: Path, ruta_ronda: Path) -> dict[str, Any]:
    ronda = json.loads(ruta_ronda.read_text(encoding="utf-8"))
    ronda_id = str(ronda["ronda_id"])
    fase = int(ronda["fase"])
    permitir_examen = bool(ronda.get("permitir_examen", False))
    formatos = tuple(e.lower() for e in ronda.get("formatos_audio", _DEFAULT_EXTS))
    salidas_dir = drive_root / str(ronda.get("salidas_subdir", f"salidas/{ronda_id}"))
    salidas_dir.mkdir(parents=True, exist_ok=True)

    reporte: dict[str, Any] = {
        "ronda_id": ronda_id,
        "fase": fase,
        "salidas_dir": str(salidas_dir),
        "resultados": [],
        "inventario_casos": [],
    }

    inventariar = False
    for receta in ronda.get("recetas", []):
        receta_id = str(receta.get("id", "sin_id"))
        tipo = str(receta.get("tipo", ""))
        if receta.get("inventariar_otros_casos"):
            inventariar = True

        if tipo != "analizar_y_reconstruir_si_hay_ab":
            reporte["resultados"].append({
                "id": receta_id,
                "estado": "tipo_no_soportado",
                "error": f"Tipo de receta '{tipo}' aún no implementado en Fase 1.",
            })
            continue

        carpeta_caso = drive_root / str(receta["carpeta_caso"])
        carpeta_efectos = drive_root / str(receta.get("carpeta_efectos", "efectos"))
        verificar_sin_examen(drive_root, carpeta_caso, fase, permitir_examen)
        verificar_sin_examen(drive_root, carpeta_efectos, fase, permitir_examen)

        f_mix = buscar_audio(carpeta_caso, str(receta.get("archivo_mix", "mix")), formatos)
        f_a = buscar_audio(carpeta_caso, str(receta.get("archivo_a", "a")), formatos)
        f_b = buscar_audio(carpeta_caso, str(receta.get("archivo_b", "b")), formatos)
        f_info = carpeta_caso / str(receta.get("archivo_info", "info.txt"))
        efectos_disp = [p.name for p in listar_audios(carpeta_efectos, formatos)]

        if f_mix is None:
            reporte["resultados"].append({
                "id": receta_id,
                "estado": "falta_mix",
                "error": f"No se encontró mix.mp3 ni mix.wav en {carpeta_caso}",
                "archivos": {
                    "mix": None,
                    "a": f_a.name if f_a else None,
                    "b": f_b.name if f_b else None,
                    "info_txt": f_info.exists(),
                },
                "efectos_disponibles": efectos_disp,
            })
            continue

        an_cfg = receta.get("analisis", {})
        sr_an = int(an_cfg.get("sample_rate_analisis", 22050))
        y_mono, sr_real, meta_mix = cargar_audio(f_mix, sr_objetivo=sr_an, mono=True)
        info = parsear_info_txt(f_info)

        escaneo = None
        if meta_mix["duracion_s"] > float(an_cfg.get("umbral_set_completo_s", 120.0)):
            escaneo = escanear_set_completo(y_mono, sr_real, an_cfg)

        ventana = seleccionar_ventana_transicion(meta_mix["duracion_s"], info, escaneo, an_cfg)
        ficha_ventana, series = analizar_ventana(y_mono, sr_real, ventana, an_cfg)

        ruta_png = salidas_dir / f"ficha_{receta_id}.png"
        grafico_ok = generar_grafico_ficha(
            series, ficha_ventana, ruta_png,
            titulo=f"{receta_id} — {ficha_ventana['segundos']['inicio_fmt']} a {ficha_ventana['segundos']['fin_fmt']} (marcas = estimaciones)",
        )

        # Reconstrucción solo si existen ambos a y b.
        rec_cfg = receta.get("reconstruccion", {})
        if f_a is not None and f_b is not None:
            reconstruccion = ejecutar_reconstruccion(
                f_mix, f_a, f_b, carpeta_efectos, ficha_ventana, rec_cfg, salidas_dir, receta_id
            )
            estado = "ok_con_reconstruccion"
        else:
            faltan = []
            if f_a is None:
                faltan.append("a (.wav/.mp3)")
            if f_b is None:
                faltan.append("b (.wav/.mp3)")
            reconstruccion = {
                "realizada": False,
                "modo": "solo_estudio",
                "motivo": f"Faltan {', '.join(faltan)}. Caso usado solo para estudiar.",
            }
            estado = "ok_solo_estudio"

        resultado_receta = {
            "id": receta_id,
            "estado": estado,
            "archivos": {
                "mix": meta_mix,
                "a": f_a.name if f_a else None,
                "b": f_b.name if f_b else None,
                "info_txt": f_info.exists(),
            },
            "efectos_disponibles": efectos_disp,
            "info_txt": info,
            "escaneo_set_completo": escaneo,
            "ficha_transicion": ficha_ventana,
            "grafico_png": str(ruta_png) if grafico_ok else None,
            "reconstruccion": reconstruccion,
        }
        (salidas_dir / f"ficha_{receta_id}.json").write_text(
            json.dumps(resultado_receta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        reporte["resultados"].append(resultado_receta)

    if inventariar:
        reporte["inventario_casos"] = inventariar_casos(drive_root, formatos)

    (salidas_dir / "reporte_ronda.json").write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    resumen = construir_resumen_texto(reporte)
    (salidas_dir / "resumen_para_pegar.txt").write_text(resumen, encoding="utf-8")
    return reporte


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agente DJ — motor de medición y ejecución")
    parser.add_argument("--drive-root", required=True, help="Ruta a MyDrive/agente-dj")
    parser.add_argument("--ronda", default="ronda.json", help="Ruta a ronda.json")
    args = parser.parse_args(argv)

    drive_root = Path(args.drive_root)
    ruta_ronda = Path(args.ronda)
    if not ruta_ronda.exists():
        print(f"ERROR: no existe {ruta_ronda}", file=sys.stderr)
        return 1
    if not drive_root.exists():
        print(f"ERROR: no existe la carpeta de Drive {drive_root}", file=sys.stderr)
        return 1

    reporte = ejecutar_ronda(drive_root, ruta_ronda)
    resumen = (Path(reporte["salidas_dir"]) / "resumen_para_pegar.txt").read_text(encoding="utf-8")
    print("\n=== COPIAR DESDE ACA ===")
    print(resumen)
    print("=== HASTA ACA ===\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
