"""Pruebas con audio sintético para Agente DJ (Fase 1).

Genera pistas sintéticas en .wav y .mp3 (con bombo, bajo, acordes,
corte de bajo, sirena, ráfaga de percusión y banda vocal), y valida
el motor de punta a punta sin tocar archivos reales del usuario.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import agente_dj_engine as eng  # noqa: E402


def _sintetizar_track(
    dur_s: float,
    bpm: float,
    sr: int = 44100,
    root_hz: float = 220.0,  # A3
    corte_bajo: tuple[float, float] | None = None,
    sirena: tuple[float, float] | None = None,
    rulo_perc: tuple[float, float] | None = None,
    voz_sim: tuple[float, float] | None = None,
    stereo_pan: float = 0.0,
) -> np.ndarray:
    """Genera audio estéreo (2, N) con bombo, bajo, tríada menor, y eventos opcionales."""
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)

    # Bombo + bajo en cada pulso.
    beat_dur = 60.0 / bpm
    bajo_y = np.zeros(n, dtype=np.float64)
    t_beat = 0.0
    while t_beat < dur_s:
        i0 = int(t_beat * sr)
        k_len = min(n - i0, int(0.22 * sr))
        if k_len > 0:
            tk = np.arange(k_len) / sr
            freq_env = 125.0 * np.exp(-tk * 26.0) + 48.0
            phase = 2.0 * np.pi * np.cumsum(freq_env) / sr
            kick = 0.65 * np.sin(phase) * np.exp(-tk * 14.0)
            bajo_y[i0 : i0 + k_len] += kick
        # Offbeat sub-bass.
        i_off = int((t_beat + beat_dur * 0.5) * sr)
        if i_off < n:
            b_len = min(n - i_off, int(beat_dur * 0.42 * sr))
            tb = np.arange(b_len) / sr
            bajo_y[i_off : i_off + b_len] += 0.30 * np.sin(2.0 * np.pi * (root_hz * 0.25) * tb) * np.exp(-tb * 4.0)
        t_beat += beat_dur

    if corte_bajo is not None:
        c0 = int(corte_bajo[0] * sr)
        c1 = int(corte_bajo[1] * sr)
        bajo_y[c0:c1] *= 0.02

    y += bajo_y

    # Pad armónico en tono menor (fundamental, 3ra menor, 5ta).
    chord = (
        0.10 * np.sin(2.0 * np.pi * root_hz * t)
        + 0.08 * np.sin(2.0 * np.pi * (root_hz * (2 ** (3 / 12))) * t)
        + 0.08 * np.sin(2.0 * np.pi * (root_hz * (2 ** (7 / 12))) * t)
    )
    y += chord

    # Sirena / sweep tonal.
    if sirena is not None:
        s0, s1 = int(sirena[0] * sr), int(sirena[1] * sr)
        ts = np.arange(s1 - s0) / sr
        f_sw = np.linspace(900.0, 2800.0, len(ts))
        ph = 2.0 * np.pi * np.cumsum(f_sw) / sr
        y[s0:s1] += 0.45 * np.sin(ph) * np.hanning(len(ts))

    # Ráfaga de percusión agregada / rulo.
    if rulo_perc is not None:
        rng = np.random.default_rng(42)
        p_t = rulo_perc[0]
        while p_t < rulo_perc[1]:
            ip = int(p_t * sr)
            pl = min(n - ip, int(0.06 * sr))
            if pl > 0:
                tp = np.arange(pl) / sr
                y[ip : ip + pl] += 0.55 * rng.normal(0.0, 1.0, size=pl) * np.exp(-tp * 55.0)
            p_t += 0.12

    # Banda vocal modulada (simula voz del DJ en 400–2200 Hz).
    if voz_sim is not None:
        v0, v1 = int(voz_sim[0] * sr), int(voz_sim[1] * sr)
        tv = np.arange(v1 - v0) / sr
        mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.5 * tv)
        vox = mod * (
            0.35 * np.sin(2.0 * np.pi * 650.0 * tv)
            + 0.25 * np.sin(2.0 * np.pi * 1300.0 * tv)
        )
        # Atenuar bajo mientras habla para emular pisada del DJ.
        y[v0:v1] *= 0.2
        y[v0:v1] += vox

    # Normalizar suave.
    pk = np.max(np.abs(y))
    if pk > 1e-6:
        y = y / pk * 0.85

    l_g = np.cos((stereo_pan + 1.0) * 0.25 * np.pi)
    r_g = np.sin((stereo_pan + 1.0) * 0.25 * np.pi)
    return np.stack([y * l_g, y * r_g], axis=0).astype(np.float32)


def _escribir_audio(audio_stereo: np.ndarray, sr: int, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if ruta.suffix.lower() == ".wav":
        sf.write(str(ruta), audio_stereo.T, sr, subtype="PCM_16")
    elif ruta.suffix.lower() == ".mp3":
        tmp_wav = ruta.with_suffix(".tmp.wav")
        sf.write(str(tmp_wav), audio_stereo.T, sr, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav), "-b:a", "192k", str(ruta)],
            check=True,
        )
        tmp_wav.unlink(missing_ok=True)
    else:
        raise ValueError(ruta.suffix)


def test_archivos_base_repositorio():
    ronda = json.loads((REPO_ROOT / "ronda.json").read_text(encoding="utf-8"))
    assert ronda["fase"] == 1
    assert ronda["permitir_examen"] is False
    assert ".wav" in ronda["formatos_audio"] and ".mp3" in ronda["formatos_audio"]
    assert ronda["recetas"][0]["id"] == "caso01"

    casos = json.loads((REPO_ROOT / "casos.json").read_text(encoding="utf-8"))
    assert casos == []

    with (REPO_ROOT / "votos.csv").open(encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 1  # solo encabezado
    assert "voto" in rows[0]

    assert (REPO_ROOT / "AGENTS.md").exists()
    assert (REPO_ROOT / "reglas.md").exists()

    nb = json.loads((REPO_ROOT / "agente_dj.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 3
    for i, c in enumerate(code_cells):
        src = "".join(c["source"])
        compile(src, f"agente_dj.ipynb#cell{i}", "exec")


def test_fase1_a_wav_b_mp3_con_reconstruccion_y_efecto(tmp_path: Path):
    sr = 44100
    drive = tmp_path / "agente-dj"
    c1 = drive / "casos" / "caso01"
    fx_dir = drive / "efectos"
    c2 = drive / "casos" / "caso02"
    c2.mkdir(parents=True)

    # Pistas sintéticas: 100 BPM en La menor (A3=220 Hz).
    track_a = _sintetizar_track(24.0, bpm=100.0, sr=sr, root_hz=220.0)
    track_b = _sintetizar_track(24.0, bpm=100.0, sr=sr, root_hz=246.94)  # B minor
    mix_clip = _sintetizar_track(
        28.0, bpm=100.0, sr=sr, root_hz=220.0,
        corte_bajo=(10.0, 14.0),
        sirena=(15.0, 16.5),
        rulo_perc=(8.0, 9.2),
        voz_sim=(18.0, 20.5),
    )
    # Sirena como efecto suelto.
    sirena_fx = _sintetizar_track(1.6, bpm=100.0, sr=sr, root_hz=880.0, sirena=(0.05, 1.5))

    _escribir_audio(track_a, sr, c1 / "a.wav")
    _escribir_audio(track_b, sr, c1 / "b.mp3")
    _escribir_audio(mix_clip, sr, c1 / "mix.mp3")
    _escribir_audio(sirena_fx, sr, fx_dir / "sirena.wav")
    # Caso02 solo para verificar que se inventaría y no se analiza en Fase 1.
    _escribir_audio(_sintetizar_track(5.0, bpm=110.0, sr=sr), sr, c2 / "mix.mp3")

    (c1 / "info.txt").write_text(
        "Tema A: Synth A (sale)\n"
        "Tema B: Synth B (entra)\n"
        "Transición: 00:08 - 00:20\n"
        "00:10 corte de bajo\n"
        "00:15 sirena\n"
        "00:18 voz del DJ\n",
        encoding="utf-8",
    )

    ronda = json.loads((REPO_ROOT / "ronda.json").read_text(encoding="utf-8"))
    ronda["recetas"][0]["reconstruccion"]["efectos"] = [
        {"archivo": "sirena", "en_segundo": 12.0, "ganancia_db": -6.0, "pan": 0.2}
    ]
    ruta_ronda = tmp_path / "ronda_test.json"
    ruta_ronda.write_text(json.dumps(ronda, indent=2), encoding="utf-8")

    reporte = eng.ejecutar_ronda(drive, ruta_ronda)
    res = reporte["resultados"][0]
    assert res["estado"] == "ok_con_reconstruccion"
    assert res["archivos"]["a"] == "a.wav"
    assert res["archivos"]["b"] == "b.mp3"
    assert "sirena.wav" in res["efectos_disponibles"]

    ficha = res["ficha_transicion"]
    assert ficha["bpm"]["global"]["estimacion"] is True
    assert ficha["tono"]["global"]["estimacion"] is True
    assert ficha["compases"]["estimacion"] is True
    assert ficha["momento_musical"]["estimacion"] is True

    # Debe detectar al menos el corte de bajo entre 10s y 14s.
    assert len(ficha["cortes_de_bajo"]) >= 1
    assert any(c["inicio_s"] < 14.0 and c["fin_s"] > 10.0 for c in ficha["cortes_de_bajo"])
    assert all(c["estimacion"] is True for c in ficha["cortes_de_bajo"])

    # Eventos estimados marcados como estimación.
    assert all(e["estimacion"] is True for e in ficha["eventos_estimados"])
    # Eventos anotados en info.txt preservados.
    assert len(res["info_txt"]["eventos_anotados"]) >= 3

    # Reconstrucción y referencia exportadas en WAV y MP3 sin clipping.
    rec = res["reconstruccion"]
    assert rec["realizada"] is True
    assert len(rec["efectos_aplicados"]) == 1
    assert Path(rec["salidas_reconstruccion"]["wav"]).exists()
    assert Path(rec["salidas_reconstruccion"]["mp3"]).exists()
    assert Path(rec["salidas_referencia"]["wav"]).exists()
    assert Path(rec["salidas_referencia"]["mp3"]).exists()
    assert rec["pico_despues_dbfs"] <= -0.5

    # Gráfico PNG y resumen para pegar.
    assert res["grafico_png"] and Path(res["grafico_png"]).exists()
    resumen = (Path(reporte["salidas_dir"]) / "resumen_para_pegar.txt").read_text(encoding="utf-8")
    assert "[EST.]" in resumen
    assert "caso02" in resumen

    # Verificar que no se tocaron reglas.md, casos.json ni votos.csv.
    assert json.loads((REPO_ROOT / "casos.json").read_text(encoding="utf-8")) == []


def test_fase1_a_mp3_b_wav_mayusculas(tmp_path: Path):
    sr = 44100
    drive = tmp_path / "agente-dj"
    c1 = drive / "casos" / "caso01"
    _escribir_audio(_sintetizar_track(16.0, bpm=120.0, sr=sr), sr, c1 / "mix.WAV")
    _escribir_audio(_sintetizar_track(16.0, bpm=120.0, sr=sr), sr, c1 / "A.MP3")
    _escribir_audio(_sintetizar_track(16.0, bpm=120.0, sr=sr), sr, c1 / "B.WAV")

    reporte = eng.ejecutar_ronda(drive, REPO_ROOT / "ronda.json")
    res = reporte["resultados"][0]
    assert res["estado"] == "ok_con_reconstruccion"
    assert res["archivos"]["a"].lower() == "a.mp3"
    assert res["archivos"]["b"].lower() == "b.wav"
    assert Path(res["reconstruccion"]["salidas_reconstruccion"]["wav"]).exists()


def test_fase1_solo_estudio_sin_a_ni_b(tmp_path: Path):
    sr = 44100
    drive = tmp_path / "agente-dj"
    c1 = drive / "casos" / "caso01"
    _escribir_audio(
        _sintetizar_track(18.0, bpm=96.0, sr=sr, corte_bajo=(6.0, 9.0)),
        sr, c1 / "mix.mp3",
    )
    (c1 / "info.txt").write_text("Transición 00:05 - 00:13\n", encoding="utf-8")

    reporte = eng.ejecutar_ronda(drive, REPO_ROOT / "ronda.json")
    res = reporte["resultados"][0]
    assert res["estado"] == "ok_solo_estudio"
    assert res["reconstruccion"]["realizada"] is False
    assert res["reconstruccion"]["modo"] == "solo_estudio"
    assert res["grafico_png"] and Path(res["grafico_png"]).exists()


def test_set_completo_mp3_sin_info_txt(tmp_path: Path):
    sr = 22050
    drive = tmp_path / "agente-dj"
    c1 = drive / "casos" / "caso01"
    # Set sintético largo (>120s) con un cambio brusco de bajo/energía alrededor de 70s.
    p1 = _sintetizar_track(68.0, bpm=100.0, sr=sr, root_hz=220.0)
    p2 = _sintetizar_track(6.0, bpm=100.0, sr=sr, root_hz=220.0, corte_bajo=(0.0, 6.0))
    p3 = _sintetizar_track(60.0, bpm=118.0, sr=sr, root_hz=261.63)
    full_set = np.concatenate([p1, p2, p3], axis=1)
    _escribir_audio(full_set, sr, c1 / "mix.mp3")

    reporte = eng.ejecutar_ronda(drive, REPO_ROOT / "ronda.json")
    res = reporte["resultados"][0]
    assert res["estado"] == "ok_solo_estudio"
    esc = res["escaneo_set_completo"]
    assert esc is not None and esc["es_set_completo"] is True
    assert esc["duracion_s"] > 120.0
    assert len(esc["tramos"]) >= 6
    assert res["ficha_transicion"]["segundos"]["estimacion"] is True


def test_guardrail_bloquea_examen_en_fase1(tmp_path: Path):
    drive = tmp_path / "agente-dj"
    (drive / "examen").mkdir(parents=True)
    ronda = json.loads((REPO_ROOT / "ronda.json").read_text(encoding="utf-8"))
    ronda["recetas"][0]["carpeta_caso"] = "examen"
    ruta_ronda = tmp_path / "ronda_bad.json"
    ruta_ronda.write_text(json.dumps(ronda), encoding="utf-8")

    with pytest.raises(PermissionError):
        eng.ejecutar_ronda(drive, ruta_ronda)
