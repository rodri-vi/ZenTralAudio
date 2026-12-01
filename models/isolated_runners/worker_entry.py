"""Worker autónomo para inferencia ClearVoice y VoiceFixer dentro del portable Offline AI."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


def _check_runtime() -> int:
    """Comprueba imports críticos sin iniciar inferencia ni acceder a Internet."""
    import importlib.util

    import clearvoice
    import librosa
    import soundfile
    import torch
    import torchaudio
    import torchlibrosa
    import torchvision

    # ``import voicefixer`` descarga ~600 MB de pesos desde Zenodo si no están en
    # ~/.cache/voicefixer. La comprobación solo verifica que el paquete existe.
    if importlib.util.find_spec("voicefixer") is None:
        raise ImportError("voicefixer no está instalado en el runtime")

    print(
        json.dumps(
            {
                "status": "ok",
                "torch": torch.__version__,
                "torchaudio": torchaudio.__version__,
                "torchvision": torchvision.__version__,
                "clearvoice": getattr(clearvoice, "__version__", "installed"),
                "voicefixer": "installed",
                "librosa": librosa.__version__,
                "soundfile": soundfile.__version__,
                "torchlibrosa": getattr(torchlibrosa, "__version__", "installed"),
            },
            ensure_ascii=True,
        )
    )
    return 0


def _link_or_copy(source: Path, target: Path) -> None:
    """Enlaza el checkpoint (sin duplicar cientos de MB) o lo copia si no es posible."""
    if target.is_file() and target.stat().st_size == source.stat().st_size:
        return
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


# --------------------------------------------------------------------------------------
# Modelos cargados (el modo servidor los reutiliza entre solicitudes)
# --------------------------------------------------------------------------------------

# Modelos que en Apple Silicon son más rápidos en CPU que en la GPU (MPS).
# Medido en un M1 con 8 s de audio: FRCRN 15.6 s en CPU frente a 40 s en MPS;
# MossFormerGAN 23 s en MPS (con fallback) frente a 56 s en CPU.
_CPU_PREFERRED_ON_MPS = {"frcrn_se_16k"}
_CLEARVOICE_NAMES = {
    "mossformer2_se_48k": "MossFormer2_SE_48K",
    "mossformergan_se_16k": "MossFormerGAN_SE_16K",
    "frcrn_se_16k": "FRCRN_SE_16K",
}
# Solo se mantiene un modelo cargado: en un Mac de 8 GB dos modelos a la vez
# (más la propia app) provocan swap.
_LOADED: dict[str, Any] = {"key": None, "model": None, "workdir": None}
_ORIGINAL_MPS_AVAILABLE: Any = None


def _configure_torch_device(model_id: str) -> None:
    """Elige el dispositivo de ClearVoice, que usa MPS automáticamente si existe.

    ``PYTORCH_ENABLE_MPS_FALLBACK`` (fijado por el lanzador antes de importar
    torch) permite ejecutar en CPU las operaciones sin kernel MPS, como
    ``aten::angle`` en MossFormerGAN. ``ZENTRALAUDIO_FORCE_CPU=1`` desactiva MPS.
    Se restaura el comportamiento original antes de cada modelo para que un
    proceso persistente pueda alternar entre modelos CPU y MPS.
    """
    global _ORIGINAL_MPS_AVAILABLE
    import torch

    mps = getattr(torch.backends, "mps", None)
    if mps is None:
        return
    if _ORIGINAL_MPS_AVAILABLE is None:
        _ORIGINAL_MPS_AVAILABLE = mps.is_available
    mps.is_available = _ORIGINAL_MPS_AVAILABLE  # type: ignore[assignment]
    if os.environ.get("ZENTRALAUDIO_FORCE_CPU") == "1" or model_id in _CPU_PREFERRED_ON_MPS:
        mps.is_available = lambda: False  # type: ignore[assignment]


def _configure_threads() -> None:
    """Usa solo los núcleos de rendimiento en Apple Silicon.

    Medido en un M1 (4 P + 4 E): FRCRN procesa 10 s en 12,2 s con 4 hilos frente
    a 13,8 s con 8; los núcleos de eficiencia frenan las operaciones paralelas.
    """
    if os.environ.get("OMP_NUM_THREADS"):
        return
    try:
        import subprocess

        import torch

        out = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True, timeout=2
        )
        perf_cores = int(out.stdout.strip() or 0)
        if perf_cores > 0:
            torch.set_num_threads(perf_cores)
    except Exception:
        pass


def _unload_current() -> None:
    import gc

    workdir = _LOADED.get("workdir")
    was_resemble = str(_LOADED.get("key") or "").startswith("resemble:")
    _LOADED.update({"key": None, "model": None, "workdir": None})
    if was_resemble:
        try:
            from resemble_enhance.enhancer.inference import load_enhancer

            load_enhancer.cache_clear()  # functools.cache retiene el modelo
        except Exception:
            pass
    gc.collect()
    try:
        import torch

        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass
    if "mlx.core" in sys.modules:
        sys.modules["mlx.core"].clear_cache()
    if workdir:
        shutil.rmtree(workdir, ignore_errors=True)


def _link_weights(weights_dir: Path, target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    linked = 0
    for item in weights_dir.iterdir():
        if item.is_file() and not item.name.startswith("."):
            _link_or_copy(item, target_dir / item.name)
            linked += 1
    return linked


def _load_clearvoice(model_id: str, weights_dir: Path) -> tuple[Any, Path]:
    key = f"clearvoice:{model_id}:{weights_dir}"
    if _LOADED["key"] == key:
        return _LOADED["model"], Path(_LOADED["workdir"])
    _unload_current()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    _configure_torch_device(model_id)
    import tempfile

    from clearvoice import ClearVoice  # type: ignore[import-not-found]

    cv_name = _CLEARVOICE_NAMES[model_id]
    workdir = Path(tempfile.mkdtemp(prefix=f"zentral_{model_id}_"))
    if _link_weights(weights_dir, workdir / "checkpoints" / cv_name) == 0:
        shutil.rmtree(workdir, ignore_errors=True)
        raise FileNotFoundError(f"No hay archivos de pesos locales de {cv_name} en {weights_dir}")
    previous_cwd = os.getcwd()
    os.chdir(str(workdir))
    try:
        model = ClearVoice(task="speech_enhancement", model_names=[cv_name])
    finally:
        os.chdir(previous_cwd)
    _LOADED.update({"key": key, "model": model, "workdir": str(workdir)})
    return model, workdir


def _run_clearvoice(req: dict[str, Any]) -> None:
    import soundfile as sf

    model_id = str(req["model_id"])
    model, workdir = _load_clearvoice(model_id, Path(req["weights_dir"]))

    # ClearVoice lee con pydub, que solo entiende WAV PCM entero sin FFmpeg, y
    # escala dividiendo por 2**15 salvo que detecte valores mayores. Se le
    # entrega por tanto PCM de 16 bits (su formato nativo) en lugar de float32.
    source, source_sr = sf.read(req["input_wav"], dtype="float32", always_2d=True)
    pcm_input = Path(req["output_wav"]).parent / "input_pcm16.wav"
    sf.write(str(pcm_input), source.clip(-1.0, 1.0), source_sr, subtype="PCM_16")

    previous_cwd = os.getcwd()
    os.chdir(str(workdir))
    try:
        output_wav = model(input_path=str(pcm_input), online_write=False)
    finally:
        os.chdir(previous_cwd)
    sample_rate = 48000 if model_id == "mossformer2_se_48k" else 16000
    sf.write(
        req["output_wav"],
        output_wav.T if output_wav.ndim == 2 else output_wav,
        sample_rate,
        subtype="FLOAT",
    )


def _load_voicefixer(weights_dir: Path) -> Any:
    key = f"voicefixer:{weights_dir}"
    if _LOADED["key"] == key:
        return _LOADED["model"]
    _unload_current()
    vf_ckpt = weights_dir / "vf.ckpt"
    vocoder_ckpt = weights_dir / "model.ckpt-1490000_trimed.pt"
    if not vf_ckpt.is_file() or not vocoder_ckpt.is_file():
        raise FileNotFoundError(f"Checkpoints de VoiceFixer no encontrados en {weights_dir}")

    # Path.home() se redirige a cache/offline_worker_home desde el lanzador.
    cache_root = Path.home() / ".cache" / "voicefixer"
    am_dir = cache_root / "analysis_module" / "checkpoints"
    voc_dir = cache_root / "synthesis_module" / "44100"
    am_dir.mkdir(parents=True, exist_ok=True)
    voc_dir.mkdir(parents=True, exist_ok=True)
    _link_or_copy(vf_ckpt, am_dir / "vf.ckpt")
    _link_or_copy(vocoder_ckpt, voc_dir / "model.ckpt-1490000_trimed.pt")

    # Importar solo después de colocar los pesos locales: el paquete descarga sus
    # checkpoints al importarse si no los encuentra en ~/.cache/voicefixer.
    from voicefixer import VoiceFixer  # type: ignore[import-not-found]

    model = VoiceFixer()
    _LOADED.update({"key": key, "model": model, "workdir": None})
    return model


def _run_voicefixer(req: dict[str, Any]) -> None:
    model = _load_voicefixer(Path(req["weights_dir"]))
    use_cuda = req.get("device") == "cuda"
    mode = int((req.get("params") or {}).get("model_vf_mode", 0))
    model.restore(input=req["input_wav"], output=req["output_wav"], cuda=use_cuda, mode=mode)


# --------------------------------------------------------------------------------------
# Resemble Enhance (mejora generativa a 44,1 kHz, licencia MIT)
# --------------------------------------------------------------------------------------

_RESEMBLE_WEIGHTS = "mp_rank_00_model_states.pt"


def _ensure_deepspeed_stub() -> None:
    """resemble-enhance importa DeepSpeed (solo para entrenar); en macOS no existe."""
    try:
        import deepspeed  # noqa: F401
    except ImportError:
        stubs = Path(__file__).resolve().parent / "stubs"
        if str(stubs) not in sys.path:
            sys.path.insert(0, str(stubs))


def _load_resemble(weights_dir: Path) -> Any:
    key = f"resemble:{weights_dir}"
    if _LOADED["key"] == key:
        return _LOADED["model"]
    _unload_current()
    _ensure_deepspeed_stub()
    import tempfile

    hparams = weights_dir / "hparams.yaml"
    weights = weights_dir / _RESEMBLE_WEIGHTS
    if not hparams.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Pesos de Resemble Enhance no encontrados en {weights_dir}")
    # Estructura que espera la librería: <run_dir>/ds/G/default/<pesos>.
    workdir = Path(tempfile.mkdtemp(prefix="zentral_resemble_"))
    run_dir = workdir / "enhancer_stage2"
    (run_dir / "ds" / "G" / "default").mkdir(parents=True)
    _link_or_copy(hparams, run_dir / "hparams.yaml")
    _link_or_copy(weights, run_dir / "ds" / "G" / "default" / _RESEMBLE_WEIGHTS)
    (run_dir / "ds" / "G" / "latest").write_text("default", encoding="utf-8")

    from resemble_enhance.enhancer.inference import load_enhancer  # type: ignore[import-not-found]

    # La GPU de Apple (MPS) no admite una de sus convoluciones: se usa la CPU.
    model = load_enhancer(run_dir, "cpu")
    _LOADED.update({"key": key, "model": model, "workdir": str(workdir)})
    return model


def _run_resemble(req: dict[str, Any]) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from resemble_enhance.inference import inference  # type: ignore[import-not-found]

    params = req.get("params") or {}
    model = _load_resemble(Path(req["weights_dir"]))
    data, sr = sf.read(req["input_wav"], dtype="float32", always_2d=True)
    wav = torch.from_numpy(np.ascontiguousarray(data.mean(axis=1)))
    # Semilla fija: el muestreo generativo es aleatorio y la previsualización debe
    # coincidir con la exportación.
    torch.manual_seed(int(params.get("model_enhance_seed", 0)))
    with torch.inference_mode():
        if str(params.get("model_enhance_mode", "enhance")) == "denoise":
            out, out_sr = inference(model=model.denoiser, dwav=wav, sr=sr, device="cpu", chunk_seconds=30.0)
        else:
            model.configurate_(
                nfe=int(params.get("model_enhance_nfe", 32)),
                solver="midpoint",
                lambd=float(params.get("model_enhance_lambd", 0.5)),
                tau=float(params.get("model_enhance_tau", 0.5)),
            )
            out, out_sr = inference(model=model, dwav=wav, sr=sr, device="cpu", chunk_seconds=30.0)
    sf.write(
        req["output_wav"],
        out.detach().cpu().numpy().astype(np.float32).reshape(-1),
        int(out_sr),
        subtype="FLOAT",
    )


# --------------------------------------------------------------------------------------
# Transcripción (faster-whisper, marcas de tiempo por palabra)
# --------------------------------------------------------------------------------------



def _load_whisper(weights_dir: Path) -> Any:
    key = f"whisper:{weights_dir}"
    if _LOADED["key"] == key:
        return _LOADED["model"]
    _unload_current()
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    # En Apple Silicon la CPU (int8) iguala a la GPU experimental y es más estable.
    model = WhisperModel(str(weights_dir), device="cpu", compute_type="int8", cpu_threads=4)
    _LOADED.update({"key": key, "model": model, "workdir": None})
    return model


def _run_transcribe(req: dict[str, Any]) -> None:
    import soundfile as sf

    params = req.get("params") or {}
    model = _load_whisper(Path(req["weights_dir"]))
    audio, sr = sf.read(req["input_wav"], dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != 16000:
        import soxr

        mono = soxr.resample(mono, sr, 16000)
    duration = max(1e-6, mono.shape[0] / 16000.0)
    language = params.get("language") or None
    # Ejemplo de estilo literal en todos los bloques (``initial_prompt`` solo valdría para el primero): sin él,
    # el motor se come repeticiones, palabras cortadas y muletillas.
    styles = params.get("styles") or {}
    style = styles.get(language or "es") or styles.get("es")
    segments, info = model.transcribe(
        mono.astype("float32"),
        language=language,
        word_timestamps=True,
        hotwords=style,
        condition_on_previous_text=False,
    )
    words = []
    for segment in segments:
        for w in segment.words or []:
            words.append({"text": w.word, "start": round(w.start, 3), "end": round(w.end, 3),
                          "probability": round(float(w.probability), 3)})
        _respond({"event": "progress", "request_id": req.get("request_id"),
                  "fraction": min(1.0, segment.end / duration)})
    Path(req["output_wav"]).write_text(
        json.dumps({"language": info.language, "language_probability": info.language_probability,
                    "duration": duration, "words": words}, ensure_ascii=False),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------------------
# Alineación forzada (wav2vec2 CTC): límites de cada palabra a ~20 ms
# --------------------------------------------------------------------------------------


ALIGN_CHUNK_S = 8.0


def _load_aligner(weights_dir: Path) -> Any:
    key = f"align:{weights_dir}"
    if _LOADED["key"] == key:
        return _LOADED["model"]
    _unload_current()
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor  # type: ignore[import-not-found]

    model = Wav2Vec2ForCTC.from_pretrained(str(weights_dir), use_safetensors=True).eval()
    processor = Wav2Vec2Processor.from_pretrained(str(weights_dir))
    # CPU: en MPS falla la convolución posicional de wav2vec2 (canales > 65536 no soportados).
    device = "cpu"
    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4))))
    bundle = {"model": model, "processor": processor, "device": device}
    _LOADED.update({"key": key, "model": bundle, "workdir": None})
    return bundle


def _align_tokens(text: str, vocab: dict[str, int]) -> list[int]:
    import unicodedata

    out = []
    for ch in unicodedata.normalize("NFC", text.lower()):
        if ch in vocab:
            out.append(vocab[ch])
        elif ch == "’":
            if "'" in vocab:
                out.append(vocab["'"])
    return out


def _read_mono16(path: str) -> Any:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    x = audio.mean(axis=1)
    if sr != 16000:
        import soxr

        x = soxr.resample(x, sr, 16000)
    return x


def _align_segment(bundle: dict[str, Any], seg: Any, texts: list[str], offset: float,
                   *, want_text: bool = False) -> tuple[list[dict[str, Any] | None], str]:
    """Alinea ``texts`` (palabras seguidas) en ``seg`` (mono, 16 kHz). Opcional: lo que oye el modelo."""
    import numpy as np
    import torch
    import torchaudio.functional as F  # type: ignore[import-not-found]

    model, processor, device = bundle["model"], bundle["processor"], bundle["device"]
    vocab = processor.tokenizer.get_vocab()
    blank = processor.tokenizer.pad_token_id
    sep = vocab.get("|")
    out: list[dict[str, Any] | None] = [None] * len(texts)
    if seg.shape[0] < 1600:
        return out, ""
    targets, owner = [], []
    for k, text in enumerate(texts):
        toks = _align_tokens(text, vocab)
        if not toks:
            continue
        if targets and sep is not None:
            targets.append(sep)
            owner.append(-1)
        targets += toks
        owner += [k] * len(toks)
    if not targets and not want_text:
        return out, ""
    inputs = processor(seg, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        logits = model(inputs.input_values.to(device)).logits.float().cpu()
    heard = processor.batch_decode(torch.argmax(logits, dim=-1))[0] if want_text else ""
    emission = torch.log_softmax(logits, dim=-1)
    frames = emission.shape[1]
    if not targets or frames < len(targets):
        return out, heard
    ratio = (seg.shape[0] / 16000) / frames
    aligned, scores = F.forced_align(emission, torch.tensor([targets], dtype=torch.int32), blank=blank)
    for span, k in zip(F.merge_tokens(aligned[0], scores[0].exp()), owner, strict=False):
        if k < 0:
            continue
        start, end = offset + span.start * ratio, offset + span.end * ratio
        cur = out[k]
        if cur is None:
            out[k] = {"start": start, "end": end, "scores": [float(span.score)]}
        else:
            cur["end"] = end
            cur["scores"].append(float(span.score))
    final: list[dict[str, Any] | None] = []
    for r in out:
        final.append(None if r is None else {"start": round(r["start"], 4), "end": round(r["end"], 4),
                                             "score": round(float(np.mean(r["scores"])), 4)})
    return final, heard


def _run_align(req: dict[str, Any]) -> None:
    """Entrada: audio 16 kHz y palabras con tiempos aproximados. Salida: tiempos alineados."""
    params = req.get("params") or {}
    words = params["words"]
    bundle = _load_aligner(Path(req["weights_dir"]))
    x = _read_mono16(req["input_wav"])
    sr = 16000
    n = len(words)
    result: list[dict[str, Any] | None] = [None] * n
    # Bloques cortos, cortados entre palabras (acota la memoria del modelo).
    chunks, i = [], 0
    while i < n:
        j = i
        while j + 1 < n and words[j + 1]["end"] - words[i]["start"] < ALIGN_CHUNK_S:
            j += 1
        chunks.append((i, j))
        i = j + 1
    for c, (i, j) in enumerate(chunks):
        t0 = max(0.0, words[i]["start"] - 0.35)
        t1 = min(len(x) / sr, words[j]["end"] + 0.35)
        seg = x[int(t0 * sr) : int(t1 * sr)]
        aligned, _ = _align_segment(bundle, seg, [w["text"] for w in words[i : j + 1]], t0)
        result[i : j + 1] = aligned
        _respond({"event": "progress", "request_id": req.get("request_id"), "fraction": (c + 1) / len(chunks)})
    Path(req["output_wav"]).write_text(json.dumps({"words": result, "device": bundle["device"]}), encoding="utf-8")


def _run_align_many(req: dict[str, Any]) -> None:
    """Varios audios cortos con su texto: tiempos por palabra y lo que el modelo oye en cada uno."""
    params = req.get("params") or {}
    bundle = _load_aligner(Path(req["weights_dir"]))
    items = params["items"]  # [{"input": nombre, "words": [texto, ...]}]
    out = []
    for k, item in enumerate(items):
        words, heard = _align_segment(bundle, _read_mono16(params["inputs"][item["input"]]), item["words"], 0.0,
                                      want_text=True)
        out.append({"input": item["input"], "words": words, "heard": heard})
        _respond({"event": "progress", "request_id": req.get("request_id"), "fraction": (k + 1) / len(items)})
    Path(req["output_wav"]).write_text(json.dumps({"items": out}, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Voice Patch: generación con voz autorizada (Chatterbox Multilingual, MIT)
# --------------------------------------------------------------------------------------


def _load_chatterbox(weights_dir: Path) -> Any:
    key = f"chatterbox:{weights_dir}"
    if _LOADED["key"] == key:
        return _LOADED["model"]
    _unload_current()
    sys.modules.setdefault("spacy_pkuseg", None)  # solo para chino: evita descargar su diccionario
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore[import-not-found]

    # CPU: en MPS va más lento con este modelo (medido en M1: 13x frente a 9x tiempo real).
    model = ChatterboxMultilingualTTS.from_local(Path(weights_dir), "cpu")
    _LOADED.update({"key": key, "model": model, "workdir": None})
    return model


def _run_voice_generate(req: dict[str, Any]) -> None:
    """Entrada: audio de referencia del perfil. Salida: voz generada (24 kHz, con marca de agua Perth)."""
    import soundfile as sf
    import torch

    params = req.get("params") or {}
    model = _load_chatterbox(Path(req["weights_dir"]))
    torch.manual_seed(int(params.get("seed", 0)))
    wav = model.generate(
        str(params["text"]),
        language_id=str(params.get("language", "es")),
        audio_prompt_path=req["input_wav"],
        exaggeration=float(params.get("exaggeration", 0.5)),
        cfg_weight=float(params.get("cfg_weight", 0.5)),
        temperature=float(params.get("temperature", 0.8)),
    )
    sf.write(req["output_wav"], wav.squeeze(0).cpu().numpy(), model.sr, subtype="FLOAT")


# --------------------------------------------------------------------------------------
# Perfil de voz con IA: VoxCPM2 8-bit en Apple Silicon (MLX, Apache-2.0)
# --------------------------------------------------------------------------------------


def _import_local(name: str) -> Any:
    """Importa un módulo de esta carpeta sin crear ``__pycache__`` (puede estar dentro de la .app firmada)."""
    import importlib

    import numpy  # noqa: F401  (sus .pyc sí se guardan, en el runtime)

    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        return importlib.import_module(name)
    finally:
        sys.dont_write_bytecode = previous


def _run_voxcpm(req: dict[str, Any]) -> None:
    """Genera una o varias versiones; salida: JSON con los WAV creados en ``params.out_dir``."""
    _import_local("edge_search")
    _import_local("ctc_check_mlx")
    voxcpm_infer = _import_local("voxcpm_infer")

    key = f"voxcpm:{req['weights_dir']}"
    if _LOADED["key"] != key:
        _unload_current()
        _LOADED.update({"key": key, "model": voxcpm_infer.load(Path(req["weights_dir"])), "workdir": None})
    result = voxcpm_infer.run(
        _LOADED["model"],
        req,
        progress=lambda f: _respond({"event": "progress", "request_id": req.get("request_id"), "fraction": f}),
    )
    Path(req["output_wav"]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


def _run_edges(req: dict[str, Any]) -> None:
    """Corte limpio entre palabras seguidas (ver ``edge_search``). No descarga el modelo de voz si está cargado."""
    edge_search = _import_local("edge_search")
    params = req["params"]
    weights = str(req["weights_dir"])
    try:
        import mlx.core  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        bundle = _load_aligner(Path(weights))

        def hear(clips: list[Any]) -> list[str]:
            return [_align_segment(bundle, c, [], 0.0, want_text=True)[1] for c in clips]
    else:
        ctc = _import_local("ctc_check_mlx")
        checker = _import_local("voxcpm_infer")._checker(weights)  # noqa: SLF001

        def hear(clips: list[Any]) -> list[str]:
            return ctc.hear(checker, clips)

    cache: dict[str, Any] = {}

    def read(name: str) -> Any:
        if name not in cache:
            from scipy.io import wavfile

            sr, x = wavfile.read(params["inputs"][name])
            if sr != 16000:
                raise ValueError(f"{name}: se esperaba audio a 16 kHz")
            cache[name] = (x if x.ndim == 1 else x.mean(axis=1)).astype("float32")
        return cache[name]

    out = edge_search.search(params.get("items") or [], read, hear)
    joins = edge_search.search_joins(params.get("joins") or [], read, hear)
    Path(req["output_wav"]).write_text(json.dumps({"items": out, "joins": joins}, ensure_ascii=False), encoding="utf-8")


def _run_transcribe_literal(req: dict[str, Any]) -> None:
    """Transcripción literal (ver ``whisper_mlx`` y ``literal_check``). Entrada: WAV mono a 16 kHz."""
    from scipy.io import wavfile

    for name in ("spell_numbers", "literal_audio", "literal_text", "ctc_check_mlx", "literal_check"):
        _import_local(name)
    whisper_mlx = _import_local("whisper_mlx")
    params = req["params"]
    sr, x = wavfile.read(req["input_wav"])
    if sr != 16000:
        raise ValueError("Se esperaba audio a 16 kHz.")
    mono = (x if x.ndim == 1 else x.mean(axis=1)).astype("float32")
    _unload_current()
    try:
        model = whisper_mlx.load(Path(req["weights_dir"]))
        _LOADED.update({"key": f"whisper_mlx:{req['weights_dir']}", "model": model, "workdir": None})
        checker = _import_local("voxcpm_infer")._checker  # noqa: SLF001  (el mismo que comprueba la voz generada)
        result = whisper_mlx.transcribe(
            model, lambda language: checker(params["aligners"][language]), mono, params.get("language"),
            list(params["aligners"]),
            lambda f: _respond({"event": "progress", "request_id": req.get("request_id"), "fraction": f}))
        del model
    finally:
        _unload_current()  # casi 2 GB: en un equipo de 8 GB hacen falta para lo demás
    Path(req["output_wav"]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


def _run_correct_text(req: dict[str, Any]) -> None:
    """Corrección gramatical (ver ``grammar_mlx``): frases ya separadas en palabras → cambios por frase."""
    _import_local("grammar_rules")
    grammar_mlx = _import_local("grammar_mlx")
    params = req["params"]
    _unload_current()
    try:
        bundle = grammar_mlx.load(Path(req["weights_dir"]))
        _LOADED.update({"key": f"grammar:{req['weights_dir']}", "model": bundle, "workdir": None})
        edits = grammar_mlx.correct_all(
            bundle, params["sentences"], params["language"],
            lambda f: _respond({"event": "progress", "request_id": req.get("request_id"), "fraction": f}))
        del bundle
    finally:
        _unload_current()  # 3 GB: hacen falta para la voz
    Path(req["output_wav"]).write_text(json.dumps({"edits": edits}, ensure_ascii=False), encoding="utf-8")


def _handle(req: dict[str, Any]) -> None:
    model_id = str(req["model_id"])
    if model_id == "transcribe":
        _run_transcribe(req)
    elif model_id == "align":
        _run_align(req)
    elif model_id == "align_many":
        _run_align_many(req)
    elif model_id == "voice_generate":
        _run_voice_generate(req)
    elif model_id == "voxcpm":
        _run_voxcpm(req)
    elif model_id == "edges":
        _run_edges(req)
    elif model_id == "correct_text":
        _run_correct_text(req)
    elif model_id == "transcribe_literal":
        _run_transcribe_literal(req)
    elif model_id == "voicefixer":
        _run_voicefixer(req)
    elif model_id == "resemble_enhance":
        _run_resemble(req)
    elif model_id in _CLEARVOICE_NAMES:
        _run_clearvoice(req)
    else:
        raise ValueError(f"Modelo no soportado en worker_entry: {model_id}")


_RESPONSE_PREFIX = "@@ZENTRAL "


def _respond(message: dict[str, Any]) -> None:
    stream = sys.__stdout__ or sys.stdout
    stream.write(_RESPONSE_PREFIX + json.dumps(message, ensure_ascii=True) + "\n")
    stream.flush()


def _serve() -> int:
    """Modo persistente: una solicitud JSON por línea en stdin, respuestas en stdout."""
    import traceback

    _configure_threads()
    _respond({"event": "ready", "pid": os.getpid()})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _respond({"ok": False, "error": f"JSON no válido: {exc}"})
            continue
        if req.get("cmd") == "exit":
            break
        request_id = req.get("request_id")
        try:
            _handle(req)
            _respond({"request_id": request_id, "ok": True})
        except Exception:
            _respond({"request_id": request_id, "ok": False, "error": traceback.format_exc()[-4000:]})
    _unload_current()
    return 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--check-runtime":
        return _check_runtime()
    if len(sys.argv) == 2 and sys.argv[1] == "--serve":
        return _serve()
    if len(sys.argv) < 2:
        print("Uso: ZenTralModelWorker <request.json> | --serve | --check-runtime", file=sys.stderr)
        return 2

    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    _configure_threads()
    try:
        _handle(req)
    finally:
        _unload_current()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
