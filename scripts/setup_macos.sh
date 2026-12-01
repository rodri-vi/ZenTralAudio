#!/bin/bash
# Prepara ZenTralAudio en macOS (Apple Silicon o Intel) sin Homebrew ni sudo.
#
#   scripts/setup_macos.sh                     # entorno de la app (.venv)
#   scripts/setup_macos.sh --with-ai           # + runtime IA aislado (4 modelos extra)
#   scripts/setup_macos.sh --with-enhance      # + Studio Enhance (estilo Adobe Podcast, ~1,5 GB)
#   scripts/setup_macos.sh --with-transcription # + Zen Script (transcripción ~0,5 GB y alineación
#                                                #   fonética es/en/ca ~3,8 GB; requiere --with-ai)
#   scripts/setup_macos.sh --with-voice-ai      # + perfil de voz con IA y cambiar lo dicho (VoxCPM2, 48 kHz,
#                                                #   Apache-2.0, ~3,3 GB + runtime ~0,5 GB; solo Apple Silicon)
#   scripts/setup_macos.sh --with-voice-patch   # + generador de voz anterior (Chatterbox Multilingual, MIT,
#                                                #   ~3 GB + runtime ~1 GB), para Mac con Intel
#   scripts/setup_macos.sh --import-models DIR # copia pesos ya descargados (models_data)
#
# - Usa uv (instalado desde PyPI en el usuario si falta) para obtener Python 3.11
#   nativo de la arquitectura real del Mac.
# - Los datos (modelos, ajustes, runtime IA) van a ~/Library/Application Support/ZenTralAudio,
#   compartidos entre el modo desarrollo y la ZenTralAudio.app empaquetada.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DATA="${ZENTRALAUDIO_DATA_DIR:-$HOME/Library/Application Support/ZenTralAudio}"
WITH_AI=0
WITH_ENHANCE=0
WITH_TRANSCRIPTION=0
WITH_VOICE=0
WITH_VOICE_AI=0
IMPORT_FROM=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-ai) WITH_AI=1 ;;
    --with-enhance) WITH_AI=1; WITH_ENHANCE=1 ;;
    --with-transcription) WITH_TRANSCRIPTION=1; WITH_AI=1 ;;
    --with-voice-ai) WITH_VOICE_AI=1; WITH_TRANSCRIPTION=1; WITH_AI=1 ;;
    --with-voice-patch) WITH_VOICE=1; WITH_TRANSCRIPTION=1; WITH_AI=1 ;;
    --import-models) IMPORT_FROM="${2:?Falta la carpeta models_data}"; shift ;;
    -h|--help) sed -n 2,18p "$0"; exit 0 ;;
    *) echo "Opción desconocida: $1" >&2; exit 2 ;;
  esac
  shift
done

ARCH="$(uname -m)"
if [[ "$ARCH" == "x86_64" && "$(sysctl -in sysctl.proc_translated)" == "1" ]]; then
  echo "⚠️  Esta terminal se ejecuta bajo Rosetta en un Mac Apple Silicon."
  echo "    Abre Terminal sin 'Abrir con Rosetta' para obtener un entorno arm64 nativo."
  exit 1
fi
echo "▶ Mac $(sw_vers -productVersion) · arquitectura $ARCH"

find_uv() {
  command -v uv 2>/dev/null && return 0
  for candidate in "$HOME/.local/bin/uv" "$HOME/Library/Python/"*/bin/uv /opt/homebrew/bin/uv /usr/local/bin/uv; do
    [[ -x "$candidate" ]] && { echo "$candidate"; return 0; }
  done
  return 1
}
UV="$(find_uv || true)"
if [[ -z "$UV" ]]; then
  echo "▶ Instalando uv (gestor de Python) para el usuario actual..."
  /usr/bin/python3 -m pip install --user --quiet uv
  UV="$(find_uv)"
fi
echo "▶ uv: $UV"

# El intérprete se guarda en la carpeta de datos: el runtime IA no depende de
# cachés externas ni del entorno de desarrollo.
export UV_PYTHON_INSTALL_DIR="$DATA/runtimes/python"
"$UV" python install --no-bin 3.11

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "▶ Creando entorno de la aplicación en $ROOT/.venv"
  "$UV" venv --python 3.11 "$ROOT/.venv"
fi
echo "▶ Instalando dependencias de la aplicación"
"$UV" pip install --python "$ROOT/.venv/bin/python" -r "$ROOT/requirements-macos.txt"

if [[ $WITH_AI -eq 1 ]]; then
  RT="$DATA/runtimes/ai-python"
  if [[ ! -x "$RT/bin/python" ]]; then
    echo "▶ Creando runtime IA aislado en $RT"
    "$UV" venv --python 3.11 "$RT"
  fi
  "$UV" pip install --python "$RT/bin/python" -r "$ROOT/requirements-ai-runtime.txt"
  "$RT/bin/python" "$ROOT/models/isolated_runners/worker_entry.py" --check-runtime
fi

if [[ $WITH_ENHANCE -eq 1 ]]; then
  ERT="$DATA/runtimes/enhance-python"
  if [[ ! -x "$ERT/bin/python" ]]; then
    echo "▶ Creando runtime de Studio Enhance en $ERT"
    "$UV" venv --python 3.11 "$ERT"
  fi
  "$UV" pip install --python "$ERT/bin/python" -r "$ROOT/requirements-enhance-runtime.txt"
  "$UV" pip install --python "$ERT/bin/python" --no-deps "resemble-enhance==0.0.1"
fi

if [[ $WITH_TRANSCRIPTION -eq 1 ]]; then
  TRT="$DATA/runtimes/transcribe-python"
  if [[ ! -x "$TRT/bin/python" ]]; then
    echo "▶ Creando runtime de transcripción en $TRT"
    "$UV" venv --python 3.11 "$TRT"
  fi
  "$UV" pip install --python "$TRT/bin/python" -r "$ROOT/requirements-transcribe-runtime.txt"
  if [[ ! -f "$DATA/models_data/whisper_small/model.bin" ]]; then
    echo "▶ Descargando Whisper small (MIT, ~460 MB)"
    "$TRT/bin/python" - "$DATA/models_data/whisper_small" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("Systran/faster-whisper-small", revision="536b0662742c02347bc0e980a01041f333bce120",
                  local_dir=sys.argv[1])
PY
  fi
  echo "▶ Modelos de alineación fonética (Apache-2.0, verificados con SHA-256)"
  "$DATA/runtimes/ai-python/bin/python" "$ROOT/scripts/download_aligners.py" "$DATA/models_data"
  if [[ "$ARCH" == "arm64" ]]; then
    MRT="$DATA/runtimes/voice-mlx-python"
    if [[ ! -x "$MRT/bin/python" ]]; then
      echo "▶ Creando runtime MLX en $MRT"
      "$UV" venv --python 3.11 "$MRT"
    fi
    "$UV" pip install --python "$MRT/bin/python" --exclude-newer 2026-11-16 -r "$ROOT/requirements-voice-ai-runtime.txt"
    echo "▶ Transcripción literal (Whisper large-v3, MIT, ~1,3 GB) y corrección (Qwen3.5-4B, Apache-2.0, ~3,1 GB)"
    "$ROOT/.venv/bin/python" "$ROOT/scripts/download_transcription.py" "$DATA/models_data"
  fi
fi

if [[ $WITH_VOICE -eq 1 ]]; then
  VRT="$DATA/runtimes/voice-python"
  if [[ ! -x "$VRT/bin/python" ]]; then
    echo "▶ Creando runtime de voz en $VRT"
    "$UV" venv --python 3.11 "$VRT"
  fi
  "$UV" pip install --python "$VRT/bin/python" -r "$ROOT/requirements-voice-runtime.txt"
  echo "▶ Generador de voz (Chatterbox Multilingual, MIT, verificado con SHA-256)"
  "$VRT/bin/python" "$ROOT/scripts/download_voice_model.py" "$DATA/models_data"
fi

if [[ $WITH_VOICE_AI -eq 1 ]]; then
  if [[ "$ARCH" != "arm64" ]]; then
    echo "⚠️  La voz con IA necesita un Mac con chip de Apple: se omite (usa --with-voice-patch)."
  else
    MRT="$DATA/runtimes/voice-mlx-python"
    if [[ ! -x "$MRT/bin/python" ]]; then
      echo "▶ Creando runtime de voz con IA en $MRT"
      "$UV" venv --python 3.11 "$MRT"
    fi
    "$UV" pip install --python "$MRT/bin/python" --exclude-newer 2026-11-16 -r "$ROOT/requirements-voice-ai-runtime.txt"
    echo "▶ Modelos de voz con IA (VoxCPM2, WeSpeaker y PerTh, verificados con SHA-256)"
    "$ROOT/.venv/bin/python" "$ROOT/scripts/download_voice_ai.py" "$DATA/models_data"
  fi
fi

if [[ -n "$IMPORT_FROM" ]]; then
  mkdir -p "$DATA/models_data"
  for model in deepfilternet3 mossformer2_se_48k mossformergan_se_16k frcrn_se_16k voicefixer; do
    if [[ -d "$IMPORT_FROM/$model" && ! -e "$DATA/models_data/$model" ]]; then
      echo "▶ Importando $model (clon APFS, sin duplicar espacio)"
      cp -cR "$IMPORT_FROM/$model" "$DATA/models_data/$model" 2>/dev/null || cp -R "$IMPORT_FROM/$model" "$DATA/models_data/$model"
    fi
  done
fi

if [[ $WITH_ENHANCE -eq 1 ]]; then
  echo "▶ Descargando pesos verificados (MossFormerGAN y Resemble Enhance) si faltan"
  ZENTRALAUDIO_MACOS_USER_DIRS=1 "$ROOT/.venv/bin/python" - <<'PY'
import sys
sys.path.insert(0, ".")
from core.paths import AppPaths
from models.model_manager import ModelManager
manager = ModelManager(AppPaths.detect())
for model_id in ("mossformergan_se_16k", "studio_enhance"):
    if manager.is_weights_present(model_id):
        print(f"  {model_id}: ya instalado")
    else:
        print(f"  {model_id}: descargando...")
        manager.download_model(model_id, user_consented=True)
PY
fi

echo "▶ Comprobación de arranque"
ZENTRALAUDIO_MACOS_USER_DIRS=1 "$ROOT/.venv/bin/python" "$ROOT/main.py" --check
ZENTRALAUDIO_MACOS_USER_DIRS=1 "$ROOT/.venv/bin/python" "$ROOT/scripts/check_environment.py" | tail -n 12
echo "✅ Listo. Abre la app con:  $ROOT/ZenTralAudio.command  (o doble clic en Finder)"
