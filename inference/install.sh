#!/usr/bin/env bash
# Environments for dacapo.py (Linux, NVIDIA GPU with 80 GB, CUDA driver >= 12.8, ffmpeg/ffprobe on PATH).
#
#   bash install.sh [DIR]          (default DIR: ./dacapo_env)
#
# Creates, inside DIR:
#   LTX-2/        the official LTX-2 code at commit a95ab85 (ltx-core and ltx-pipelines are installed from it)
#   envs/main     Python 3.12: PyTorch 2.9.1 (CUDA 12.8), LTX-2
#   envs/cudnn    cuDNN 9.15 libraries, preloaded for the video step only (dacapo.py --cudnn-lib)
#   envs/vllm     vLLM 0.32.0, serves the vision-language model
#   envs/decider  OpenCV + boxmot (yolo26n person boxes), for the keyframe rule (kf_decider.py)
# and prints the arguments to pass to dacapo.py.
#
# Options (environment variables):
#   PYTHON=python3.12   interpreter used to create the environments (must be 3.12, with the venv module)
set -euo pipefail
DIR=$(mkdir -p "${1:-./dacapo_env}" && cd "${1:-./dacapo_env}" && pwd)
PY=${PYTHON:-python3.12}
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' || { echo "need Python 3.12 (set PYTHON=...)" >&2; exit 1; }
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || { echo "ffmpeg and ffprobe must be on PATH" >&2; exit 1; }
LTX_COMMIT=a95ab85
step() { echo; echo "== $*"; }

step "LTX-2 code ($LTX_COMMIT)"
[ -d "$DIR/LTX-2/.git" ] || git clone https://github.com/Lightricks/LTX-2 "$DIR/LTX-2"
git -C "$DIR/LTX-2" checkout -q "$LTX_COMMIT"

step "main environment"
[ -x "$DIR/envs/main/bin/python" ] || "$PY" -m venv "$DIR/envs/main"
M="$DIR/envs/main/bin/python -m pip"
$M install -q --upgrade pip
$M install -q --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1
$M install -q transformers==5.12.1 tokenizers==0.22.2 accelerate==1.12.0 safetensors==0.7.0 huggingface-hub==1.22.0 \
    einops==0.8.1 numpy==2.4.1 scipy==1.17.0 av==16.1.0 pillow==12.1.0 sentencepiece==0.2.1 \
    requests==2.32.5 tqdm cloudpickle==3.1.2 openimageio==3.1.11.0
$M install -q --no-deps -e "$DIR/LTX-2/packages/ltx-core" -e "$DIR/LTX-2/packages/ltx-pipelines"
"$DIR/envs/main/bin/python" -c "import ltx_core, ltx_pipelines, torch; print('ltx-core', ltx_core.__file__, 'torch', torch.__version__)"

step "cuDNN 9.15 (video step)"
[ -x "$DIR/envs/cudnn/bin/python" ] || "$PY" -m venv "$DIR/envs/cudnn"
"$DIR/envs/cudnn/bin/python" -m pip install -q nvidia-cudnn-cu12==9.15.1.9
CUDNN_LIB=$("$DIR/envs/cudnn/bin/python" -c "import nvidia.cudnn, os; print(os.path.join(list(nvidia.cudnn.__path__)[0], 'lib'))")

step "vLLM"
[ -x "$DIR/envs/vllm/bin/python" ] || "$PY" -m venv "$DIR/envs/vllm"
"$DIR/envs/vllm/bin/python" -m pip install -q --upgrade pip
"$DIR/envs/vllm/bin/python" -m pip install -q vllm==0.32.0

step "keyframe decider (OpenCV + boxmot)"
[ -x "$DIR/envs/decider/bin/python" ] || "$PY" -m venv "$DIR/envs/decider"
"$DIR/envs/decider/bin/python" -m pip install -q --upgrade pip
"$DIR/envs/decider/bin/python" -m pip install -q boxmot==25.0.0 opencv-python-headless==4.12.0.88

cat <<EOF

Done. Run dacapo.py with:
  $DIR/envs/main/bin/python dacapo.py run \\
      --vllm $DIR/envs/vllm/bin/vllm --cudnn-lib $CUDNN_LIB --decider-python $DIR/envs/decider/bin/python \\
      --models MODELS_DIR --lora dacapo_r16_int8.safetensors --vlm-model VLM_MODEL_DIR ...
EOF
