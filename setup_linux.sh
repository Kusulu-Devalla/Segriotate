#!/usr/bin/env bash
# One-time Linux setup:  bash setup_linux.sh
# Safe to run again. Jetson GPU files are cached in ~/.cache/segriotate, so
# they are downloaded and compiled only once per machine.
set -Eeuo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT="$PWD"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/segriotate"
TEGRA="${TEGRA_FILE:-/etc/nv_tegra_release}"

say()  { printf '\n==> %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
trap 'printf "\nSetup stopped at line %s. Send the output above.\n" "$LINENO" >&2' ERR

[ "$(id -u)" -ne 0 ] || die "run without sudo; the script asks for it when needed"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' \
  || die "Python 3.9 or newer is required (JetPack 5 ships 3.8)"

JETSON=""
if [ -f "$TEGRA" ]; then
  JETSON="$(sed -n 's/^# R\([0-9]*\) (release), REVISION: \([0-9]*\).*/\1.\2/p' "$TEGRA" | head -1)"
  say "Jetson detected: L4T R${JETSON:-unknown}"
fi

# ---- system libraries (names differ between releases, so one at a time) ----
if command -v apt-get >/dev/null; then
  say "Installing system libraries (asks for your password)"
  sudo apt-get update || echo "apt-get update failed, continuing"
  PKGS="python3-venv python3-dev build-essential git wget libjpeg-dev zlib1g-dev
    libgl1 libegl1 libnss3 libxcb-cursor0 libxkbfile1 libxkbcommon-x11-0
    libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-xkb1
    libxcb-shape0 libxcomposite1 libxdamage1 libxrandr2 libxtst6 libminizip1
    libtiff5 libwebp7 libwebpdemux2 libwebpmux3"
  [ -z "$JETSON" ] || PKGS="$PKGS libopenblas-dev"
  for p in $PKGS; do
    sudo apt-get install -y "$p" >/dev/null 2>&1 || echo "  skipped $p"
  done
fi

# ---- virtual environment ----
VENV=venv
if [ ! -d venv ] && [ -d .venv ]; then VENV=.venv; fi
if [ ! -x "$VENV/bin/python" ]; then
  say "Creating $VENV"
  if [ -n "$JETSON" ]; then
    python3 -m venv --system-site-packages "$VENV"   # for system TensorRT
  else
    python3 -m venv "$VENV"
  fi
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q -U pip wheel

# ---- Jetson GPU PyTorch (before requirements, so pip keeps it) ----
gpu_ok() {
  python - >/dev/null 2>&1 <<'PY'
import torch, torchvision
assert torch.cuda.is_available()
b = torch.tensor([[0., 0., 1., 1.]]).cuda()
torchvision.ops.nms(b, torch.tensor([1.]).cuda(), 0.5)
PY
}

fetch() {   # url -> cached file; resumes a broken download
  local out="$CACHE/${1##*/}"
  if [ ! -f "$out" ]; then
    wget -c -O "$out.part" "$1" >&2
    mv "$out.part" "$out"
  fi
  echo "$out"
}

install_cusparselt() {   # NVIDIA library this PyTorch build needs
  local v=0.6.2 name=cusparselt-local-tegra-repo-ubuntu2204-0.6.2 deb
  say "Installing NVIDIA cuSPARSELt $v"
  deb="$(fetch "https://developer.download.nvidia.com/compute/cusparselt/$v/local_installers/${name}_1.0-1_arm64.deb")"
  sudo dpkg -i "$deb"
  sudo cp /var/$name/cusparselt-*-keyring.gpg /usr/share/keyrings/
  sudo apt-get update
  sudo apt-get -y install libcusparselt0 libcusparselt-dev
}

jetson_r36_3() {   # JetPack 6.0, CUDA 12.2
  local torch_whl tv_whl
  python -m pip install "numpy>=1.26,<2"
  torch_whl="$(fetch https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.4.0a0+f70bd71a48.nv24.06.15634931-cp310-cp310-linux_aarch64.whl)"
  python -m pip install "$torch_whl"
  if grep -q libcusparseLt <<<"$(python -c 'import torch' 2>&1 || true)"; then
    install_cusparselt
  fi
  python -c 'import torch' || die "PyTorch installed but does not import (see above)"
  mkdir -p "$CACHE/r36.3"
  tv_whl="$(find "$CACHE/r36.3" -name 'torchvision-0.19*.whl' 2>/dev/null | head -1)"
  if [ -z "$tv_whl" ]; then
    say "Compiling torchvision 0.19.0 (only this once)"
    rm -rf "$CACHE/vision"
    git clone --branch v0.19.0 --depth 1 https://github.com/pytorch/vision "$CACHE/vision"
    FORCE_CUDA=1 CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" \
      python -m pip wheel --no-build-isolation --no-deps -w "$CACHE/r36.3" "$CACHE/vision"
    tv_whl="$(find "$CACHE/r36.3" -name 'torchvision-0.19*.whl' | head -1)"
    rm -rf "$CACHE/vision"
  fi
  python -m pip install --ignore-installed --no-deps "$tv_whl"
}

jetson_r36_4() {   # JetPack 6.1 / 6.2
  local base=https://github.com/ultralytics/assets/releases/download/v0.0.0
  local t v
  t="$(fetch $base/torch-2.10.0-cp310-cp310-linux_aarch64.whl)"
  v="$(fetch $base/torchvision-0.25.0-cp310-cp310-linux_aarch64.whl)"
  python -m pip install "$t" "$v"
  if ! python -c 'import torch' 2>/dev/null; then
    die "PyTorch needs NVIDIA cuDSS: https://docs.ultralytics.com/guides/nvidia-jetson  Install it, then run this again."
  fi
}

if [ -n "$JETSON" ]; then
  mkdir -p "$CACHE"
  if gpu_ok; then
    say "GPU PyTorch already works, leaving it alone"
  else
    case "$JETSON" in
      36.3)      say "Installing GPU PyTorch for JetPack 6.0"; jetson_r36_3 ;;
      36.4*)     say "Installing GPU PyTorch for JetPack 6.1/6.2"; jetson_r36_4 ;;
      *)         say "No tested GPU build for R$JETSON; using the default PyTorch" ;;
    esac
  fi
fi

# ---- app requirements ----
say "Installing requirements"
# Never compile PyQt6 from source: take the newest release with a ready-made build.
python -m pip install --only-binary=PyQt6,PyQt6-WebEngine -r requirements.txt

# ---- Qt wants libwebp.so.6; newer distributions only ship .so.7 ----
QT="$(python -c 'import PyQt6, pathlib; print(pathlib.Path(PyQt6.__file__).parent / "Qt6" / "lib")')"
CORE="$QT/libQt6WebEngineCore.so.6"
if [ -f "$CORE" ] && grep -q 'libwebp.so.6 => not found' <<<"$(ldd "$CORE")"; then
  WEBP7="$(find /usr/lib /lib -name 'libwebp.so.7' 2>/dev/null | head -1)"
  [ -n "$WEBP7" ] || die "libwebp.so.7 not found"
  ln -sf "$WEBP7" "$QT/libwebp.so.6"
  say "Linked libwebp.so.6 inside $VENV"
fi

# ---- launcher in the applications menu ----
mkdir -p "$HOME/.local/share/applications"
cat > "$HOME/.local/share/applications/segriotate.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Segriotate
Exec="$ROOT/Segriotate.sh"
Icon=$ROOT/Segriotate.app/Contents/Resources/segriotate_icon_1024.png
Terminal=true
Categories=Development;
DESKTOP
chmod +x "$ROOT/Segriotate.sh"

# ---- final check ----
say "Checking"
python -c 'from PyQt6.QtWebEngineWidgets import QWebEngineView' \
  && echo "Window: OK" || echo "Window: not available, Segriotate.sh will use the browser"
if [ -n "$JETSON" ]; then
  gpu_ok && echo "GPU: OK" || echo "GPU: NOT working (annotation runs on CPU)"
fi
say "Done. Start with:  ./Segriotate.sh"
