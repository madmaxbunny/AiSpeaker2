#!/usr/bin/env bash
# SSH Direct-Deploy script for Raspberry Pi 5 + XVF3800 AI Speaker
# Syncs local codebase to khlim@rpi5:/home/khlim/AI/ai-speaker, sets up venv/udev/systemd --user,
# and runs ops/monitor.py post-deploy health check.

set -euo pipefail

SSH_TARGET="${AI_SPEAKER_HOST:-rpi5}"
PI_DIR="${AI_SPEAKER_DIR:-/home/khlim/AI/ai-speaker}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "================================================================="
echo "AI Speaker Direct-Deploy -> ${SSH_TARGET}:${PI_DIR}"
echo "================================================================="

echo "[1/4] Syncing project files via rsync..."
ssh "${SSH_TARGET}" "mkdir -p '${PI_DIR}'"
rsync -avz --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache' \
  --exclude '.env' \
  --exclude 'models' \
  --exclude 'diagnostics' \
  --exclude '*.log' \
  "${SCRIPT_DIR}/" "${SSH_TARGET}:${PI_DIR}/"

echo "[2/4] Setting up OS packages, udev rule, Python venv, and systemd --user..."
ssh "${SSH_TARGET}" bash -s -- "${PI_DIR}" <<'EOF'
set -euo pipefail
PI_DIR="$1"
cd "${PI_DIR}"

# Ensure PortAudio + venv are installed
if ! dpkg -s libportaudio2 >/dev/null 2>&1 || ! dpkg -s python3-venv >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq libportaudio2 python3-venv
fi

# Install XVF3800 USB udev rule if changed
UDEV_DST="/etc/udev/rules.d/99-respeaker-xvf3800.rules"
if [ ! -f "${UDEV_DST}" ] || ! cmp -s deploy/99-respeaker-xvf3800.rules "${UDEV_DST}"; then
    sudo cp deploy/99-respeaker-xvf3800.rules "${UDEV_DST}"
    sudo udevadm control --reload-rules
    sudo udevadm trigger --attr-match=idVendor=2886 --attr-match=idProduct=001a || true
fi

# Create/update virtualenv
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -e ".[dev]" -q

# Ensure .env exists (do not overwrite existing secrets)
if [ ! -f ".env" ]; then
    cp .env.example .env
    chmod 600 .env
    echo "[WARN] Created .env from .env.example — fill in GEMINI_API_KEY before starting the service!"
fi

# Install PipeWire WebRTC echo-cancel config if present (supports Bluetooth speaker output)
if [ -f deploy/60-echo-cancel.conf ]; then
    mkdir -p "${HOME}/.config/pipewire/pipewire.conf.d"
    cp deploy/60-echo-cancel.conf "${HOME}/.config/pipewire/pipewire.conf.d/60-echo-cancel.conf"
fi

# Install systemd --user unit(s)
mkdir -p "${HOME}/.config/systemd/user"
cp deploy/ai-speaker.service "${HOME}/.config/systemd/user/ai-speaker.service"
if [ -f deploy/spotify-soloist.service ]; then
    cp deploy/spotify-soloist.service "${HOME}/.config/systemd/user/spotify-soloist.service"
fi
if [ -f deploy/spotify-soloist-update.service ] && [ -f deploy/spotify-soloist-update.timer ]; then
    cp deploy/spotify-soloist-update.service "${HOME}/.config/systemd/user/spotify-soloist-update.service"
    cp deploy/spotify-soloist-update.timer "${HOME}/.config/systemd/user/spotify-soloist-update.timer"
fi
chmod +x ops/update_soloist.sh 2>/dev/null || true
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
systemctl --user daemon-reload
systemctl --user enable ai-speaker.service
if [ -x "${HOME}/.local/bin/soloist" ]; then
    systemctl --user enable --now spotify-soloist.service || true
    systemctl --user enable --now spotify-soloist-update.timer || true
fi
sudo loginctl enable-linger "$(whoami)" || true

# Start/restart only if GEMINI_API_KEY looks configured
if grep -qE '^GEMINI_API_KEY=.+' .env && ! grep -q 'your_gemini_api_key_here' .env; then
    systemctl --user restart ai-speaker.service
    sleep 2
    systemctl --user status ai-speaker.service --no-pager -n 15 || true
else
    echo "[INFO] Skipping service start until GEMINI_API_KEY is configured in ${PI_DIR}/.env"
fi
EOF

echo "[3/4] Running hardware & module check..."
ssh "${SSH_TARGET}" "cd '${PI_DIR}' && .venv/bin/python -m ai_speaker.main --check-hw" || true

echo "[4/4] Running Post-Deploy Health Monitor..."
python3 "${SCRIPT_DIR}/ops/monitor.py" --host "${SSH_TARGET}" || true

echo "================================================================="
echo "Deploy complete."
echo "================================================================="
