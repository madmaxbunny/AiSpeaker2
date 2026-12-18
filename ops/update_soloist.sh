#!/usr/bin/env bash
# Download and install the latest official Spotify Soloist ARM64 binary
# and restart spotify-soloist.service if running.
set -euo pipefail

BIN_DIR="${HOME}/.local/bin"
URL="https://soloist-builds.spotifycdn.com/soloist_release_arm64.tar.gz"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

mkdir -p "${BIN_DIR}" "${HOME}/.local/share/soloist" "${HOME}/.cache/soloist"

echo "[soloist] Downloading latest official ARM64 build..."
curl --fail --location -sS -o "${TMP_DIR}/soloist.tar.gz" "${URL}"
tar -xzf "${TMP_DIR}/soloist.tar.gz" -C "${TMP_DIR}"

NEW_BIN="$(find "${TMP_DIR}" -type f -name 'soloist' | head -n 1)"
if [ -z "${NEW_BIN}" ]; then
    echo "[soloist] ERROR: soloist binary not found in archive" >&2
    exit 1
fi

install -m 755 "${NEW_BIN}" "${BIN_DIR}/soloist.new"
mv -f "${BIN_DIR}/soloist.new" "${BIN_DIR}/soloist"
echo "[soloist] Installed: $("${BIN_DIR}/soloist" --version)"

export XDG_RUNTIME_DIR="/run/user/$(id -u)"
if systemctl --user is-active --quiet spotify-soloist.service 2>/dev/null; then
    echo "[soloist] Restarting spotify-soloist.service..."
    systemctl --user restart spotify-soloist.service
fi
