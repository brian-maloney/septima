#!/usr/bin/env bash
# Downloads the ONNX Runtime shared library for the current (or given)
# platform straight from the upstream onnxruntime GitHub release, and places
# it at the path internal/ortlib's go:embed directives expect
# (internal/ortlib/lib/<dest_name>). Skips the download if that file is
# already present.
#
# If the GitHub download fails, falls back to the official `onnxruntime`
# wheel on PyPI for the same version: each platform wheel ships the same
# standalone C-API library (onnxruntime/capi/libonnxruntime.*, or
# onnxruntime.dll), with no dependency on the Python bindings. The wheel is
# checked against the sha256 PyPI publishes for it. This keeps CI and
# releases working when the upstream GitHub repo/releases are unavailable.
# Needs python3 (or python) to read PyPI's JSON index. Zip archives are
# extracted with unzip, or with Python where unzip isn't installed (GitHub's
# Windows runner images don't reliably have it).
#
# SEPTIMA_ORTLIB_SOURCE=github|pypi forces a single source (default: try
# github, then pypi).
#
# Usage: scripts/fetch-ortlib.sh [GOOS] [GOARCH]
# Defaults to `go env GOOS`/`go env GOARCH`, i.e. the host platform — the
# right choice for local dev and for CI jobs that build natively (this repo
# never cross-compiles). Prints the resolved destination path to stdout;
# all other output goes to stderr, so callers can do:
#   path="$(scripts/fetch-ortlib.sh)"
#
# Bumping the ONNX Runtime version requires updating both the `version`
# variable below and the //go:embed paths in internal/ortlib/lib_*.go —
# they must name the same file.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest_dir="$repo_root/internal/ortlib/lib"
version="1.31.0"

goos="${1:-$(go env GOOS)}"
goarch="${2:-$(go env GOARCH)}"

case "$goos/$goarch" in
  darwin/arm64)
    asset="onnxruntime-osx-arm64-$version.tgz"
    inner_dir="onnxruntime-osx-arm64-$version"
    inner_lib="lib/libonnxruntime.$version.dylib"
    dest_name="libonnxruntime-darwin-arm64-$version.dylib"
    wheel_plat="macosx_[0-9_]+_arm64"
    wheel_lib="onnxruntime/capi/libonnxruntime.$version.dylib"
    ;;
  linux/amd64)
    asset="onnxruntime-linux-x64-$version.tgz"
    inner_dir="onnxruntime-linux-x64-$version"
    inner_lib="lib/libonnxruntime.so.$version"
    dest_name="libonnxruntime-linux-amd64-$version.so"
    wheel_plat="manylinux_[0-9_]+_x86_64"
    wheel_lib="onnxruntime/capi/libonnxruntime.so.$version"
    ;;
  linux/arm64)
    asset="onnxruntime-linux-aarch64-$version.tgz"
    inner_dir="onnxruntime-linux-aarch64-$version"
    inner_lib="lib/libonnxruntime.so.$version"
    dest_name="libonnxruntime-linux-arm64-$version.so"
    wheel_plat="manylinux_[0-9_]+_aarch64"
    wheel_lib="onnxruntime/capi/libonnxruntime.so.$version"
    ;;
  windows/amd64)
    asset="onnxruntime-win-x64-$version.zip"
    inner_dir="onnxruntime-win-x64-$version"
    inner_lib="lib/onnxruntime.dll"
    dest_name="onnxruntime-windows-amd64-$version.dll"
    wheel_plat="win_amd64"
    wheel_lib="onnxruntime/capi/onnxruntime.dll"
    ;;
  *)
    echo "fetch-ortlib: no embedded ONNX Runtime build for $goos/$goarch — cmd/septima falls back to on-disk/SEPTIMA_ORT_LIB discovery on this platform, nothing to do" >&2
    exit 0
    ;;
esac

dest="$dest_dir/$dest_name"
if [[ -f "$dest" ]]; then
  echo "fetch-ortlib: $dest_name already present" >&2
  echo "$dest"
  exit 0
fi

mkdir -p "$dest_dir"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

# extract_zip ARCHIVE MEMBER DEST_DIR
extract_zip() {
  if command -v unzip >/dev/null 2>&1; then
    unzip -q -o "$1" "$2" -d "$3"
    return
  fi
  local py
  py="$(command -v python3 || command -v python)" || {
    echo "fetch-ortlib: extracting ${1##*/} needs unzip, python3 or python on PATH" >&2
    return 1
  }
  "$py" -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract(sys.argv[2], sys.argv[3])' "$1" "$2" "$3"
}

# Each fetcher writes the library to "$work/lib" and returns non-zero on any
# failure. (They're called from `if` conditions, where `set -e` is inactive,
# so every step checks its own status.)
fetch_github() {
  local url="https://github.com/microsoft/onnxruntime/releases/download/v$version/$asset"
  echo "fetch-ortlib: downloading $asset for $goos/$goarch from GitHub" >&2
  curl -fsSL -o "$work/$asset" "$url" || return 1
  case "$asset" in
    *.tgz) tar xzf "$work/$asset" -C "$work" || return 1 ;;
    *.zip) extract_zip "$work/$asset" "$inner_dir/$inner_lib" "$work" || return 1 ;;
  esac
  cp "$work/$inner_dir/$inner_lib" "$work/lib"
}

fetch_pypi() {
  local py
  py="$(command -v python3 || command -v python)" || {
    echo "fetch-ortlib: PyPI fallback needs python3 or python on PATH" >&2
    return 1
  }
  echo "fetch-ortlib: looking up onnxruntime $version wheel for $goos/$goarch on PyPI" >&2
  curl -fsSL -o "$work/pypi.json" "https://pypi.org/pypi/onnxruntime/$version/json" || return 1
  # Any CPython wheel for the platform carries the same C-API library; skip
  # free-threaded (cpXYt) builds and take the newest remaining one.
  local pick wheel_url wheel_sha
  pick="$("$py" - "$work/pypi.json" "$wheel_plat" <<'PY'
import json, re, sys
data = json.load(open(sys.argv[1]))
rx = re.compile(r"-cp(\d+)-cp\d+-" + sys.argv[2] + r"\.whl$")
best = None
for u in data["urls"]:
    m = rx.search(u["filename"])
    if m and (best is None or int(m.group(1)) > best[0]):
        best = (int(m.group(1)), u["url"], u["digests"]["sha256"])
if best:
    print(best[1], best[2])
PY
)" || return 1
  if [[ -z "$pick" ]]; then
    echo "fetch-ortlib: no onnxruntime $version wheel on PyPI matches $wheel_plat" >&2
    return 1
  fi
  read -r wheel_url wheel_sha <<<"$pick"
  echo "fetch-ortlib: downloading ${wheel_url##*/}" >&2
  curl -fsSL -o "$work/ort.whl" "$wheel_url" || return 1
  local got
  got="$(sha256_of "$work/ort.whl")"
  if [[ "$got" != "$wheel_sha" ]]; then
    echo "fetch-ortlib: sha256 mismatch for ${wheel_url##*/} (got $got, PyPI says $wheel_sha)" >&2
    return 1
  fi
  extract_zip "$work/ort.whl" "$wheel_lib" "$work/wheel" || return 1
  cp "$work/wheel/$wheel_lib" "$work/lib"
}

source="${SEPTIMA_ORTLIB_SOURCE:-auto}"
case "$source" in
  github) fetch_github || { echo "fetch-ortlib: GitHub download failed" >&2; exit 1; } ;;
  pypi)   fetch_pypi   || { echo "fetch-ortlib: PyPI download failed" >&2; exit 1; } ;;
  auto)
    if ! fetch_github; then
      echo "fetch-ortlib: GitHub download failed, falling back to PyPI" >&2
      fetch_pypi || { echo "fetch-ortlib: PyPI fallback failed too" >&2; exit 1; }
    fi
    ;;
  *) echo "fetch-ortlib: SEPTIMA_ORTLIB_SOURCE must be github, pypi or unset (got '$source')" >&2; exit 1 ;;
esac

cp "$work/lib" "$dest"
echo "fetch-ortlib: wrote $dest" >&2
echo "$dest"
