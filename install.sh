#!/bin/sh
# Install gate: curl -fsSL https://raw.githubusercontent.com/anunay999/gate/main/install.sh | sh
# Env: GATE_VERSION (tag, default latest), GATE_INSTALL_DIR (default ~/.local/bin).
set -eu

repo="anunay999/gate"
dir="${GATE_INSTALL_DIR:-$HOME/.local/bin}"
base="${GATE_DOWNLOAD_BASE:-https://github.com/$repo/releases}"

case "$(uname -s)" in
  Linux) os=unknown-linux-musl ;;
  Darwin) os=apple-darwin ;;
  *) echo "gate: no prebuilt binary for $(uname -s); run: cargo install --git https://github.com/$repo" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64 | amd64) arch=x86_64 ;;
  arm64 | aarch64) arch=aarch64 ;;
  *) echo "gate: no prebuilt binary for $(uname -m); run: cargo install --git https://github.com/$repo" >&2; exit 1 ;;
esac

asset="gate-$arch-$os.tar.gz"
if [ -n "${GATE_VERSION:-}" ]; then url="$base/download/$GATE_VERSION/$asset"; else url="$base/latest/download/$asset"; fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "gate: downloading $asset"
curl -fsSL "$url" -o "$tmp/$asset"
curl -fsSL "$url.sha256" -o "$tmp/$asset.sha256"

expected="$(cut -d' ' -f1 < "$tmp/$asset.sha256")"
if command -v sha256sum >/dev/null; then actual="$(sha256sum "$tmp/$asset" | cut -d' ' -f1)"
else actual="$(shasum -a 256 "$tmp/$asset" | cut -d' ' -f1)"; fi
[ "$expected" = "$actual" ] || { echo "gate: checksum mismatch for $asset" >&2; exit 1; }

tar xzf "$tmp/$asset" -C "$tmp"
mkdir -p "$dir"
mv "$tmp/gate" "$dir/gate"
chmod +x "$dir/gate"

echo "gate: installed to $dir/gate"
case ":$PATH:" in
  *":$dir:"*) ;;
  *) echo "gate: add $dir to your PATH, e.g. echo 'export PATH=\"$dir:\$PATH\"' >> ~/.profile" ;;
esac
