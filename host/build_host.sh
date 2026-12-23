#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Desktop build (macOS: Homebrew vulkan-loader + MoltenVK; Linux/Windows: system loader).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/build}"
nice -n 15 cmake -S "$here" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
nice -n 15 cmake --build "$out" -j 4
echo "built: $out/mfsrv2_nodes  spv: $out/spv"
