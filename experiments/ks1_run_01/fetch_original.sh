#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -e upstream ]]; then echo 'upstream already exists; not overwriting'; exit 1; fi
git clone https://github.com/Zhenjunxz/quantum-gate-fusion.git upstream
git -C upstream fetch origin refs/pull/9/head:refs/remotes/origin/pr9
git -C upstream checkout --detach f62cd78
git -C upstream rev-parse HEAD
