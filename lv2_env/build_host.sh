#!/usr/bin/env bash
# Compile portable headless LV2 host shared library, isolated runner, and deterministic RNG shim.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

gcc -shared -fPIC -O2 lv2_offline_host.c -o lv2_offline_host.so.tmp -ldl -lm -lpthread
mv -f lv2_offline_host.so.tmp lv2_offline_host.so
gcc -O2 -DLV2_ISOLATED_MAIN lv2_offline_host.c -o lv2_isolated_runner.tmp -ldl -lm -lpthread
mv -f lv2_isolated_runner.tmp lv2_isolated_runner
gcc -shared -fPIC -O2 -Wl,--version-script=det_rng.map det_rng_shim.c -o libdet_rng.so.tmp
mv -f libdet_rng.so.tmp libdet_rng.so

echo "Built lv2_offline_host.so, lv2_isolated_runner, libdet_rng.so in $DIR"
