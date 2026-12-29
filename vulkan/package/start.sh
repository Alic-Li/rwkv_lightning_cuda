#!/bin/sh
set -eu
dir=$(CDPATH='' cd -P -- "$(dirname -- "$0")" && pwd)
case "${1:-}" in
    --help|--version|-v) exec "$dir/rwkv_lighting_cuda" "$@" ;;
esac
if [ "$#" -gt 0 ]; then
    model=$1
    shift
    case "$model" in /*) ;; *) model=$PWD/$model ;; esac
else
    set -- "$dir"/*.pth "$dir"/*.rwkvq
    model=
    for file do
        [ -f "$file" ] || continue
        if [ -n "$model" ]; then
            echo "Multiple models found. Run ./start.sh MODEL [options]" >&2
            exit 1
        fi
        model=$file
    done
    set --
fi
if [ ! -f "$model" ]; then
    echo "Place one .pth or .rwkvq here or run ./start.sh MODEL [options]" >&2
    exit 1
fi
if [ -z "${VK_DRIVER_FILES:-}" ] && [ -f "$dir/share/vulkan/icd.d/libkosmickrisp_icd.json" ]; then
    export VK_DRIVER_FILES="$dir/share/vulkan/icd.d/libkosmickrisp_icd.json"
fi
cd "$dir"
exec ./rwkv_lighting_cuda --model-path "$model" --vocab-path rwkv_vocab_v20230424.txt "$@"
