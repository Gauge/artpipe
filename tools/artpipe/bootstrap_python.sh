# Called only when art could not find a supported interpreter.
bootstrap_python() {
    if [[ ! -t 0 || ! -t 1 ]]; then
        echo 'Guided setup needs an interactive terminal; use ./art setup for JSON.'
        exit 1
    fi
    if [[ "$(uname -sm)" != 'Linux x86_64' ]] || ! command -v curl >/dev/null ||
        ! command -v tar >/dev/null || ! command -v sha256sum >/dev/null; then
        echo 'Install Python 3.11.4 or newer, then run ./art setup --guided again.'
        exit 1
    fi
    local version url bytes digest answer cache archive temp home free_kib
    # Read only the Linux Python archive record from the shipped lock.
    mapfile -t pin < <(awk '
        /^  "archives": \{/ { linux = 1 }
        linux && /^    "python": \{/ { inside = 1; next }
        inside && /}/ { exit }
        inside && /"(version|url|bytes|sha256)"/ { gsub(/^[^:]*:[[:space:]]*"?|"?[,]?$/, ""); print }
    ' "$ROOT/setup.lock.json")
    version="${pin[0]}" url="${pin[1]}" bytes="${pin[2]}" digest="${pin[3]}"
    if [[ ! "$bytes" =~ ^[0-9]+$ || ! "$digest" =~ ^[a-f0-9]{64}$ ]]; then
        echo 'The Python pin is missing or invalid; restore setup.lock.json.'
        exit 1
    fi
    free_kib="$(df -Pk "$ROOT" | awk 'NR == 2 {print $4}')"
    if [[ ! "$free_kib" =~ ^[0-9]+$ ]] || (( free_kib < 204800 )); then
        echo 'Free at least 200 MiB in this folder to install Python.'
        exit 1
    fi
    home="$ROOT/data/artpipe/comfy/python"
    python="$home/cpython-$version-linux-x86_64-gnu/bin/python3.12"
    while true; do
        printf 'Download Python %s (%s bytes) into this folder? [yes] ' "$version" "$bytes"
        IFS= read -r answer || { echo 'Setup stopped; run setup --guided again to continue.'; exit 130; }
        case "${answer,,}" in
            ''|yes) break ;;
            no) exit 1 ;;
            *) echo 'Enter yes or no.' ;;
        esac
    done
    trap 'echo "Setup stopped; run setup --guided again to continue."; exit 130' INT
    cache="$ROOT/data/artpipe/cache/setup"
    mkdir -p "$cache" "$home"
    archive="$cache/python-$version"
    if [[ ! -f "$archive" ]]; then
        curl -fL -sS --continue-at - --output "$archive.part" "$url" || {
            echo 'Could not download Python; run setup --guided again to continue.'
            exit 1
        }
        mv -n "$archive.part" "$archive"
    fi
    if [[ "$(wc -c < "$archive")" != "$bytes" ]] || ! printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --status; then
        echo 'The Python download did not match its pin; move the archive aside and run setup --guided again.'
        exit 1
    fi
    temp="$(mktemp -d "$home/.python-XXXXXXXX")"
    tar -xzf "$archive" -C "$temp"
    "$temp/python/bin/python3.12" -I -V >/dev/null
    mv -T -n "$temp/python" "${python%/bin/python3.12}"
    "$python" -I -B -c '
import sys
from pathlib import Path
root, archive = map(Path, sys.argv[1:])
sys.path.insert(0, str(root / "tools/artpipe"))
from setup_runtime import pins
from setup_tools import record_archive
record_archive(root, "python", pins()["archives"]["python"], archive)
' "$ROOT" "$archive"
    trap - INT
}
