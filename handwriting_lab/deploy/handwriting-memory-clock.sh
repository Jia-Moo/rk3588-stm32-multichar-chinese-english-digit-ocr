#!/bin/sh
set -eu

device=/sys/class/devfreq/dmc
floor=1968000000
saved=/run/handwriting-lab-dmc-min

case "${1:-}" in
    apply)
        [ -w "$device/min_freq" ] && grep -qw "$floor" "$device/available_frequencies" || exit 0
        current=$(cat "$device/min_freq")
        [ "$current" -lt "$floor" ] || exit 0
        if [ ! -f "$saved" ]; then
            (umask 077; printf '%s\n' "$current" > "$saved")
        fi
        printf '%s\n' "$floor" > "$device/min_freq"
        ;;
    restore)
        [ -f "$saved" ] || exit 0
        read -r previous < "$saved"
        if [ "$(cat "$device/min_freq")" = "$floor" ]; then
            printf '%s\n' "$previous" > "$device/min_freq"
        fi
        rm -f -- "$saved"
        ;;
    *)
        exit 2
        ;;
esac
