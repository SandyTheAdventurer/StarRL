#!/bin/sh
# Wait for the matched games (starrl-diag, at most 5 hours), then train with train.toml.
n=0
while systemctl --user is-active -q starrl-diag; do
    sleep 20; n=$((n + 1))
    [ "$n" -gt 900 ] && systemctl --user stop starrl-diag
done
echo "matched games over at $(date), starting training"
exec /usr/bin/python3 train.py
