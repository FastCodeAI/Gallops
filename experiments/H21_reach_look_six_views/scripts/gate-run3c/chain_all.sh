#!/bin/bash
# Run 3C gate, one benchmark lane at a time (memory one-benchmark-at-a-time: shortest first, Bench2Drive last), 02 Dec 2026:
#   run_gate.sh (kitscenes, nuscenes, neuroncap_quick, neuroncap; navsim via run3c_nav) -> alp_run3c.sh (sg docker) -> b2d_run3c.sh
# The runs root {data.p3} had 11 GB free at launch (Run 3B's gate wrote ~5.2 GB, 4.7 of it AlpaSim): AlpaSim is skipped,
# with a LOW_DISK line, if less than 8 GB is free when its turn comes.
set -u
G={runs}/gate-run3c
free_gb() { df -BG --output=avail {data.p3} | tail -1 | tr -dc 0-9; }
echo "=== chain start $(date '+%F %T') {data.p3} free $(free_gb) GB"
bash $G/run_gate.sh
echo "=== after run_gate $(date '+%F %T') {data.p3} free $(free_gb) GB"
if [ "$(free_gb)" -ge 8 ]; then
  sg docker -c "bash $G/alp_run3c.sh"
  echo "=== after alpasim $(date '+%F %T') {data.p3} free $(free_gb) GB"
else
  echo "LOW_DISK: alpasim skipped $(date '+%F %T')"
fi
bash $G/b2d_run3c.sh
echo "=== chain done $(date '+%F %T') {data.p3} free $(free_gb) GB"
echo CHAIN_DONE
