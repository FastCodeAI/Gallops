#!/usr/bin/env bash
# As run, with machine roots written as variables: DAWAM_DIR (work folder), DAWAM_NAS, PADDOCK_DAWAM (paddock
# checkout, branch mitish/dawam), PADDOCK_RUNS, PADDOCK_SITE (the queue site), GALLOPS, DRIVEJEPA_CACHE, MODEL_ENV, ALPASIM_REPO.
# Runs the cache build on 8 cores, low priority; stops it if free RAM falls under 20 GB.
cd ${DAWAM_DIR}
echo "$(date) cache start"
setsid taskset -c 8-15 nice -n 15 bash cache_full.sh > cache_full2.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  A=$(free -g | awk '/Mem:/{print $7}')
  if [ "$A" -lt 20 ]; then echo "$(date) RAM low ($A GB): stopping cache"; kill -- -$P; sleep 10; kill -9 -- -$P 2>/dev/null; break; fi
  sleep 30
done
wait $P; echo "$(date) cache exit=$?"
