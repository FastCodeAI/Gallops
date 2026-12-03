#!/bin/bash
# Run 3C data indexes in order; each step under the 10 GB PSS cap; stops at the first step whose log lacks its done marker.
cd {runs}/run3c/data
step() {  # name marker args...
  local name=$1 marker=$2; shift 2
  CAP_GB=10 RUN_CWD={runs}/run3c/data {runs}/run3b/capped_pss.sh build_index.py "$@" > logs/idx_$name.log 2>&1
  grep -q "$marker" logs/idx_$name.log || { echo "STEP FAILED $name"; exit 1; }
  echo "$(date +%T) done $name"
}
# step scenes_train SCENES scenes train
# step scenes_heldout SCENES scenes heldout
# step extract_navsim EXTRACT extract navsim
# step extract_lead EXTRACT extract lead
step calib CALIB_DONE calib
step epdms EPDMS_DONE epdms
step rules_navsim RULES_DONE rules navsim
step rules_lead RULES_DONE rules lead
step report rule \
  report
echo INDEX_ALL_DONE
