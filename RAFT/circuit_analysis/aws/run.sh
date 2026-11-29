#!/bin/bash
# Runs the EAP-IG pipeline. Usage:  export HF_TOKEN=hf_...  then  bash run.sh
source ~/eapenv/bin/activate
cd "$(dirname "$0")"
python raft_eap_aws.py --adapter ~/adapter_in --calibration raft_calibration_train32.json --out ~/eap_out "$@"
