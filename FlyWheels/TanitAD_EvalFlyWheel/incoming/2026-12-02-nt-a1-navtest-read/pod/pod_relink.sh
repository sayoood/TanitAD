#!/bin/bash
# pod_relink.sh -- idempotent: (re)creates the pod-local files the B_POD rolls need that are NOT in the Thor transfer list (findings F4-F6, NOTES.md).
# /home on the pod is container-local (lost on a pod RESTART), /workspace is the volume: the real bytes live under /workspace/r8ns/x2x3kit/extra,
# /home/nvidia/{data,refcv8_run/launch_tree} are symlinks to them, the HF cache for timm/resnet101.a1_in1k is re-downloaded (public, 179 MB).
# Creates only; never deletes or replaces an existing path.  Bytes are the Thor bytes (sha256 in NOTES.md).
set -u
E=/workspace/r8ns/x2x3kit/extra
mkdir -p /home/nvidia /home/nvidia/refcv8_run
[ -e /home/nvidia/data ] || { [ -d $E/data ] && ln -s $E/data /home/nvidia/data && echo "linked /home/nvidia/data"; }
[ -e /home/nvidia/refcv8_run/launch_tree ] || { ln -s /workspace/r8ns/code/tree /home/nvidia/refcv8_run/launch_tree && echo "linked refcv8_run/launch_tree"; }
[ -d /workspace/venvs/tanitad-edge/lib/python3.12/site-packages/scipy ] || echo "MISSING scipy overlay target: uv pip install --python /workspace/venvs/tanitad-train/bin/python --target /workspace/venvs/tanitad-edge/lib/python3.12/site-packages --no-deps scipy==1.18.0"
if [ ! -d /root/.cache/huggingface/hub/models--timm--resnet101.a1_in1k/snapshots ]; then
  env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_HUB_DISABLE_XET=1 /home/nvidia/venvs/tanitad-train/bin/python -c 'from huggingface_hub import snapshot_download as s; print(s("timm/resnet101.a1_in1k"))'
fi
for f in data/anchors/refc_anchors_6s_v0cond_alat_117.pt data/refcv8_train4572_eval139_extrinsics.json data/refcv8/nav_compliance_tau_train4572.json data/refcv7/map_hires_class_weights_train_100x30.json; do
  [ -s /home/nvidia/$f ] && echo "OK /home/nvidia/$f" || echo "MISSING /home/nvidia/$f"; done
[ -s /home/nvidia/refcv8_run/launch_tree/stack/tanitad/configs/refcv8_join_label_defects_train4572.json ] && echo "OK join_label_defects" || echo "MISSING join_label_defects"
