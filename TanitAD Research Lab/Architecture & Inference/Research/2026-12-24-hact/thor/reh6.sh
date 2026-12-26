#!/bin/bash
# the way after training, on R1 with a stand-in: encode as the run's own encoder, picks, guard, navtest reader in rehearsal
cd /home/nvidia/hact; . ./env.sh; export OMP_NUM_THREADS=3; T=$H/tree_dev7/stack/scripts; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; W2=$H/work2; export PYTHONPATH=$H/tree_dev7/stack
rm -rf /home/nvidia/hact/work_ntr/p2 && rm -f work_ntr/in2_nts0.npz work_ntr/in2_nts1.npz && mv work_ntr/two/p2 work_ntr/two/in2_nts0.npz work_ntr/two/in2_nts1.npz work_ntr/ && rmdir work_ntr/two && echo two pictures again
CUDA_VISIBLE_DEVICES= $PY mk_stand.py | tail -1
$PY $T/hact2_data.py feats --out $W2/p_r1_Tz0 --weights $ENC --tap 14 --eyes runs2/Tz0/final.pt --r1 | tail -1
$PY $T/hact2_read.py infer --run runs2/Tz0 --pack $W2/pack2_r1s0.npz --cells $W2/p_r1_Tz0/cells.npy --out $W2/infer/Tz0_r1s0.npz | tail -1
echo "guards:"; $PY $T/hact2_read.py infer --run runs2/Tz0 --pack $W2/pack2_r1s0.npz --cells $W2/p_r1/cells.npy --out /tmp/no.npz 2>&1 | tail -1; $PY $T/hact2_read.py infer --run runs2/Ma0 --pack $W2/pack2_r1s0.npz --cells $W2/p_r1_Tz0/cells.npy --out /tmp/no.npz 2>&1 | tail -1
cp $W2/infer/Ra0_d.npz $W2/infer/Tz0_d.npz
sed "s#tree_\$(cut -c1-12 \$H/COMMIT)#tree_dev7#" new6/nt2_prep.sh > new6/p.sh; sed "s#tree_\$(cut -c1-12 \$H/COMMIT)#tree_dev7#; s#\$H/nt2_bar3.py#\$H/new6/nt2_bar3.py#; s#\$H/nt2_table.py#\$H/new6/nt2_table.py#" new6/nt2_read.sh > new6/r.sh; cp nt2_forms.sh new6/
export NT_REHEARSAL=1; bash new6/p.sh eyes:Tz0 packs && bash new6/r.sh Tz0 Ma0 | cut -c1-420; echo REH6_DONE
