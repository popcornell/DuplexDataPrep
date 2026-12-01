#!/bin/bash
#PBS -P gai51740
#PBS -q R9920261300
#PBS -l select=1
#PBS -v RTYPE=rt_HC
#PBS -l walltime=0:15:00
#PBS -N oy_drift
#PBS -j oe
#PBS -o /groups/gai51740/aci19134xt/openyap-relabel/logs/stream_drift.out
for s in conv_068fb2704163_a conv_8b38aea212c8_a conv_93a2067b0eca_a; do echo "== $s"
$HOME/envs/mfa/bin/python $HOME/code/openyap-relabel/scripts/stream_drift.py /groups/gai51740/aci19134xt/openyap-relabel/pilot $HOME/code/openyap-relabel/data $s; done
