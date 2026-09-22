#!/bin/bash

# These variables should be modified according to the environment of the machine you are using.
# Please choose one from [local, wz, 508-shca, 508-mlnx, 811-shca]. (local = this machine, measured)

# local (this machine: 2x Hygon C86-4G 7495, 8x BW200; card->NUMA measured 2026-09-21: 0->3 1->1 2->1 3->0 4->7 5->5 6->5 7->4)
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
numa_map=(3 1 1 0 7 5 5 4)

# wz
# export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# numa_map=(0 1 2 3 4 5 6 7)

# 508-shca
# export HIP_VISIBLE_DEVICES=0,1,2,3,5,4,7,6
# numa_map=(0 1 2 3 5 4 7 6)

# 508-mlnx
# export HIP_VISIBLE_DEVICES=0,1,2,3,5,4,7,6
# corenum=`cat /proc/cpuinfo| grep "cpu cores" | uniq | awk '{print $4}'`
# if [ "${corenum}" -eq "64" ]
# then
#         numa_map=(0 3 2 1 7 4 5 6)
# else
#         numa_map=(0 2 3 5 8 6 11 9)
# fi

# 811-shca
# export HIP_VISIBLE_DEVICES=0,1,5,4,2,3,7,6
# numa_map=(0 3 7 4 2 1 5 6)

LOCAL_RANK=$1
shift

NUMA_ID=${numa_map[$LOCAL_RANK]}
numactl --cpunodebind=${NUMA_ID} --preferred=${NUMA_ID} "$@"
