# These variables should not be modified.
CURRENT_DIR="$( cd "$( dirname "$0" )" && pwd )"
MEGATRON_PATH=$( dirname $( dirname ${CURRENT_DIR}))
export PYTHONWARNINGS=ignore
export TOKENIZERS_PARALLELISM=false
export TORCH_CPP_LOG_LEVEL=fatal
export GLOG_minloglevel=3
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export OMP_NUM_THREADS=1
export NCCL_ALGO=Ring
export NCCL_MAX_NCHANNELS=32
export NCCL_MIN_NCHANNELS=32
export NCCL_NCHANNELS_PER_PEER=2
export NCCL_MIN_P2P_NCHANNELS=32
export NCCL_MAX_P2P_NCHANNELS=32
export NCCL_NET_GDR_LEVEL=4
export NCCL_NET_GDR_READ=1
export RCCL_SDMA_COPY_ENABLE=0
export PYTHONPATH=${MEGATRON_PATH}/Megatron-LM:$PYTHONPATH
export TRITON_HOME=/tmp

# These variables should be modified according to the environment of the machine you are using.
# Please choose one from [wz, 508-shca, 508-mlnx, 811-shca].

# ===== 4 节点集群(192.168.50.80~83, ssh 端口 2270) =====
# env.sh 经 NFS 共享、各节点 source 同一份文件, 因此按节点自动探测, 不能写死:
#   - 50 网段业务口: dcu0=ibs75, dcu1/dcu2/dcu3=ibs82 (各节点命名不一致)
#   - 各节点 ACTIVE 的 HCA 集合不同 (dcu0: mlx5_1/2/3/6, dcu1: mlx5_0/3/4/7,
#     dcu2: mlx5_0/2/4/6, dcu3: 全部), 固定编号会踩到 DOWN 口
BUS_IFNAME=$(ifconfig -a 2>/dev/null | awk '/^[a-zA-Z0-9]+:/{i=$1; sub(/:$/, "", i)} /inet 192\.168\.50\./{print i; exit}')
ACTIVE_HCAS=$(ibdev2netdev 2>/dev/null | awk '$NF=="(Up)"{printf "%s,",$1}' | sed 's/,$//')
if [[ -z "${BUS_IFNAME}" ]]; then
    echo "[env.sh] WARN: no iface with 192.168.50.x found, fallback to ibs75" >&2
    BUS_IFNAME=ibs75
fi
if [[ -z "${ACTIVE_HCAS}" ]]; then
    echo "[env.sh] WARN: ibdev2netdev found no ACTIVE HCA, fallback to full list" >&2
    ACTIVE_HCAS=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
fi
export GLOO_SOCKET_IFNAME=${BUS_IFNAME}
export NCCL_SOCKET_IFNAME=${BUS_IFNAME}
export NCCL_IB_HCA=${ACTIVE_HCAS}
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export ROCSHMEM_ALLOWED_IBV_DEVICES=${ACTIVE_HCAS}
export ROCSHMEM_HEAP_SIZE=10737418240
# 本机 GPU(BW200) 与 wz 拓扑文件(gfx936/10网卡)不符, 注释掉由 RCCL 自动探测拓扑
# export NCCL_TOPO_FILE=${MEGATRON_PATH}/requirements/topo-wz.xml
# export ROCSHMEM_TOPO_FILE_FORCE=${MEGATRON_PATH}/requirements/topo-wz.config

# 测试期打开, 用于在日志中确认 RCCL 实际使用的网卡/HCA; 验证通过后可注释掉
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=INIT,NET

# 508-shca
# module load app/rccl/shca_rdma_plugins/v8 
# module load app/rccl/tests 
# module load app/rccl/topos/default
# module load mpi/openmpi/5.0.3/gcc-8.5.0/shca_ucx-1.15.0
# export NCCL_IB_HCA=shca_0:1,shca_1:1,shca_2:1,shca_3:1
# export NCCL_PXN_DISABLE=0
# export RCCL_PXN_GPU_BALANCE=1
# export RCCL_NET_PLANE="shca_0,shca_3|shca_1,shca_2"
# export NCCL_PLUGIN_P2P=ib
# export NCCL_SOCKET_IFNAME=ib0
# export SHCA_DEBUG_MASK=0
# export SHCA_CMR_LOG_LEVEL=1
# export SHCA_SHUT_UP_FWB=0
# export NCCL_NET_PLUGIN=shca
# export UCX_IB_NUM_PATHS=1

# 508-mlnx
# module load app/rccl/tests
# module load app/rccl/topos/default
# module load mpi/hpcx/2.18.0/gcc-8.5.0/mlnx
# export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
# export NCCL_PXN_DISABLE=0
# export NCCL_NCHANNELS_PER_PEER=32
# export NCCL_MIN_P2P_NCHANNELS=32
# export NCCL_MAX_P2P_NCHANNELS=32
# export RCCL_P2P_XHCL_CHANNEL_NUM=30

# 811-shca
# module unuse /public/software/modules
# module load compiler/dtk/25.04.4
# module load mpi/hpcx/2.18.0/gcc-8.5.0/shca
# # module load app/rccl/dtk-25.04/26.01.1
# module load app/rccl/shca_rdma_plugins/v8
# module load app/rccl/tests
# module load app/miniconda3/25.11.0
# conda activate megatron_train
# export NCCL_IB_HCA=shca_0:1,shca_1:1,shca_2:1,shca_3:1
# export NCCL_PXN_DISABLE=0
# export NCCL_PLUGIN_P2P=ib
# export NCCL_SOCKET_IFNAME=eno1
# export NCCL_NET_PLUGIN=shca
# export RCCL_PXN_GPU_BALANCE=1
# export SHCA_DEBUG_MASK=0
# export SHCA_CMR_LOG_LEVEL=1
# export UCX_IB_NUM_PATHS=1
