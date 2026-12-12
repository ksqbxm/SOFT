#!/usr/bin/env bash
# Run once per node, before the diagnostic job, in the worker PID namespace.
set -euo pipefail
lib=${1:?usage: bash probe_rccl_first_collective.sh /absolute/librccl.so exact_native_init_or_transport_symbol [...]}
shift
lib=$(realpath "$lib")
[[ -f "$lib" && "$lib" =~ ^/[[:alnum:]_./+-]+$ && $# -gt 0 ]] || exit 2
symbols=$(nm --defined-only --format=posix "$lib" 2>/dev/null || true)
exports=$(nm -D --defined-only --format=posix "$lib")
program=$(mktemp)
trap 'rm -f "$program"' EXIT
add_pair() {
    local sym=$1 comm=$2 count=${3:-0} dtype=${4:-0}
    printf 'uprobe:%s:%s { printf("begin %%llu %%d %%d %s 0x%%lx %%llu %%d\\n", nsecs(monotonic), pid, tid, %s, %s, %s); }\n' \
        "$lib" "$sym" "$sym" "$comm" "$count" "$dtype" >> "$program"
    printf 'uretprobe:%s:%s { printf("end %%llu %%d %%d %s\\n", nsecs(monotonic), pid, tid); }\n' \
        "$lib" "$sym" "$sym" >> "$program"
}
# ncclReduce has a seventh integer/pointer argument. At function entry
# x86_64 SysV uses the first stack slot after the return address; AArch64 uses x6.
case "$(uname -m)" in
    x86_64) reduce_comm='*uptr((uint64 *)(reg("sp") + 8))' ;;
    aarch64) reduce_comm='reg("x6")' ;;
    *) reduce_comm=0 ;;
esac
for op in ncclAllReduce ncclReduceScatter ncclAllGather ncclBroadcast ncclReduce ncclSend ncclRecv; do
    case "$op" in
        ncclReduce) comm=$reduce_comm ;;
        ncclAllReduce|ncclReduceScatter|ncclBroadcast) comm=arg5 ;;
        ncclAllGather|ncclSend|ncclRecv) comm=arg4 ;;
    esac
    count=arg2 dtype=arg3
    case "$op" in ncclSend|ncclRecv) count=arg1 dtype=arg2 ;; esac
    add_pair "$op" "$comm" "$count" "$dtype"
done
add_pair ncclGroupStart 0
add_pair ncclGroupEnd 0
# All Rank variants return the communicator via ncclComm_t *newcomm (arg0).
# Keep separate slots by symbol: one exported initializer may call another.
for init in ncclCommInitRank ncclCommInitRankConfig ncclCommInitRankScalable; do
    if awk -v s="$init" '$1==s {found=1} END {exit !found}' <<< "$exports"; then
        printf 'uprobe:%s:%s { @%s[tid] = arg0; printf("begin %%llu %%d %%d %s 0\\n", nsecs(monotonic), pid, tid); }\n' \
            "$lib" "$init" "$init" "$init" >> "$program"
        printf 'uretprobe:%s:%s { $slot = @%s[tid]; $comm = (uint64)0; if (retval == 0 && $slot != 0) { $comm = *uptr((uint64 *)$slot); } printf("end %%llu %%d %%d %s 0x%%lx %%d\\n", nsecs(monotonic), pid, tid, $comm, retval); delete(@%s[tid]); }\n' \
            "$lib" "$init" "$init" "$init" "$init" >> "$program"
    fi
done
for symbol in "$@"; do
    case "$symbol" in ncclCommInitRank|ncclCommInitRankConfig|ncclCommInitRankScalable) continue ;; esac
    [[ "$symbol" =~ ^[[:alnum:]_.$]+$ ]] || exit 2
    if ! awk -v s="$symbol" '$1==s {found=1} END {exit !found}' <<< "$symbols
$exports"; then
        echo "missing native symbol: $symbol" >&2
        exit 1
    fi
    add_pair "$symbol" 0
done
echo "host=$(hostname) lib=$lib clock=monotonic_ns" >&2
bpftrace "$program"
