# MPICH Debugging Notes

## Single-Node
```
$ srun --mpi=pmi2 --time 00:10:00 --pty  --gpus-per-node 2 --nodes 1 --tasks-per-node 2 --cpus-per-task 7 --partition dev-g singularity run --env MPICH_GPU_PATH_DEBUG=1 --env MAP_HIP_TO_ROCR_VISIBLE_DEVICES=1 --env ROCR_USE_SLURM_LOCALID=1 lumi-multitorch-debug-u24r70f21m50t210-20260521_00001.sif /usr/libexec/osu-micro-benchmarks/mpi/pt2pt/osu_bw -m 8388608:8388608 -d rocm D D > test-run-1.out

$ head -10 test-run-1.out
[MPICH_GPU_PATH][rank=0] SHM IPC start remote_rank=1 count=8 msg_hdr_sz=48
[MPICH_GPU_PATH][rank=0] SHM IPC after GPU probe ipc_type=0
[MPICH_GPU_PATH][rank=0] SHM IPC after XPMEM probe ipc_type=0
[MPICH_GPU_PATH][rank=0] SHM IPC after CMA probe ipc_type=0
[MPICH_GPU_PATH][rank=0] SHM IPC final ipc_type=0
[MPICH_GPU_PATH][rank=0] SHM IPC start remote_rank=1 count=29 msg_hdr_sz=48
[MPICH_GPU_PATH][rank=0] SHM IPC after GPU probe ipc_type=0
[MPICH_GPU_PATH][rank=0] SHM IPC after XPMEM probe ipc_type=0
[MPICH_GPU_PATH][rank=0] SHM IPC after CMA probe ipc_type=0
[MPICH_GPU_PATH][rank=0] SHM IPC final ipc_type=0

$ tail -10 test-run-1.out
[MPICH_GPU_PATH][rank=0] SHM IPC start remote_rank=1 count=8388608 msg_hdr_sz=48
[MPICH_GPU_PATH][rank=0] SHM IPC after GPU probe ipc_type=4
[MPICH_GPU_PATH][rank=0] SHM IPC final ipc_type=4
[MPICH_GPU_PATH][rank=0] SHM IPC start remote_rank=1 count=8388608 msg_hdr_sz=48
[MPICH_GPU_PATH][rank=0] SHM IPC after GPU probe ipc_type=4
[MPICH_GPU_PATH][rank=0] SHM IPC final ipc_type=4
[MPICH_GPU_PATH][rank=0] SHM IPC start remote_rank=1 count=8388608 msg_hdr_sz=48
[MPICH_GPU_PATH][rank=0] SHM IPC after GPU probe ipc_type=4
[MPICH_GPU_PATH][rank=0] SHM IPC final ipc_type=4
8388608            124238.98
```

From ipc_pre.h:
```
MPIDI_IPCI_TYPE__NONE  = 0
MPIDI_IPCI_TYPE__SKIP  = 1
MPIDI_IPCI_TYPE__XPMEM = 2
MPIDI_IPCI_TYPE__CMA   = 3
MPIDI_IPCI_TYPE__GPU   = 4
```
- ipc_type=4 means GPU IPC is selected.


## Dual-Node
```
$ srun --mpi=pmi2 --time 00:10:00 --pty  --gpus-per-node 1 --nodes 2 --tasks-per-node 1 --cpus-per-task 7 --partition dev-g singularity run --env MAP_HIP_TO_ROCR_VISIBLE_DEVICES=1 --env ROCR_USE_SLURM_LOCALID=1 --env MPICH_GPU_PATH_DEBUG=1 lumi-multitorch-debug-u24r70f21m50t210-20260521_00001.sif /usr/libexec/osu-micro-benchmarks/mpi/pt2pt/osu_bw -m 8388608:8388608 -d rocm  D D' > test-run-2.out

$ grep -v -P 'OFI mr_regattr ptr|OFI send size' test-run-2.out | tail -4
[MPICH_GPU_PATH][rank=0] OFI recv size=1 dt_contig=1 is_dev=1 strict_dev=1 hmem=1 mr_hmem=1 rdma_thresh=0 register_mem=1 force_gpu_pack=0
[MPICH_GPU_PATH][rank=0] OFI recv size=1 dt_contig=1 is_dev=1 strict_dev=1 hmem=1 mr_hmem=1 rdma_thresh=0 register_mem=1 force_gpu_pack=0
[MPICH_GPU_PATH][rank=0] OFI recv size=1 dt_contig=1 is_dev=1 strict_dev=1 hmem=1 mr_hmem=1 rdma_thresh=0 register_mem=1 force_gpu_pack=0
8388608             24247.83

$ grep -c -P 'OFI mr_regattr ptr|OFI send size' test-run-2.out
2838

$ grep -P 'OFI mr_regattr ptr|OFI send size' test-run-2.out | tail -4
[MPICH_GPU_PATH][rank=0] OFI mr_regattr ptr=0x152508800000 size=8388608 strict_dev=1 iface=0 ctx=0 hmem=1 mr_hmem=1
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=1 mr_hmem=1 rdma_thresh=0 need_pack=0 need_mr=1
[MPICH_GPU_PATH][rank=0] OFI mr_regattr ptr=0x152508800000 size=8388608 strict_dev=1 iface=0 ctx=0 hmem=1 mr_hmem=1
[MPICH_GPU_PATH][rank=0] OFI mr_regattr ptr=0x1524ff400000 size=1 strict_dev=1 iface=0 ctx=0 hmem=1 mr_hmem=1
```


- Buffer is recognized as as GPU memory (is_dev=1, strict_dev=1)
- MR path is chosen (need_pack=0, need_mr=1)
- fi_mr_regattr called, iface=0 selected, which corresponds to FI_HMEM_SYSTEM

OFI MR registration path is taken, but device pointer is registred as FI_HMEM_SYSTEM. FI_HMEM_ROCR branch has "FIXME" in the code.

Near line-rate performance still achieved, so it seems like libfabric / cxi provider is dealing with this gracefully.

It is not clear if anything can be gained by changing the registration type or if changing it would lead to other issues.


## Dual-Node MPIR_CVAR_CH4_OFI_ENABLE_HMEM=0

srun --mpi=pmi2 --time 00:10:00 --pty  --gpus-per-node 1 --nodes 2 --tasks-per-node 1 --cpus-per-task 7 --account project_462001005 --partition dev-g singularity run --env MPICH_GPU_PATH_DEBUG=1 --env MPIR_CVAR_CH4_OFI_ENABLE_HMEM=0 --env MAP_HIP_TO_ROCR_VISIBLE_DEVICES=1 --env ROCR_USE_SLURM_LOCALID=1 lumi-multitorch-debug-u24r70f21m50t210-20260521_00001.sif /usr/libexec/osu-micro-benchmarks/mpi/pt2pt/osu_bw -m 8388608:8388608 -d rocm  D D > test-run-3.out

```
$ head test-run-3.out

# OSU MPI-ROCM Bandwidth Test v7.5.2
# Datatype: MPI_CHAR.
# Size      Bandwidth (MB/s)
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0

i$ tail test-run-3.out
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI send size=8388608 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 need_pack=1 need_mr=0
[MPICH_GPU_PATH][rank=0] OFI recv size=1 dt_contig=1 is_dev=1 strict_dev=1 hmem=0 mr_hmem=1 rdma_thresh=0 register_mem=0 force_gpu_pack=1
8388608              2299.30
```

- Pointer recognized as GPU memory (is_dev=1, strict_dev=1)
- With OFI HMEM disabled:
  - send path has need_pack=1, need_mr=0, register_mem=0
  - recv path shows gpu pack: force_gpu_pack=1
- Performance collapses
