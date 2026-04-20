# need to change IFNAME based on worker. For example:
# venus: enp44s0np0, mercury: ens3f0np0
# of course, also set correct addr and port if needed.

# to run, set correct rank and world_size on both machines. For example:
# venus: WORLD_SIZE=2 RANK=0 uv run compare_transport.py --type rpc-nccl --mode all
# mercury: WORLD_SIZE=2 RANK=1 uv run compare_transport.py --type rpc-nccl --mode all

import os
import torch
import argparse
import torch.distributed as dist
import time
import torch.distributed.rpc as rpc
from torch.distributed.rpc import TensorPipeRpcBackendOptions

ADDR = "192.168.2.11"
PORT = "29500"
IB = "mlx5_0"
IFNAME = "enp44s0np0" # venus: enp44s0np0, mercury: ens3f0np0
SIZE = 10 * 1024 * 1024 # 10 MB
ITERS = 40
WARMUP = 10

# general helpers

def print_metrics(type, mode, avg_time, bandwidth):
    print(f"[Rank 0] {type.upper()} over {mode.upper()}")
    print(f"    Avg latency: {avg_time:.6f} s")
    print(f"    Effective BW: {bandwidth:.2f} MB/s")

# RPC helpers

class RemoteModel(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.param = torch.nn.Parameter(torch.ones(size, device="cuda"))
    
    def forward(self, x):
        return self.param + x

def echo(x):
    return x

def rpc_triggered_nccl(fn=echo):
    rank = dist.get_rank()
    peer = 0 if rank == 1 else 1

    tensor = torch.ones(SIZE, device="cuda")

    if rank == 1:
        dist.recv(tensor, src=peer)
        dist.send(fn(tensor), dst=peer)

    return 0  # just a dummy return

def init_rpc():
    rank = int(os.environ["RANK"])
    args = {"name": f"worker{rank}", "rank": rank, "world_size": int(os.environ["WORLD_SIZE"])}
    rpc.init_rpc(**args)

# entry points

def run_rpc_nccl(model=False):
    rank = int(os.environ["RANK"])
    tensor = torch.ones(SIZE, device="cuda")

    # Warmup
    for _ in range(WARMUP):
        if rank == 0:
            fut = rpc.rpc_async("worker1", rpc_triggered_nccl)
            dist.send(tensor, dst=1)
            dist.recv(tensor, src=1)
            fut.wait()

    torch.cuda.synchronize()
    start = time.time()

    for _ in range(ITERS):
        if rank == 0:
            fut = rpc.rpc_async("worker1", rpc_triggered_nccl)
            dist.send(tensor, dst=1)
            dist.recv(tensor, src=1)
            fut.wait()

    torch.cuda.synchronize()
    end = time.time()

    if rank == 0:
        avg_time = (end - start) / ITERS
        bandwidth = (SIZE * 4 * 2) / (avg_time * 1024**2)
        return avg_time, bandwidth
    else:
        return None

def run_rpc():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if world_size < 2:
        raise RuntimeError("RPC test needs at least 2 ranks")

    tensor = torch.ones(SIZE)

    # Warmup
    for _ in range(WARMUP):
        if rank == 0:
            rpc.rpc_sync("worker1", echo, args=(tensor,))

    torch.cuda.synchronize()
    start = time.time()

    iters = ITERS
    for _ in range(iters):
        if rank == 0:
            rpc.rpc_sync("worker1", echo, args=(tensor,))

    torch.cuda.synchronize()
    end = time.time()

    if rank == 0:
        avg_time = (end - start) / iters
        bandwidth = SIZE * 4 / (avg_time * 1024**2)

        return avg_time, bandwidth
    else:
        return None

# =========================
# Helper: Set environment
# =========================

def set_env(mode, type, logging=False):
    if logging:
        os.environ["NCCL_DEBUG"] = "INFO"
        os.environ["TP_VERBOSE_LOGGING"] = "1"
    else:
        os.environ["NCCL_DEBUG"] = "WARN"
        os.environ["TP_VERBOSE_LOGGING"] = "0"

    os.environ["MASTER_ADDR"] = ADDR
    os.environ["MASTER_PORT"] = PORT

    if mode == "rdma":
        # RoCE / RDMA path
        os.environ["NCCL_IB_DISABLE"] = "0"
        os.environ["NCCL_IB_HCA"] = IB
        os.environ["NCCL_SOCKET_IFNAME"] = IFNAME
    elif mode == "tcp":
        # Force TCP
        os.environ["NCCL_IB_DISABLE"] = "1"
        os.environ["NCCL_NET"] = "socket"
        os.environ["NCCL_SOCKET_IFNAME"] = IFNAME

    if type == "rpc" or type == "rpc-nccl":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", IFNAME)
        os.environ.setdefault("TP_SOCKET_IFNAME", IFNAME)

# =========================
# Distributed init
# =========================
def warmup_nccl():
    rank = dist.get_rank()
    tensor = torch.zeros(1, device="cuda")
    dist.all_reduce(tensor)  # forces communicator init

def init_dist():
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=int(os.environ["WORLD_SIZE"]),
        rank=int(os.environ["RANK"])
    )
    torch.cuda.set_device(0)

# =========================
# Bandwidth test
# =========================
def run_send_recv():
    rank = dist.get_rank()
    tensor = torch.ones(SIZE, device="cuda")

    peer = 1 if rank == 0 else 0

    # Warmup
    for _ in range(WARMUP):
        if rank == 0:
            dist.send(tensor, dst=peer)
            dist.recv(tensor, src=peer)
        else:
            dist.recv(tensor, src=peer)
            dist.send(tensor, dst=peer)

    torch.cuda.synchronize()
    start = time.time()

    iters = ITERS
    for _ in range(iters):
        if rank == 0:
            dist.send(tensor, dst=peer)
            dist.recv(tensor, src=peer)
        else:
            dist.recv(tensor, src=peer)
            dist.send(tensor, dst=peer)

    torch.cuda.synchronize()
    end = time.time()

    if rank == 0:
        avg_time = (end - start) / iters
        # Round-trip: 2 transfers
        bandwidth = (SIZE * 4 * 2) / (avg_time * 1024**2)
        return avg_time, bandwidth
    else:
        return None

# =========================
# Main
# =========================
def run_trial(mode, type, logging=False, model=False):
    # types = ["nccl", "rpc", "rpc-nccl"]
    # modes = ["rdma", "tcp"]
    set_env(mode, type, logging=logging)
    metrics = None
    # regular send and receive test using NCCL backend, 
    # which will use RDMA or TCP under the hood based on env vars
    if type == "nccl":
        init_dist()
        metrics = run_send_recv()
        dist.destroy_process_group()
    # regular RPC test without NCCL 
    # (just using RPC over TCP)
    elif type == "rpc":
        init_rpc()
        metrics = run_rpc()
        rpc.shutdown()
    # RPC test that triggers NCCL operations on the remote side
    # (RPC over TCP or RDMA depending on mode)
    else:
        init_dist()
        warmup_nccl()  # ensure NCCL is initialized before timing
        init_rpc()
        metrics = run_rpc_nccl(model)
        rpc.shutdown()
        dist.destroy_process_group()
    return metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", choices=["nccl", "rpc", "rpc-nccl", "all"], default="rpc-nccl")
    parser.add_argument("--mode", choices=["rdma", "tcp", "all"], default="rdma")
    parser.add_argument("--model", choices="store_true")
    parser.add_argument("--log", action="store_true", help="Enable verbose logging for debugging")
    args = parser.parse_args()

    modes = [args.mode] if args.mode != "all" else ["rdma", "tcp"]
    types = [args.type] if args.type != "all" else ["nccl", "rpc", "rpc-nccl"]
    for mode in modes:
        for type in types:
            if mode == "rdma" and type == "rpc":
                continue
            metrics = run_trial(mode, type, logging=args.log)
            if metrics is not None:
                print_metrics(type, mode, *metrics)

if __name__ == "__main__":
    main()