import sys
import os
import time
import torch
import torch.distributed.rpc as rpc
from torch import nn

WORKER_ADDR = "172.28.2.10"
PORT = "29500"

os.environ["TP_SOCKET_IFNAME"] = "eno1"
os.environ["GLOO_SOCKET_IFNAME"] = "eno1"

N_WARMUP = 50
N_ITERS = 100

class RemoteModel(nn.Module):
    def forward(self, x):
        return x * 2

def payload_latency(remote_model):
    print("Measuring latency with different sizes ...")
    sizes = [1, 1024, 1024 * 1024, 
            #  10 * 1024 * 1024
             ]
    for size in sizes:
        x = torch.ones(size)
        for _ in range(N_WARMUP):
            remote_model.rpc_sync().forward(x)
        start = time.time()
        for _ in range(N_ITERS):
            remote_model.rpc_sync().forward(x)
        latency = (time.time() - start) / N_ITERS
        size = x.element_size() * x.numel() / (1024 * 1024)
        print(f"Payload {size:.3f} MB -> {latency*1000:.3f} ms")

def throughput(remote_model):
    print("Measuring throughput ...")
    x = torch.tensor(1)
    start = time.time()
    futures = []
    for _ in range(N_ITERS):
        future = remote_model.rpc_async().forward(x)
        futures.append(future)
    for future in futures:
        future.wait()
    throughput = N_ITERS / (time.time() - start)
    print(f"Throughput: {throughput:.2f} RPC/sec")

def run_worker(rank, world_size):
    rpc.init_rpc(
        name=f"worker{rank}",
        rank=rank,
        world_size=world_size,
        rpc_backend_options=rpc.TensorPipeRpcBackendOptions(
            init_method=f"tcp://{WORKER_ADDR}:{PORT}"
        ),
    )
    if rank == 1:
        print("Creating remote model on worker0...")
        remote_model = rpc.remote("worker0", RemoteModel)
        payload_latency(remote_model)
        throughput(remote_model)

    rpc.shutdown()

if __name__ == "__main__":
    rank = int(sys.argv[1])
    run_worker(rank, world_size=2)