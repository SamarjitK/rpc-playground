import sys
import os
import torch
import torch.distributed.rpc as rpc
from torch import nn

WORKER_ADDR = "172.28.2.10" # mercury (worker) address
PORT = "29500"

os.environ["TP_SOCKET_IFNAME"] = "eno1"
os.environ["GLOO_SOCKET_IFNAME"] = "eno1"

class RemoteModel(nn.Module):
    def forward(self, x):
        return x * 2

def shut_down(rank):
    print(f"Worker {rank} shutting down...")
    rpc.shutdown()

def run_worker(rank, world_size):
    rpc.init_rpc(
        name=f"worker{rank}",
        rank=rank,
        world_size=world_size,
        rpc_backend_options=rpc.TensorPipeRpcBackendOptions(
            init_method=f"tcp://{WORKER_ADDR}:{PORT}"
        ),
    )

    if rank == 1: # venus (coordinator)
        print("Creating remote model on worker0...")
        remote_model = rpc.remote("worker0", RemoteModel)

        result = remote_model.rpc_sync().forward(torch.tensor(10))
        print("Result from remote:", result)

        # rpc.rpc_sync("worker0",shut_down, args=(0,))

    shut_down(rank)


if __name__ == "__main__":
    rank = int(sys.argv[1])
    run_worker(rank, world_size=2)
