import sys
import os
from contextlib import contextmanager
import torch
import torch.distributed.rpc as rpc
from torch import nn
import torch.cuda as cuda

WORKER_ADDR = "172.28.2.10" # mercury (worker) address
PORT = "29500"

os.environ["TP_SOCKET_IFNAME"] = "eno1"
os.environ["GLOO_SOCKET_IFNAME"] = "eno1"
os.environ["TP_VERBOSE_LOGGING"] = "1"
os.environ["TORCH_CPP_LOG_LEVEL"] = "INFO"

def _nvtx_enabled(device):
    return device.type == "cuda" and cuda.is_available()


@contextmanager
def nvtx_range(message, device):
    if _nvtx_enabled(device):
        cuda.nvtx.range_push(message)
        try:
            yield
        finally:
            cuda.nvtx.range_pop()
    else:
        yield

def nvtx_mark(message, device):
    if _nvtx_enabled(device):
        cuda.nvtx.mark(message)

class RemoteModel(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x):
        with nvtx_range("rpc_app/remote_model_forward", x.device):
            return (x * 2).to(self.device)

def run_worker(rank, world_size, device):
    options = rpc.TensorPipeRpcBackendOptions(
        init_method=f"tcp://{WORKER_ADDR}:{PORT}",
        device_maps={"worker0": {0:0}, "worker1": {0:0}},
        devices=[torch.device(f"cuda:0")]
    )
    rpc.init_rpc(
        name=f"worker{rank}",
        rank=rank,
        world_size=world_size,
        rpc_backend_options=options
    )

    if rank == 1: # venus (coordinator)
        print("Creating remote model on worker0...")
        with nvtx_range("rpc_app/create_remote_model", device):
            remote_model = rpc.remote("worker0", RemoteModel, args=(device,))

        with nvtx_range("rpc_app/prepare_input_tensor", device):
            rpc_input = torch.tensor(10, device=device)

        nvtx_mark("rpc_app/rpc_sync_forward_start", device)
        with nvtx_range("rpc_app/rpc_sync_forward", device):
            result = remote_model.rpc_sync().forward(rpc_input)
        nvtx_mark("rpc_app/rpc_sync_forward_end", device)
        print("Result from remote:", result)
    
    rpc.shutdown()


if __name__ == "__main__":
    rank = int(sys.argv[1])
    if cuda.is_available():
        device = torch.device("cuda")
    run_worker(rank, world_size=2, device=device)
