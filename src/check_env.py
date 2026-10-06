"""Check that the project environment works: versions, GPU, and a tiny PyG model.

Run from the ``Agent/`` folder with the project venv::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/check_env.py
"""

import platform
import sys

import torch
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


def main() -> None:
    print(f"python          {sys.version.split()[0]} ({platform.system()} {platform.release()})")
    print(f"torch           {torch.__version__} (built for CUDA {torch.version.cuda})")
    print(f"torch_geometric {torch_geometric.__version__}")
    print(f"cuda available  {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Install a CUDA build of PyTorch (cu128 or newer).")

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"gpu             {props.name}, sm_{props.major}{props.minor}, {props.total_memory / 2**30:.1f} GiB")
    print(f"arch list       {torch.cuda.get_arch_list()}")

    # 1) Dense matmul on the GPU, checked against the CPU result.
    a = torch.randn(2048, 2048)
    b = torch.randn(2048, 2048)
    err = (torch.mm(a.to(dev), b.to(dev)).cpu() - a @ b).abs().max().item()
    print(f"matmul max |gpu - cpu| = {err:.2e}")

    # 2) One GCN layer on a small random graph, forward and backward on the GPU.
    torch.manual_seed(0)
    x = torch.randn(100, 16)
    edge_index = torch.randint(0, 100, (2, 400))
    data = Data(x=x, edge_index=edge_index).to(dev)
    conv = GCNConv(16, 8).to(dev)
    out = conv(data.x, data.edge_index)
    out.sum().backward()
    print(f"GCNConv output  {tuple(out.shape)} on {out.device}, grad ok = {conv.lin.weight.grad is not None}")
    print("environment OK")


if __name__ == "__main__":
    main()
