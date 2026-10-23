"""Check that the project environment works: versions, GPU, and a tiny PyG model.

Without an NVIDIA GPU (e.g. a Mac or a CPU-only Colab) it prints a warning and
runs the checks on the CPU. The code never uses Apple's MPS: it needs float64.
With ``--require-cuda``, or the environment variable ``CS224W_REQUIRE_CUDA=1``, a missing
GPU is an error. The variable also makes the scripts that take their device from
``config.default_device`` stop instead of using the CPU: ``train_gnn.py``,
``baseline_elasticnet.py``, ``sample_quantiles.py`` and ``enet_gpu.ElasticNetCVGPU``.
Other scripts still fall back to the CPU.

Run from the repo root with the project environment::

    python src/check_env.py
    python src/check_env.py --require-cuda   # exit with an error if CUDA is not available
"""

import argparse
import platform
import sys

import torch
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from config import cuda_required, default_device


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--require-cuda", action="store_true",
                    help="exit with an error if CUDA is not available (same as CS224W_REQUIRE_CUDA=1)")
    args = ap.parse_args(argv)

    print(f"python          {sys.version.split()[0]} ({platform.system()} {platform.release()})")
    print(f"torch           {torch.__version__} (built for CUDA {torch.version.cuda})")
    print(f"torch_geometric {torch_geometric.__version__}")
    print(f"cuda available  {torch.cuda.is_available()}")
    if (args.require_cuda or cuda_required()) and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available (--require-cuda or CS224W_REQUIRE_CUDA=1). Install a CUDA build "
                         "of PyTorch (cu128 or newer), and check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
    dev = torch.device(default_device())
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        print(f"gpu             {props.name}, sm_{props.major}{props.minor}, {props.total_memory / 2**30:.1f} GiB")
        print(f"arch list       {torch.cuda.get_arch_list()}")
    else:
        print("WARNING: CUDA is not available, so the checks run on the CPU. The scripts then use the CPU too "
              "(--device cpu): this works, but GNN training is much slower. With an NVIDIA GPU, install a "
              "CUDA build of PyTorch (cu128 or newer).")

    # 1) Dense matmul on the GPU, checked against the CPU result.
    if dev.type == "cuda":
        a = torch.randn(2048, 2048)
        b = torch.randn(2048, 2048)
        err = (torch.mm(a.to(dev), b.to(dev)).cpu() - a @ b).abs().max().item()
        print(f"matmul max |gpu - cpu| = {err:.2e}")

    # 2) One GCN layer on a small random graph, forward and backward on the device.
    torch.manual_seed(0)
    x = torch.randn(100, 16)
    edge_index = torch.randint(0, 100, (2, 400))
    data = Data(x=x, edge_index=edge_index).to(dev)
    conv = GCNConv(16, 8).to(dev)
    out = conv(data.x, data.edge_index)
    out.sum().backward()
    print(f"GCNConv output  {tuple(out.shape)} on {out.device}, grad ok = {conv.lin.weight.grad is not None}")
    print("environment OK" if dev.type == "cuda" else "environment OK (CPU only)")


if __name__ == "__main__":
    main()
