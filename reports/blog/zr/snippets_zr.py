"""Synthetic CPU examples proposed for the zr blog; no training or research metrics."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from graphs import CorrelationGraph, random_graph_like, rewire_degree_preserving
from gnn_models import GNNClock


def fit_training_graph(x_inner_train):
    """Build shared CpG edges from already-preprocessed inner-training rows only."""
    return CorrelationGraph(threshold=0.45, max_degree=3).fit(x_inner_train)


def predict_batch(x_batch, graph):
    """Demonstrate static shared-graph batching, returning transformed-age outputs."""
    model = GNNClock(num_nodes=x_batch.shape[1], conv="gcn").eval()
    with torch.no_grad():
        output = model(x_batch, graph.edge_index_)
    return output


def make_control_models(graph):
    """Give each graph arm a fresh GCN and matching initial parameters."""
    edges = {
        "real": graph.edge_index_,
        "rewired": rewire_degree_preserving(graph.edge_index_, graph.num_nodes_, seed=7),
        "er": random_graph_like(graph.edge_index_, graph.num_nodes_, seed=7),
        "empty": torch.empty((2, 0), dtype=torch.long),
    }
    arms = {}
    for name, edge_index in edges.items():
        torch.manual_seed(7)
        arms[name] = (GNNClock(graph.num_nodes_, conv="gcn").eval(), edge_index)
    return arms


def main():
    """Check shape, symmetry, degree and pairing invariants on synthetic data."""
    rng = torch.Generator().manual_seed(7)
    # Strongly related synthetic features ensure a graph suitable for rewiring.
    latent = torch.randn(32, 1, generator=rng)
    x_train = latent + 0.05 * torch.randn(32, 8, generator=rng)
    x_batch = torch.randn(4, 8, generator=rng)
    graph = fit_training_graph(x_train)
    assert predict_batch(x_batch, graph).shape == (4,)
    arms = make_control_models(graph)
    reference = arms["real"][0].state_dict()
    degree = torch.bincount(graph.edge_index_[0], minlength=8)
    for name, (model, edges) in arms.items():
        assert edges.shape[0] == 2 and edges.dtype == torch.long
        assert all(torch.equal(reference[k], model.state_dict()[k]) for k in reference)
        pairs = set(map(tuple, edges.t().tolist()))
        assert all(a != b and (b, a) in pairs for a, b in pairs)
        if name == "rewired":
            assert torch.equal(degree, torch.bincount(edges[0], minlength=8))
        with torch.no_grad():
            assert model(x_batch, edges).shape == (4,)
    assert arms["empty"][1].shape == (2, 0)
    print("Synthetic snippets passed: shared-graph batch shape, four fresh models, paired parameters, rewired degrees, symmetric edges, empty control.")


if __name__ == "__main__":
    main()
