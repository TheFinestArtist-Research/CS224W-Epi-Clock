# STRING-only annotation feasibility

All 15 completed E8 panels permit both inherited fixed simple bipartite rewires. This inventory used no methylation values, ages, predictions, model fitting, or current E10 outputs. It is a feasibility check, not an experiment plan or evidence of a prediction improvement.

[units.csv](units.csv) contains one row per seed/fold. [manifest.json](manifest.json) binds the source, completed E8 archives, cached annotation inputs, exact function bodies, environment and output table. [inventory.py](inventory.py) reproduces the inventory and refuses to overwrite its output files.

The exact existing `knowledge_graph(kinds=("string",), min_score=700, max_degree=10)` function builds a full graph on each inherited 2,000-CpG screen. Its directed per-node choices are made before the undirected union; only then are outside-S→S edges extracted. Consequently, final node degree can exceed ten. The existing `rewire_bipartite_outside` function makes 10E attempted swaps with seeds 70000/80000 + 1000*seed + fold. Both controls preserve every source usage and anchor degree, contain no duplicate edges, change the real graph, and differ from each other in every unit. No retry or redraw was used.

| Quantity across 15 units | Minimum | Maximum |
|---|---:|---:|
| Outside-S→S edges; one product per edge | 51 | 1,050 |
| Active S anchors | 16 | 317 |
| Unique outside sources U | 46 | 438 |
| Largest source degree within a unit | 2 | 16 |
| Largest anchor degree within a unit | 7 | 27 |
| Shared additive width A=[X_S,X_U,B] | 101 | 1,249 |
| Joint A plus one product per edge width | 152 | 2,257 |
| Fraction of STRING edges also in the raw E8 correlation graph | 0% | 3.40% |

The equal-unit mean edge-overlap fraction is 1.56%. This establishes different edge identities, not low methylation correlation, useful complementary age information, or causal regulatory interactions. STRING-only links also differ from the old union of same-gene and STRING edges, but STRING itself was already a relation in the completed typed-RGCN experiments. A new fixed-MLP product estimator would test a different use of an existing annotation family.

The largest joint width, 2,257, occurs at seed 1/fold 1 (A=1,210 plus 1,047 products); the maximum A and maximum product width occur in different units. The sparsest unit is seed 1/fold 2, with S=54 and 51 edges. These counts do not measure solver time or establish a computational budget.

STRING v12 data are CC BY 4.0 ([official licensing](https://version-12.string-db.org/cgi/access)). The CpG map and its Zhou/GENCODE source manifests already exist in the project; their explicit annotation redistribution license remains unverified. This does not prevent reading the existing internal cache for this inventory. Neither annotation data nor graph arrays were redistributed here; the saved outputs are counts and hashes.
