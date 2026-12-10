# RI-04-D compact signed-GNN development experiment

## Status and scope

The fitting-only graph diagnostic and model prototype are implemented and tested. Training, checkpoint recovery and final study registration remain to be implemented and verified. No RI-04-D age-prediction outcome has been computed. This document is an implementation design, not evidence that the proposed fit queue has started.

This is a late exploratory implementation of research idea **RI-04**, with a compact unsigned reference and structural controls related to **RI-03**. These idea identifiers are independent of document headings. It is not a reproduction of every CFG-A through CFG-F recipe in the original weekly plan. Existing internal outcomes were available when selecting this extension; no prospective or independent-confirmation claim is appropriate.

## Fitting-only diagnostic

All 45 combinations of 15 internal units and the three existing RI21 2000-CpG panels were inspected using fitting methylation values only. Mean negative-edge fractions were approximately 1.278% for pooled2000, 0.537% for within2000 and 0.923% for union2000. Every panel retained some negative edges. Union-panel undirected edge counts ranged from 17224 to 18571. Partner selection is top10 per node before symmetrization; the final maximum degree reached376 in union graphs and626 across all panels. Do not describe these as final degree10 graphs.

Cached correlation graphs preserve original Pearson signs and use the existing absolute correlation threshold. The diagnostic consumes no held age labels or prediction metrics. Existing relational convolution support raises NotImplementedError; existing signed Laplacian preprocessing is a distinct intervention, not an implementation of the proposed learned separate-relation update.

## Fixed proposed input and model

Use exact **union2000** panel caches in all 15 fixed internal units. This panel choice follows earlier development evidence and is therefore adaptive. The screen, imputation and standardization were fitted on fitting rows. Reuse the exact row partitions, target normalization and scoring group. No external-test or benchmark evaluation is authorized by this extension.

The prototype uses hidden width16, one residual layer, learned node identity width4 and rank4 node-by-channel readout. Positive and negative relations each compute incoming neighbor means using their own degrees. Each relation has a separate bias-free learned transform. A separate self transform occurs once; input graph edges contain no self loops. The layer applies normalization, ReLU, dropout.2 and a residual update. The nonlinear readout starts at zero by zeroing one factor while initializing the other nonzero, allowing learning to start. A raw-feature linear skip remains trainable. No arbitrary negative weights enter unsigned GCN normalization.

The 2000-node prototype has18961 parameters; the proposed one-hidden-layer width64 MLP plus raw skip has130130. Report unequal capacities. Graph arms retain identical parameter tensors, including for empty graphs; unused neighbor transforms have no data gradient in empty or absent relations, so equal total parameter count is not equal effective capacity.

## Proposed arms and training budget

Retain all six arms: signed real graph; unsigned real graph (all edges assigned to the positive relation); signed graph with undirected sign labels shuffled; degree-preserving rewired graph with original undirected sign counts randomly reassigned; empty graph with self updates; and the compact MLP. Preserve the same graph architecture and paired initialization seeds across graph arms. Rewiring preserves unweighted node degrees, not per-sign node degrees. Sign shuffling preserves adjacency and exact positive/negative undirected counts. Every undirected pair receives one shared sign in both directions.

Proposed grid: learning rates .001 and .0003, weight decay .001, AdamW, batch64, maximum100 epochs, validation patience15, clipping norm1, dropout.2, normalized transformed-age MSE and three initialization seeds. This gives540 fits for six arms times two learning rates times three initializations times15 units. No graph-threshold sweep. All arms receive the same validation search budget; controls may select their own validation epochs/LR, unlike the inherited-control policy in RI09-D/RI11-D. Register source, grid, graph, cache and row-map fingerprints before any RI-04-D outcome is inspected.

Epoch and learning-rate selection use only own unit validation cohort-mean MAE in years. Average initialization predictions in transformed space before inverse transformation. Read scoring ages only after all unit fits and choices are complete. Report all arms and the complete 15-unit family; no selection from partial scoring means. No whole-rotation ensemble or scoring-tuned mixture is part of this protocol.

## Verification and feasibility gates

Prototype checks passed hand-calculated relation means, isolated-node zero aggregates, explicit single self update, rank restriction, initial equality to the raw skip, nonzero upstream gradients after learning begins and empty-graph parameter retention. A synthetic2000-node/40000-directed-edge/batch64 CUDA optimization used peak allocated375647232 bytes. After warmup, ten measured steps under the then-current concurrent workload had median .015798 seconds. These are synthetic measurements, not measured total research runtime or a production memory bound. Real units have3692–4051 fitting rows, approximately58–64 batches per epoch. A rough100-epoch training ceiling is about100 synthetic-equivalent seconds per fit, or roughly15 hours for540 fits before validation, I/O and changing GPU concurrency; early stopping may reduce this. Measure a representative real epoch before activation.

Before queueing, implement full epoch-boundary model/optimizer/RNG checkpoints, atomic publication, config/input rejection, exact interrupted-versus-continuous recovery, incomplete-final-fit guards, graph-control checks and independently replayable predictions. Preserve old models, frozen inputs and protected third-party code. Queue only after these checks pass and the currently registered panel/frozen-linear correction capacity becomes available. The overall continuous research goal remains active until the user requests stopping.
