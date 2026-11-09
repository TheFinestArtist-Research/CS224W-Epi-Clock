# E5 interpretation

E5 exposes a fitting-procedure gap even within the linear model class. The default
AdamW linear clock on 2,000 CpGs has substantially higher held-cohort MAE than
native ElasticNet. Fitting the exact ElasticNet objective with AdamW decay set
to zero closes much of that gap, while retaining the original selected support
closes still more. The pooled-selected MLP on that same support remains the
strongest fixed neural reference in this experiment.

These are mean-of-unit cohort-MAEs in years; the columns identify the validation
checkpoint/alpha selector.

| Model | Pooled MAE selector | Cohort MAE selector |
|---|---:|---:|
| Native EN, full panel | 3.6939 | 3.7633 |
| Native EN, refit on S | 3.7609 | 3.7620 |
| Default AdamW linear, full panel | 4.6149 | 4.9608 |
| Exact-penalty Adam, full panel | 3.9451 | 4.0180 |
| Default AdamW linear, S | 3.8340 | 3.8248 |
| MLP, S | 3.6031 | 3.7284 |

The original full-panel EN transformed-MSE selector scores 3.7592; the native
S-refit transformed-MSE selector scores 3.7671. These remain separate references.
The support restriction leaves native EN performance nearly unchanged under that
original selector. Under pooled validation selection, MLP-S improves over
linear-S by 0.2308 years, with all three fold-seed means favoring MLP-S
(12/15 unit differences). Under cohort selection the difference is 0.0964 years,
with a reversal in fold seed 2. These are descriptive comparisons of overlapping
development units.

## What the exact-objective comparison establishes

At each unit's original full-panel MSE-selected alpha, every selected and final
penalized-Adam objective is above the native EN reference: 15/15 units for each
of the two selectors and the final iterate. All 15 native full-panel references
recorded convergence; their largest reported relative gap was 9.95322e-5.
All 15 native S-panel references also recorded convergence.

| Full-panel iterate | Mean normalized fitting objective | Difference from native |
|---|---:|---:|
| Native EN MSE reference | 0.0261873 | 0 |
| Penalized Adam, cohort-selected | 0.0329835 | +0.0067961 |
| Penalized Adam, pooled-selected | 0.0348034 | +0.0086161 |
| Penalized Adam, final iterate | 0.0395014 | +0.0133140 |

The cohort-selected objective difference decomposes into +0.0037647 data loss,
+0.0030908 L1 penalty, and −0.0000594 L2 penalty. Both fit residuals and excess
L1 penalty contribute. This is stronger evidence about fitting than the scoring
gap alone: under the tested schedule, Adam did not attain an objective value
already reached by the native solver on the same design and penalty.
Native FISTA is approximate; this is a comparison with its recorded solution,
not a claim to know the exact optimum.

Checkpoint selection alone does not explain the fitting gap. The final iterate
is also above native EN in every unit and has a larger objective than the
cohort-selected checkpoint in 11/15 units and the pooled-selected checkpoint
in 10/15. Penalized runs stop after 28–78 epochs (median 50); every pooled
checkpoint is 20 epochs before the last iterate. The final iterate is the last
visited state, not the best fitting state. Without full epoch curves, these
observations do not identify a unique learning-rate, minibatch, clipping,
numerical, or optimizer mechanism.

## Fitting and transfer are separate

The cohort-selected penalized checkpoint has a lower mean fitting objective
than the pooled-selected checkpoint (0.0329835 versus 0.0348034), but a higher
held-cohort MAE (4.0180 versus 3.9451). Better objective fit does not by itself
imply better transfer. Final-iterate scoring predictions were not saved, so no
final-iterate transfer comparison is made.

The explicit-penalty comparison changes the loss scaling and removes AdamW
decay in addition to introducing the EN penalties. It is a diagnostic comparison
of procedures, not a factorial isolation of every regularization and optimizer
effect. Likewise, default-linear objective values evaluated at the EN reference
alpha are diagnostics of a differently trained procedure. MLP EN penalties and
total objective remain N/A; its fitting data loss is reported separately.

E5 makes training procedure and feature restriction important conditions for
interpreting model comparisons. It does not identify the cause of the GCN's
numerical variation or measure a graph effect. The MLP-versus-linear comparison
on S supports retaining MLP-S as the neural baseline; it does not isolate
nonlinearity from all architecture and optimization differences.

All claims concern the same 15 overlapping inner-data units and three fold
seeds. No independent-unit intervals, significance claims or outer-test
conclusions are made. Objective decompositions are recorded model diagnostics,
validated for consistency by audit_e5; unsaved weights and fitting data were
not reconstructed here.
