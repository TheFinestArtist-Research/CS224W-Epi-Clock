# Track 4 validation-blend verification

The identical MLP and real-GCN blend rows are expected. The saved model bundles select
**weight 1.0 on the neural component and weight 0.0 on ElasticNet** for all three final-fit
seeds. The saved selections agree with the completed `fits.csv` records. They are not
separate ensemble predictions when the selected weight is at this endpoint.

| Fit seed | EN + MLP: neural weight | EN + real GCN: neural weight |
|---|---:|---:|
| 0 | 1.0 | 1.0 |
| 1 | 1.0 | 1.0 |
| 2 | 1.0 | 1.0 |

Verification used source commit `363fc6fae82aa314535f9b05781040e1be97c1f7`, whose
`final_mlp_s_bench_ac.py` matches the fit-manifest SHA256
`733d5998281bfd62bb3fa44b2e3d1ad33c7a34eead514cfb35baeef998bc85de`.
Its lines 471–491 select weights on the fitting run's validation group. Lines 136–138 apply
each saved weight to transformed-age predictions, and lines 739–741 invert the result to
years for export. The grid contains weights 0.0 through 1.0 in steps of 0.1.

All three clock-bundle hashes match the frozen fit manifest. The check loaded these own-project
bundles with `weights_only=True` and the frozen loader's narrow NumPy type allowlist. No model
was fitted or rerun. The final stored weights also reproduce every exported validation-selected
and fixed 50/50 blend from the standalone predictions: **374,544 values across 36 blend/seed
combinations**, with maximum absolute difference **5.684341886080802e-14 years** from the
transformed-age formula. The two weight-one neural comparisons are exactly equal across all
**62,424 exported sample/seed/component predictions**, and their reported HC study-equal and
pooled MAEs are identical.

This supports correct application of the saved blend specifications. It does not independently
repeat the validation search or establish why the endpoint won. The frozen source uses the same
validation group for neural checkpoint/configuration selection and subsequent blend-weight
selection; claiming that this reuse caused the weight-one selections would be speculation.

## Evidence

- [verification receipt](blend_selection_receipt_ac_20261208.json): hashes of the input artifacts, all 18 selected weights, all 36 blend formula
  checks, and six exact identity checks.
- [selected weights](blend_selection_weights_ac_20261208.csv): all selected component and ElasticNet weights for every seed.

All inspected input hashes remained unchanged. No training data, closed logs, third-party model
artifacts, new benchmark inference, or benchmark-driven selection was used.
