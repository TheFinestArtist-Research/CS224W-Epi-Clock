# 2026-10-25 zr: subset figures and pipeline diagram

- Author: Zhiyun Ren (zr)
- Agent: Codex, GPT-6
- Branch: zr/subset_figures
- Input/source commit: fb8f84d (includes both onboarding commits)
- Time: 2026-10-25 02:40:45-02:48:03 -07:00 (standalone Get-Date commands; end marks completed rendering and verification)
- Machine: Windows 11; i9-14900F; approximately 96 GiB RAM; global Python 3.12.9.
- Working clone: C:\Users\zyren\code\CS224W-Epi-Clock-zr (outside cloud-synced folders).

## What changed
- Created a separate local clone from the user's OneDrive checkout, retaining onboarding history; original checkout and inputs are unchanged.
- Set the new clone's origin to the private team SSH URL and created zr/subset_figures.
- src/plot_subsets_zr.py: validates nine tracked P1/P2/P7 subgroup CSVs, plots all fixed groups and real/control arms with each run's ElasticNet, creates a pipeline diagram, and records provenance.
- src/verify_subsets_zr.py: independently checks source values with the standard-library CSV reader, run configs and hashes, and compares rebuilt PNG pixels without importing the plotter.
- tests/test_plot_subsets_zr.py: ten validation/safety tests covering complete grids, duplicate keys, missing arms/groups, invalid MAE, wrong protocols, output collisions and zr naming.
- figures/fig_subsets_zr_{age_group,platform,celltype}.{png,svg}: three descriptive subgroup figures.
- figures/fig_pipeline_zr.{png,svg}: a diagram of the existing fixed train/validation/test workflow.
- figures/captions_subsets_zr.md: captions, source scope, metric definition, exclusions and reproduction instructions.
- results/subsets_zr/plotted_values_zr.csv: exact numeric values used in the panels, keyed to source/model/group.
- results/subsets_zr/manifest_zr.json: hashes of the nine input CSVs, implementation/style, and declared scope.
- results/subsets_zr/verification_zr.json: independent numeric and rebuild checks.
- Every created/modified project file has zr in its filename or parent path. Shared code and existing inputs were not edited.

## Scope and figures
- ComputAgeBench training set, default-setting P1 GCN (10 seeds), P2 PNA (3 seeds), P7 GAT/GIN/GraphSAGE (3 seeds); five-fold LSO of whole cohorts.
- All four age groups, all three recorded platforms and all 13 recorded cell types are included.
- Each architecture shows its own same-run ElasticNet baseline and real, rewired, Erdos-Renyi and no-edge arms.
- P1's additional MLP is deliberately omitted to use the same five-column/mark layout across all architectures; this is disclosed in the captions.
- RGCN is outside these nine input tables and is not included or implied by the P7 label.
- Metric: pool sample absolute errors within a subgroup for each seed, then take the mean over seeds (train_gnn.summarize); not cohort-mean MAE, and not error after averaging predictions.
- Inputs contain neither subgroup sample counts nor seed-level uncertainty. The figures add neither error bars nor significance/equivalence claims.
- No primary scientific result is reinterpreted. Readings still follow protocol_p1.md sections 4, 6 and 8.
- Real-graph/control settings in the pipeline are those already fixed in the protocol and verified against the three run configs.

## Commands and runs
- GitHub fetch from the original checkout: git fetch origin main failed with Permission denied (publickey). Local main freshness remains unverified.
- git clone --no-hardlinks --branch zr/onboarding <original-OneDrive-repo> C:\Users\zyren\code\CS224W-Epi-Clock-zr
- git remote set-url origin git@github.com:TheFinestArtist-Research/CS224W-Epi-Clock.git
- git switch -c zr/subset_figures
- Set MPLCONFIGDIR to a temporary zr_subsets_mpl directory; use -B for Python commands to avoid writing bytecode files.
- Render: & 'E:\Program Files\Python312\python.exe' -B src/plot_subsets_zr.py
- First development attempt stopped at input validation before writing outputs because the validator did not yet allow the P1-only MLP rows; corrected the explicit allowed model set, then rendered.
- Tests: & 'E:\Program Files\Python312\python.exe' -B -m pytest tests/test_plot_subsets_zr.py -m 'not thirdparty and not needs_data and not gpu' --basetemp "$env:TEMP\zr_subsets_pytest" -q --tb=short
- Rebuild into a new location:
  $zrRebuild = Join-Path $env:TEMP ('zr_subsets_rebuild_' + [guid]::NewGuid().ToString('N'))
  & 'E:\Program Files\Python312\python.exe' -B src/plot_subsets_zr.py --out-root $zrRebuild
  & 'E:\Program Files\Python312\python.exe' -B src/verify_subsets_zr.py --rebuilt-root $zrRebuild
- No model training, downloads, external code, or shared Drive reads/writes were needed. No packages were installed.

## Checks
- Ten focused tests passed in 1.01 seconds; final rerun after SVG whitespace cleanup: ten passed in 0.94 seconds.
- Independent check: 500 displayed values, all source keys correct; maximum absolute difference 1.7763568394002505e-15 years (float CSV round-trip precision).
- Source CSV hashes unchanged; local Git status confirms no tracked input changes.
- Run configs confirm expected seeds, all five folds, LSO only, 2,000 CpGs, correlation threshold 0.45 and partner cap 10.
- Four PNG rebuilds pixel-identical; rebuilt audit CSV byte-identical.
- Inspected all four PNGs visually for labels, layout, legend, color scale and arrows.
- Output safeguards refuse an existing target before writing any outputs. To reproduce after initial creation, choose a new --out-root directory.
- SVG path whitespace normalized by the generator; final git diff --cached --check passed.

## Open questions
- GitHub SSH access is still unavailable; no up-to-date remote task ownership or main revision could be checked.
- User explicitly authorized starting the task after discussing the team-chat claim. No Slack message was sent by the agent; the claim was not independently verified.
- A teammate other than the author must review the PR before merging; no publication is authorized here.

## Next steps
- Review the figures and captions with the team.
- Restore GitHub access, merge current origin/main if necessary, and open a small PR when the user authorizes a push.
- No push, external publication, shared Google Doc edit or team message was made.

## Protocol notes
- Only the specified subgroup tables and configs were read under results/. No closed result file or queue/watcher log was opened, searched or listed.
- No experimental decision, preprocessing setting, seed plan or reading rule changed.
