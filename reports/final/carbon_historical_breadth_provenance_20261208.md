# Historical Breadth & Conceptual Asset Provenance Ledger (`2026-12-08`)

*Generated at `2026-12-08 04:30:57 PST` by Carbon (`argon`). All JSON files listed below are validated against strict RFC 8259 JSON (`allow_nan=False`, zero `NaN`/`Infinity` tokens; undefined single-run SDs serialized as `null`).*

---

## 1. Deliverable Inventory & Exact SHA-256 Digests

| Deliverable Path | SHA-256 | Bytes |
|---|---|---:|
| `agent_exchange/audit_tools/historical_breadth_carbon_20261208/replay_historical_breadth_carbon.py` | `a98c734ecfd996c09fa0962fc2350a2814da16f9a4510908142a5384009e0ed7` | 46,489 |
| `agent_exchange/audit_tools/historical_breadth_carbon_20261208/receipt.json` | `891acfec6c6384e615e3061d4663780c9790cca64c0cef0acc7f21d0d9f27f09` | 141,427 |
| `reports/final/carbon_historical_breadth_provenance_20261208.json` | `891acfec6c6384e615e3061d4663780c9790cca64c0cef0acc7f21d0d9f27f09` | 141,427 |
| `reports/final/carbon_historical_breadth_insert_20261208.md` | `e560bd4606d9de699bd2ab012647395423176d54b409f9fe8cb28783a8b812fe` | 22,131 |
| `reports/final/draw_graph_concept_carbon_20261208.py` | `de6de66811a4ab771cd840e479335f0e228a63acd2cb4c5e37d09b64c3aea7b7` | 49,779 |
| `reports/final/verify_pyg_snippet_carbon_20261208.py` | `44c7ed817e5523d1f6d500c96375e02821d873f0c0a0ba7458f7a93b3757b9d6` | 3,492 |
| `reports/final/carbon_equations_and_pyg_insert_20261208.md` | `a4ad442a07e2b2ac9a741086da13c40f8b1acfcdd8bbb09a45b8e782e9837052` | 17,986 |
| `figures/ac_graph_concept_ab_20261208.svg` | `2446fbc0fdefd2e42e9ba8ed823f163f766b118fd91c46a2b0f5e9236adfb376` | 33,645 |
| `figures/ac_graph_concept_ab_20261208.png` | `8d4aa3279abf8ca0a05b809d23f7e0940321596d6b4102d81e65bbfc33d169ad` | 564,009 |
| `figures/ac_graph_concept_ab_20261208.caption.md` | `b66b6d55d3c30e5209e23475b3bd62530b4b0d33f68efb8edbb982c2cab1e49f` | 1,942 |
| `figures/ac_graph_concept_controls_20261208.svg` | `b937e15a120649401e81299f17e5fe2c022032fc733466d50fe96466ec4e44fc` | 33,880 |
| `figures/ac_graph_concept_controls_20261208.png` | `eb3b17632ee518a4726b0720f59162bf89e801f438232fa59dc7961116e52f14` | 426,206 |
| `figures/ac_graph_concept_controls_20261208.caption.md` | `6347cf14d84e26a86b201ca03c4e1a2cfa5a046fdb757c620e47b991d45c4017` | 1,081 |
| `figures/ac_graph_concept_20261208.svg` | `eb32ecb716c255ec2a40cb09489f1aa3e2b9ad9a0f4861273ec49cd8df2db8cb` | 66,525 |
| `figures/ac_graph_concept_20261208.png` | `aa80cbb1d8c6a584952fad0785df81838f00ceb44c24b1dbe66af665e8ff6148` | 835,462 |
| `figures/ac_graph_concept_20261208.caption.md` | `93d03863bcfde98432b4b74de5443efd690d13b9239565cc7fd1252f3de1aad6` | 3,023 |
| `figures/ac_graph_concept_20261208.provenance.json` | `5e6109512e4d2e6ad4402f0460bcba7cdb8035f341842a90e42827ea50db7a13` | 7,479 |
| `figures/ac_graph_diffusion_teaching_20261208.gif` | `f94ca2f93516368ef4c407840513890ebbdff42ea16c1c2ed553f9acbf4911cb` | 249,766 |
| `figures/ac_graph_diffusion_teaching_20261208.png` | `e02fda175965ffa4ffc715a8bbebac9d80cbdb47a825b02383d7b58098da14f0` | 519,341 |
| `figures/ac_graph_diffusion_teaching_20261208.caption.md` | `36a18b878d743bf436101e555f61614937c96c321732f335294ddcb7ebc70558` | 1,755 |

---

## 2. Section-by-Section Reconciliation & Replay Scope Boundaries

| Insert Section / Table | Permitted Source Files | Estimator & Degrees of Freedom | Verification Level |
|---|---|---|---|
| **Sec. 1 (`P1` & `P1-linear` baselines)** | `results/gnn_pilot_p1/{config.json,predictions.csv.gz,metrics_summary.csv}`, `results/gnn_pilot_p1_linear/{config.json,predictions.csv.gz,metrics_summary.csv}`, `results/paired_controls_cohort_p1.csv`, `results/qc/cohorts.json`, `results/splits/outer_folds.csv` | Pooled LSO MAE mean ± sample SD across `10` seeds (`7,418` samples/seed); cohort-equal cell differences (`44` cohorts × `10` seeds = `440` cells) with two-way Cameron–Gelbach–Miller clustering on `50` `(seed, fold)` units and `44` cohorts (`df = 43`), `3`-control Holm adjustment, `±0.3`-yr `90%` CI equivalence margin (`Protocol Sec. 4`). | **Full sample-level replay** (`< 1e-10`). |
| **Sec. 2 (`P2` `PNA` & `P7` `GAT`, `GIN`, `GraphSAGE`, `RGCN` + `s12`)** | `results/gnn_pilot_p2/*`, `results/gnn_pilot_p7/*`, `results/gnn_pilot_lk_p7_rgcn/*`, `results/paired_controls_cohort_{p2,p7,lk_p7_rgcn,lk_p7_rgcn_s12}.csv` | `3` seeds (`0..2`), `15` units (`df = 14`); `RGCN` `seeds 1–2` sensitivity has `10` units (`df = 9`, predeclared because seed `0` repeated `gnn_pilot_prior`); `rgcn_typed_shuffled` kept outside `3`-control Holm family. All `3`-seed families read **`inconclusive`** (not equivalence). | **Full sample-level replay** (`< 1e-10`); independently cross-checked by Codex (`historical_breadth_review_codex_20261208.md`). |
| **Sec. 3 (`P7` `10`-seed `GCN` graph sweep)** | `results/gnn_pilot_lk_p7_sweep_{t045_k03,t080_k10,t045_k30}/*`, `results/paired_controls_cohort_lk_p7_sweep_*.csv`, `results/sweep_lk_p7_sweep.csv` | `10` seeds (`0..9`), `50` units (`df = 43`); agent-designed secondary sweep (`Protocol Sec. 8, 2026-10-31`), uncorrected across cells; verified `enet` (`< 1.4e-14` yr) and `gcn_empty` (`< 2e-5` yr) parity with `P1`. | **Full sample-level + fold-metadata replay** (`< 1e-10`). |
| **Sec. 4 (`P3–P6` published clocks on Kaggle `all-organs4` LSO)** | `results/graphage_lso_baselines/{splits.csv,metrics.csv,metrics_by_study.csv}`, `results/third_party/{graphage_lso,relage_lso,graphage_seq_lso}/analysis/{metrics.csv,metrics_by_study.csv,paired.csv,runs.csv}` | `37` studies (`3,707` samples) mapped to `5` outer folds (`1` run/arm, fold-clustered `df = 4`); reading requires `95%` CI excluding `0` AND `|pooled_diff| > 0.35` yr (`Protocol Sec. 8, 2026-10-15`). Keeps `P6` inner-train/val `ElasticNet` (`5.396`) and outer-train refit `ElasticNet` (`6.246`) distinct. | **Study-table replay (`< 1e-10`)** for pooled MAE, study-macro MAE, `18` computable pairs, and `2` uncomputed stalled `GraphAge (no edges)` pairs; sample-level `MedAE`/`pearson_r` and stall/cap metadata are **source-reported** from permitted `analysis/{metrics,runs}.csv` (`0` closed prediction/log files opened). |
| **Sec. 5.1 (`P9` exploratory subsets)** | `results/subsets_zr_p9/{subset_counts_zr.csv,subset_pairs_zr.csv,manifest_zr.json}` + `P1`/`P2`/`P7` `predictions.csv.gz` | `900` descriptive subgroup pair rows + `80` sample/cohort count rows across age, platform, and cell type; unadjusted `95%` two-way clustered CIs when `n_cohorts ≥ 5`. | **Full sample-level replay** (`< 1e-10`). |
| **Sec. 5.2 (`P9` post-hoc explainability)** | `results/explain_zr_p9/{reliance_zr.csv,gnnexplainer_zr.csv,ig_overlap_zr.csv}` | `3`-seed means/SDs on `gnn_final_zr_p9` (`256` validation samples/seed). Explicitly inventories all `42` `gnnexplainer_zr.csv` rows: `27` completed (`9` `GAT/GIN/SAGE` arms × `3` seeds) + **`15` failed `RGCN` rows (`"rgcn: PyG's edge-mask hook does not apply"`)**. | **Seed-level aggregation replay** of source-reported per-seed outputs (no checkpoint reload). |
| **Sec. 5.3 (`P9` `GenAge`/`CellAge` enrichment)** | `results/enrichment_zr_p9/{enrichment_zr.csv,summary_zr.csv,control_pairs_zr.csv,manifest_zr.json}` | `540` hypergeometric survival tests (`scipy.stats.hypergeom.sf(hits - 1, universe, set_in_universe, top_effective)`), expected counts, fold enrichment, global BH `q_bh_all` (`min q = 1.0`), `180` summary rows, and `130` control-pair rows. | **Count-to-*p*/BH/summary replay** (`< 1e-10`); gene rankings, annotations, and seed universes remain source inputs. |
| **Sec. 5.4 (`P9` precursor benchmark)** | `results/benchmark_zr_p9/scores_summary.csv` | External `ComputAgeBench` summary for `gnn_final_zr_p9` (`3` seeds) and `1`-run classical clocks (`null` SDs). Prior `P9` benchmark exposure disclosed. | **Source-reported** (`strict JSON` sanitized). |
| **Sec. 5.5 (Validation-only diagnostics)** | `results/laplacian_check_zr_s012/{val_mae.csv,batch_share.csv,config.json}`, `results/e2g_graph_zr_blood_s012/{val_mae.csv,batch_share.csv,coverage.csv,config.json}` | Mean ± SD across `15` correlated inner-validation `(seed, fold)` units (`s0..s2 × f0..f4`; zero outer-test reads; not `3`-seed SDs or study-level CIs). | **Unit-table replay** (`< 1e-10`). |

---

## 3. All `76` Permitted Historical Input Files Opened & Hashed (`0` Restricted Paths Touched)

| Permitted Repo Path | SHA-256 |
|---|---|
| `docs/PROJECT.md` | `7b0041e92b3f982d63d460078df5751cdcd3f94a71282271ed824aafac7812a1` |
| `reports/milestone/zr/sources_zr.json` | `2e97f2525ab3e1a78685c1b886a0ff26d9f40e124450125a0615adc88c78670e` |
| `reports/plan/protocol_p1.md` | `ae71e54d9b896113bab4d7da9c7bb575cea5c87da3614ebc660a629e4704ce2c` |
| `results/INDEX_zr.md` | `1a3f617a61db5d9847e6d12855b4ff6960467cf8c1699cb91ff2507e0defcb70` |
| `results/benchmark_zr_p9/scores_summary.csv` | `7c2135e0b4f6cb35e8587f6532b60fadd2c47c6e96a60053e98d0f3ba612f07c` |
| `results/e2g_graph_zr_blood_s012/batch_share.csv` | `2ea7ad5bd79f2bada8dfd8cad8bf180a1018a4ceb31b481741f42a760cfb7a13` |
| `results/e2g_graph_zr_blood_s012/config.json` | `983dc500a92436bcad5aea8d1896107028463dfcff8364033c86cd9aa1bc260c` |
| `results/e2g_graph_zr_blood_s012/coverage.csv` | `b34cbc22d28912f6de3923744411c18600c3248ff61d6ed7899a3bd8a355ccbb` |
| `results/e2g_graph_zr_blood_s012/val_mae.csv` | `30b3819cb7a7c597a8625c2ef98d24343592b4f9370bf675974c1d5b96169a43` |
| `results/enrichment_zr_p9/control_pairs_zr.csv` | `bcd5d487859e3aa7c8ec131ea785b407e13694dd040093065af61cf79371ad6b` |
| `results/enrichment_zr_p9/enrichment_zr.csv` | `f6dead209be91b9c02bee08467265e156bde5e56ffc4686e3493c282f7fde8bd` |
| `results/enrichment_zr_p9/manifest_zr.json` | `7e920e019bcf9fd36b42812bf5cfa617c3f94edea0f51b52746f37401138a2e2` |
| `results/enrichment_zr_p9/summary_zr.csv` | `38f8bf2b9d1a5122e1ff445b71e9a024cd482028d0542a748db0102d1259b299` |
| `results/explain_zr_p9/gnnexplainer_zr.csv` | `87db009da16689d144c8642815823ecbe874ec5bfdaa3e51e225d4e61e0ecbec` |
| `results/explain_zr_p9/ig_overlap_zr.csv` | `dea8a42978546ab4c96d98f5eef0670ee7a3ffc3205e5eff94a2b66e14d37950` |
| `results/explain_zr_p9/reliance_zr.csv` | `e7bf2a24451123fbc8d719cac669fa7bd5b65806d3d281f2447d62cc535b43f2` |
| `results/gnn_pilot_lk_p7_rgcn/config.json` | `4eaf0f938318246fe9e55332ab379c7bb2ca2871bd54b0ab71943ad449b87b4c` |
| `results/gnn_pilot_lk_p7_rgcn/metrics_summary.csv` | `c99345d91ec21c78d574708e7d5a2c9308f1a19f0815323fec21ce019ae37594` |
| `results/gnn_pilot_lk_p7_rgcn/predictions.csv.gz` | `81dedc38e96f7fee4cd3911ec8241b2792eff06b24771f3ca8c14c4a4aa53d23` |
| `results/gnn_pilot_lk_p7_sweep_t045_k03/config.json` | `cf54eb6ae1f00820294ad22eaa54617c723fd45aec3ae0f773f703897aa9a5fa` |
| `results/gnn_pilot_lk_p7_sweep_t045_k03/folds.csv` | `53c839186d6817ba300bff3b47ec518d2dc632d9113a5e36c5a7e6f6cda869ff` |
| `results/gnn_pilot_lk_p7_sweep_t045_k03/metrics_summary.csv` | `e63e89171f8281abf3459533b47558eba5190497f8ebb817512e965eb46fe2c2` |
| `results/gnn_pilot_lk_p7_sweep_t045_k03/predictions.csv.gz` | `b01297497ee55687a8a33dd4407b8af513c45681db3cbc2fd3f28c1e0b62c2d7` |
| `results/gnn_pilot_lk_p7_sweep_t045_k30/config.json` | `40331505e16776e0d3510927d768ff7bf8f62e44fab46b5f05e71d5a06d30e9c` |
| `results/gnn_pilot_lk_p7_sweep_t045_k30/folds.csv` | `8379a11ded24dd949f465a6e253818f949b15dd7d71859956c02a14f57ee2f1c` |
| `results/gnn_pilot_lk_p7_sweep_t045_k30/metrics_summary.csv` | `75919d68ee3d15e57b36c2035c5e50cbf06d5125679378f14ce72070086bba3d` |
| `results/gnn_pilot_lk_p7_sweep_t045_k30/predictions.csv.gz` | `11d50b07cb1f92105cd3b2307de52e798809328c08b4f5f503df8dd003fb0191` |
| `results/gnn_pilot_lk_p7_sweep_t080_k10/config.json` | `1dc62821325cb11ae48a9daef0b888d70045988f4d1a133ad2d8d34d1d98f4a6` |
| `results/gnn_pilot_lk_p7_sweep_t080_k10/folds.csv` | `2b7566b7623bc50f3d41e02a9af72a1aade97e4c0ddc4367a896e049c76f37c8` |
| `results/gnn_pilot_lk_p7_sweep_t080_k10/metrics_summary.csv` | `1cc6a123d28321dec83f2ba5f20380a3bd8da0ecf4ee33b6a01ed87810d5dab5` |
| `results/gnn_pilot_lk_p7_sweep_t080_k10/predictions.csv.gz` | `9438617754fc88d44dc5cd4235ca69546e53d6732c04f17fbf03a66451f79e42` |
| `results/gnn_pilot_p1/config.json` | `8ea68afbeb90de1aa2e993e5e632c8d348493b1b4624832697c6e3be9e5d8279` |
| `results/gnn_pilot_p1/folds.csv` | `ba2d6b33cd940e46b2ac99f7a1b297aee3b9c4416f57a2cf7db4a6b0fadc7bb1` |
| `results/gnn_pilot_p1/metrics_summary.csv` | `50301ef477e427226998107ec760363974a20822f2cfaff190939f0d757bc885` |
| `results/gnn_pilot_p1/predictions.csv.gz` | `271f1a8c9e033ce20b991a985e4fefedb9b654188f2846ffd389a7b8a4a41a3d` |
| `results/gnn_pilot_p1_linear/config.json` | `b118fd58bc8c94e56b168cf9af27d02920a578335426088b811311b1097c3dce` |
| `results/gnn_pilot_p1_linear/metrics_summary.csv` | `b50fc0cdd10c925e2127e1332259c8650fb1681cd8ef5b762d606172825c74ee` |
| `results/gnn_pilot_p1_linear/predictions.csv.gz` | `e947017544739c5360544d35a0721c7fe24c0c3addc28606563e519c55afd8aa` |
| `results/gnn_pilot_p2/config.json` | `240edaae6571345a9e0bb9e76e0ccd6f8491cafe11b6938ac9ac98e9bd1317ae` |
| `results/gnn_pilot_p2/metrics_summary.csv` | `8b2f34da5f9973bb8b2dd8a1fd90cff60b732842d3bd1bc07bf14624af77640a` |
| `results/gnn_pilot_p2/predictions.csv.gz` | `0433b184b66585bea1c6f2595b20bc677c6e8934de0d1a9d98b8d81068a37898` |
| `results/gnn_pilot_p7/config.json` | `81ba6a9d1892f7d20ef9fe07a618d3eed20897b7fbaa5f3eb5500b9d6bc45fd5` |
| `results/gnn_pilot_p7/metrics_summary.csv` | `93dc337db3d854251bb11fedb451526c509d965992f475805b949290d4056795` |
| `results/gnn_pilot_p7/predictions.csv.gz` | `d32b5ebe98c22a08d87eac9356d2ba589e49f27089595ec7f9fafb2b827a7392` |
| `results/graphage_lso_baselines/metrics.csv` | `126ce792bc81c4d3537ce3872928cb600b0124290ff9d7fcbfb3a202dfa892e5` |
| `results/graphage_lso_baselines/metrics_by_study.csv` | `e3791e28b11bd6554fb82d41eec700344564b5c860890f49b281fc6923db2de3` |
| `results/graphage_lso_baselines/splits.csv` | `9032549b017eb4831fa39f60e6f964788c6e5a26b218fbe9e03780016e711871` |
| `results/laplacian_check_zr_s012/batch_share.csv` | `28c092e63bf955a0fde2a8780ee3cb4ef5100611c7d550e502d45af81c4169aa` |
| `results/laplacian_check_zr_s012/config.json` | `bd5a421ea0dedf4270a6765fb78f9e7753675d0206fe6edeec584bb12f51c6d5` |
| `results/laplacian_check_zr_s012/val_mae.csv` | `6df443ff5b7b80257a7d3f5efdb50d8b0eb9f906fceeadebc58b9a7298281d40` |
| `results/paired_controls_cohort_lk_p7_rgcn.csv` | `294fd71a7fc48eaeb54dc8ec9667598e667f417310ff15102aed6bc2925b7017` |
| `results/paired_controls_cohort_lk_p7_rgcn_s12.csv` | `23ff022d131d4636d7b604ebd9e8095e346f1cfd5a882c14c34c767401d9114b` |
| `results/paired_controls_cohort_lk_p7_sweep_t045_k03.csv` | `150ff8ca75ebf4bc068566ff749115bab22115e8e99fd0db85c749e08af9697e` |
| `results/paired_controls_cohort_lk_p7_sweep_t045_k30.csv` | `f829b3364b1830bb69250519fdb9ca26433bb773c56c68bb86ee757b98759015` |
| `results/paired_controls_cohort_lk_p7_sweep_t080_k10.csv` | `5de1e4a9145d02e38dbcf2dacc45b7e73659a58295966f87877cf2aeab387ce9` |
| `results/paired_controls_cohort_p1.csv` | `ac5ace3033022f33fe241fbb4d1e37886d89b2c0e26cd84b47d2c4ac39a1176b` |
| `results/paired_controls_cohort_p2.csv` | `c4af112170d454b6f40dd925d37a13ab08b91eef4438d5156f7dca89ec73bb30` |
| `results/paired_controls_cohort_p7.csv` | `d167b9675febfca9995d6e643c0e4c58f5a7201de742eba05be95a76513ef65b` |
| `results/qc/cohorts.json` | `47eb1849b919551c38367c67d1fbc6f4cb44daa276591fa563aa734bf1340fd1` |
| `results/splits/outer_folds.csv` | `5b9b8b76758e5c9603d1ccbf61cc4f367806b00d48a468ca9388cdc5a9f890fc` |
| `results/subsets_zr_p9/manifest_zr.json` | `04f6a3787d56333d63917c8ac3a737df9f6dd37d2c6084a631dccf66ca300a40` |
| `results/subsets_zr_p9/subset_counts_zr.csv` | `3db4b1f5fd4219ebd7bd6fb9ac8e4f07e35e4537833e8a6931cfde4f6d8d3768` |
| `results/subsets_zr_p9/subset_pairs_zr.csv` | `ad45636207c8891e5a00aaff1646dde3e415bfa859226cf3769ad87659463378` |
| `results/sweep_lk_p7_sweep.csv` | `f764114f13d0519d2ca7a2a48abf4080e3124f542f063ceeaba2fd70ef9c970d` |
| `results/third_party/graphage_lso/analysis/metrics.csv` | `e003bc9689570770a324ac5fdebd45e9ee091242229db1ea5d222639cc2f5bef` |
| `results/third_party/graphage_lso/analysis/metrics_by_study.csv` | `f6395f78942bdda69047eb9303e9426fbf8d5f6e15fa9c4970a731899e5b96ab` |
| `results/third_party/graphage_lso/analysis/paired.csv` | `d57bf3f05fca15b79219a75549d57d227637a8c2012709d491bde824fd7d4e40` |
| `results/third_party/graphage_lso/analysis/runs.csv` | `341dc76ffa67758e03e2ff2f3cc4905302893f7c219eb4e53dd23934edfe8c12` |
| `results/third_party/graphage_seq_lso/analysis/metrics.csv` | `58b4179ffe7ff1e50bbcac4fdeeb987dfddf7f9663231134b3a04b491d4a4740` |
| `results/third_party/graphage_seq_lso/analysis/metrics_by_study.csv` | `1fd33e97742f129dc5a7b1cee88542ca912dc0d3c8ceef7dc5f922e10aa605e0` |
| `results/third_party/graphage_seq_lso/analysis/paired.csv` | `3eaa507f5a50821d36237bee24044d8e5b61cb82d79e25c6646dcb3392ca0f06` |
| `results/third_party/graphage_seq_lso/analysis/runs.csv` | `8b8f32710adcc03333f793867195409a6195e52c6c1ee0a1313ec843f1bde87c` |
| `results/third_party/relage_lso/analysis/metrics.csv` | `8ab0efd0d39f7fcba1a0776e3f61f45309daf4c0f8a245cb9512dad17abf6050` |
| `results/third_party/relage_lso/analysis/metrics_by_study.csv` | `77616413a53a299a7a32fc332fa66b0056eb1441be61d53e4eb19f0aaeb67224` |
| `results/third_party/relage_lso/analysis/paired.csv` | `7a56c2648852a3eaf1cc0f62f7d50a09566d69ba0c642b331e64281c51568429` |
| `results/third_party/relage_lso/analysis/runs.csv` | `28f799170bd1b0d114189182c59f13fb1587a55283705277d2f2da47937f4bee` |
