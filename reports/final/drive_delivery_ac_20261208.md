# Share the reproduction bundle through Google Drive

Submit **one Colab notebook**, `ac_final_reproduction_20261208.ipynb`. Its quick,
replay and full-training modes are options inside that notebook. Graders do not
need access to the private GitHub repository when the notebook and its curated
reproduction bundle are shared separately.

The [shared submission notebook](https://colab.research.google.com/drive/1mZN7dQrcYTFulIE5WSgTJLtsVahThw7I)
is anonymously readable. All 16 executable cell sources match the final repository notebook.
Its saved CUDA run completed all 16 code cells, both small-data references and all
35 exact CSV comparisons in 132.2 seconds after runtime imports, with six research
tables and two regenerated figures displayed. The [final saved-run receipt](reproduction_checks/shared_colab_final_success.json)
records the completed check. Anna applied and ran the final notebook; this session
verified its saved contents through anonymous read-only access.

## Files to share

Anna has uploaded the [verified reproduction ZIP](https://drive.google.com/file/d/1zKw2WSNLutovp6ITyw9vd9I5ZOJKbVAt/view?usp=sharing)
to the [CS224W Drive folder](https://drive.google.com/drive/folders/1N9DIMCUoH3uA60uOFzA8lRN20FoDgfa7?usp=sharing).
That file URL is already configured in the notebook. Its anonymous download and
complete local run passed in 83.46 seconds. The steps below describe the arrangement
and how to replace the hosting location if needed; they are not remaining upload work.

1. [Download the reproduction ZIP](https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock/releases/download/ac-final-reproduction-20261208/cs224w_reproduction_bundle_20261208.zip) from the existing private release. This download requires Anna's repository access; the later Drive download will not.
2. Upload that exact ZIP to a dedicated Google Drive folder. It is **143,075,437 bytes** (about 143 MB), with SHA256 `6d52f31b8d35cc8a21e9d61192d3330cc9063e005c074b0338ce9bbe19757a0b`.
3. On the ZIP, choose **Share → General access → Anyone with the link → Viewer** and leave downloading enabled. This allows anyone holding the link to download this bundle. See [Google's file-sharing instructions](https://support.google.com/drive/answer/7166529).
4. The ZIP's direct file link is already embedded in the notebook. Graders do not supply or configure it. Only a maintainer changing the hosting location would need to edit the internal constant.
5. Upload/open [the main notebook](../../notebooks/ac_final_reproduction_20261208.ipynb) in Colab and share the notebook separately with the graders. [Colab's sharing instructions](https://research.google.com/colaboratory/faq.html) explain the Share button. A notebook share does not automatically share its external data files.

The ZIP contains only these six files:

| File | Purpose |
|---|---|
| `private_source_support_current.tar.gz` | Frozen first-party source and support inputs used by the audited experiments. |
| `private_complete_results.tar.gz` | Saved predictions and result exports for rebuilding the report tables. |
| `replay_saved_results_ac.py` | Executes the saved-result checks and verifies all 35 output CSVs. |
| `colab_full_training_ac_v2.py` | Launches selected complete tuning/rotation research units on a CUDA GPU. |
| `BUNDLE_MANIFEST.json` | Expected sizes and hashes of the four payload files. |
| `README.txt` | Brief use instructions. |

This is a curated reproduction package, not the complete repository. It contains
no raw methylation matrices or model weights. Quick and full training download
their public data separately. Keep the ZIP unchanged: the notebook checks the
outer ZIP and each member against fixed hashes before using them.

## Final access check

The final shared notebook now has a completed run: the configured ZIP downloaded,
the three neural models and two references completed, and the replay produced
35 matching CSVs. The public file is anonymously readable and its saved cell
executable sources match the current notebook exactly. This verifies the requested
submission path; optional full-grid research training is a separate workflow.

The private GitHub release remains available as a fallback for repository members.
Anna performed the Drive upload and sharing. This session has no connected Drive
write tool; it verified the resulting public file through the notebook's normal
download path without account credentials.

A later local appendix edit changes one relative archive link to plain code text.
It changes no executable cell and requires no rerun of the saved Colab.
