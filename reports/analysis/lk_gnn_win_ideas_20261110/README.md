# Supporting notes for `reports/plan/gnn_win_ideas.md` (2026-11-10)

These files are the working notes of a reading-only session. Agents wrote them; the main agent
read them and wrote `reports/plan/gnn_win_ideas.md` from them. Nothing here was run: no
experiment, no training, no data download. No test result was made or seen.

Read the main document first. Use these files to trace a claim to its source.

| File | What it is |
|---|---|
| `lecture_techniques.md` | Techniques from CS224W lectures 1-8, with PDF pages, by lecture |
| `lit_organ_system_clocks.md` | Organ, system and module clocks (Oh 2023, Systems Age, PC clocks) |
| `lit_cell_type_clocks.md` | Cell-type clocks and cell composition (IntrinClock, EpiDISH) |
| `lit_shift_robust_learning.md` | Study shift: invariance methods, batch effects, adaptation |
| `lit_deep_vs_linear_clocks.md` | Deep and graph clocks against ElasticNet; blends |
| `lit_offset_invariant_graph_ops.md` | Relative features, reference probes, difference operators |
| `idea_cards_as_reviewed.md` | The seven cards (T1-T7) exactly as the reviewers saw them |
| `reviews.md` | The 14 adversarial reviews (two per card), in the reviewers' words |

How to read them:
- The literature notes mark each source as opened or not opened. Numbers from sources that were
  not opened must not be cited.
- Each literature note ends with its own idea candidates and chance ratings. These came before
  the review. The review outcome in the main document replaces them.
- The idea cards contain errors that the reviews found. The main document has the corrected
  text. Cards use T IDs, the main document W IDs: T1 = W1, T2 = W4, T3 = W3, T4 = W7, T5 = W6,
  T6 = W8, T7 = W2.
- Lecture pages are PDF page numbers from one reader per lecture. A second reader did not check
  them.
- Development numbers (15 inner units, branch `origin/ac/enet-support`) are not test results.
  Every number keeps its MAE scale, its data and its ElasticNet version.
- One label in the literature notes is wrong and is corrected in the main document: AltumAge
  reports the median absolute error, not the mean absolute error.

How they were made: four agent workflows on 2026-11-10 (8 lecture readers, 5 literature
researchers, 14 reviewers). The agents read the repo at `origin/main` (deb6614), exports of the
markdown reports of `origin/ac/enet-support` (70dc496), the lecture PDFs and public web pages.
No closed file was opened.
