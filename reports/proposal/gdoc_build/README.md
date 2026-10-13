# Proposal as a Google Doc (build files)

The working copy of the proposal is the Google Doc
"CS224W Proposal - Do Graphs Help Epigenetic Clocks? (draft)" in Drive > CS224W > Projects
(https://docs.google.com/document/d/1JoEhqKJzDvQaFCihtO_0ZBNw9o6pjeH9Hh8HEeI3SK4/edit).
Edit that doc; these files only record how the first draft was built (2026-10-13).

- `content.py`: the text, table, captions and references (small markup, see its docstring).
- `make_figure.py` -> `fig1.png` (then `quantize.py` to a 64-color PNG): Figure 1.
- `build_docx.py content` -> `proposal.docx` (NeurIPS page geometry: Letter, 5.5 in text width,
  Times 10 pt) plus `proposal_text.md`, a plain-text dump with bib keys for checking. Needs python-docx.
- `slim_docx.py`: drops unused template parts before upload. `estimate_pages.py`: page estimate with
  Times metrics (about 2.6 NeurIPS pages for this draft, references excluded).
- `verify_round1.json`, `verify_round2.json`: findings of the two verification workflows
  (checkers plus one skeptic per finding) and their verdicts.

After the conversion in Docs, the table column widths were set by hand (1.9 / 0.9 / 0.9 / 0.9 / 0.9 in)
and the header row was pinned, because the .docx column widths did not survive the import.
