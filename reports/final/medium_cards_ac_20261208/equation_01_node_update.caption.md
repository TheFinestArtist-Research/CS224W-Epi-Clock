# Equation card 1: Node initialization and residual message passing

**Caption:** Each CpG begins with its standardized methylation value projected into a learned vector, plus a CpG identity embedding. The GCN branch passes messages over the shared graph; normalization, activation and dropout precede the residual addition.

**Alt text:** Two equations. Initial node state h at participant b and CpG i equals the standardized value x times learned vector v, plus identity embedding e. The next layer equals the current state plus dropout of ReLU of layer normalization of GCNConv on the current state and shared edges E.

**Source:** `reports/final/reader_article_tutorial_ac_20261208.md`, display equation 1, starting at line 111 in the pinned article.

The PNG changes presentation only. Its two mathematical expressions are taken directly from that display block; the source's horizontal spacer becomes a line break.
