# 2026-10-30 zr: install ripgrep in CI

- Author: Zhiyun Ren (zr), with Codex
- Branch: zr
- Time: 2026-10-30 14:47 PDT (host clock)

## Change

Added an Install ripgrep step before pytest in .github/workflows/tests.yml. It updates apt, installs ripgrep, and checks rg --version. GitHub run 40578105914 failed two results-index tests because rg was missing from the Ubuntu runner.

The user explicitly requested this workflow change and a local zr commit after being informed of the repository's Leonardo-approval rule. This records the user's direction; it does not assert that Leonardo approved it.

## Validation

- git diff --check passed.
- The change adds only the package-install step; test selection and guard logic are unchanged.
- The Ubuntu installation must be verified by a new GitHub Actions run after pushing. Local pytest was not repeated for this workflow-only edit; the prior local run passed 314 tests.
- No push performed. The earlier untracked log/2026-10-27_zr_ci.md is left out of this commit.
