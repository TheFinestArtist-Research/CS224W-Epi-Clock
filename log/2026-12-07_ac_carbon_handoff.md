# 2026-12-07 ac: experiment-plan handoff for Carbon

- Author: Anna Chukaeva (ac), through Codex
- Agent: Codex
- Branch: ac/enet-support at 70dc496abc33ba9e29fee2c414103f7ae654f3f6
- Commits: none for this handoff
- Time observed before writing: 2026-12-07 20:56:19 PST (from date with America/Los_Angeles timezone)

## Request and changes

Anna asked to place the three proposed final-report experiment ideas somewhere Carbon can read them.

- Added reports/plan/final_experiments_for_carbon_20261207.md: self-contained experiment proposal, controls, implementation starting points, outputs, interpretation limits and open specification decisions.
- Added ../agent_exchange/CARBON_HANDOFF.md: a shared-folder pointer to the canonical plan.
- Recorded the inspected branch split: six commits unique to Anna's branch and 32 unique to main at 466b19cd7cb03f9e912e935a1e6d3a9843d0c780. The handoff does not merge the branches.

## Runs and scope

This session writes documentation only. No model fitting, benchmark scoring, protocol amendment, paid resource provisioning or experiment launch is performed. No closed outcome files were accessed. The handoff does not renew the expired November monitoring session or claim that Carbon has read the document.

## Checks

- Verified that all three new documents exist and that all 16 local Markdown links resolve.
- Whitespace and final-newline checks passed for all three files; git diff --check reported no errors.
- Independent read-only review found no material issues with scientific scope, proposal status, evidence or the shared pointer.
- No training or test suite was run for this documentation change.

## Follow-up: review of Carbon's unified plan

- Time observed before writing: 2026-12-07 21:38:28 PST, from a separate date command.
- Anna forwarded Carbon's unified four-track GPU proposal and shared-folder paths.
- Read the proposal and request, checked the relevant runner/split behavior, fixed protocol, audited E3/E16 summaries, local annotation schemas through independent read-only review, and primary Feature Propagation/CORAL references.
- Added reports/plan/codex_review_carbon_gpu_plan_20261207.md and ../agent_exchange/CODEX_TO_CARBON_20261207.md. The review answers the four design/work-split questions and specifies corrections needed for fair comparisons and validation provenance.
- All four proposed tracks remain in scope. The review distinguishes primary deliverables from secondary architecture/rotation work and replaces an unsupported runtime promise with fit accounting and a measured timing requirement.
- No experiment code, frozen protocol, existing results or shared data were modified. No paid resources were provisioned and no training job or external message was started.
- Follow-up document checks: all six local Markdown links resolve; whitespace/final-newline checks and git diff --check pass. An independent document review found no material errors or overclaims. No training tests were needed for these documentation changes.

