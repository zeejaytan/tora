# AGENTS.md — TORA (project)

Follow the workspace root **`../AGENTS.md`** (laptop ↔ GitHub ↔ Spartan) for all shared rules. This file only adds TORA-specific paths and domain notes.

## How work is done (any agent)

Same for Claude Code, Codex, Antigravity, Cursor or any other agent (user, 2027-01-01). **Open
`C:\PR\AGENTS.md` first** (repo `zeejaytan/pr-workspace`): it holds the twelve hard rules and the
roles, and a tool that reads only from this repository's root down will not load it by itself.

- The agent the user opened is the **lead** and does the whole ticket: acceptance check first, then
  code, check, renders, write-up, commit. It hands no code to another model.
- A **different agent** gives a second opinion on a big spec before building, and reviews finished
  code once before the merge (not for small changes). Who: `C:\PR\docs\agents\workflow.md`.
- A new question goes `to-intent`, `grill-with-docs`, `to-spec`, `to-tickets`, `implement`,
  `code-review`, `to-intent`. Without Claude skills, read `C:\PR\.claude\skills\<name>\SKILL.md` and
  follow it. Steps in detail: the same `workflow.md`.

## TORA paths

| Role | Value |
|------|--------|
| GitHub fork (`origin`) | `zeejaytan/tora` |
| Upstream | `NahyukLEE/tora` |
| Spartan checkout (`REMOTE_ROOT`) | `/data/gpfs/projects/punim2657/TORA/repo` |
| Spartan working area (untracked) | `/data/gpfs/projects/punim2657/TORA/` — launch dir for Slurm; holds `checkpoints/`, `dataset/`, `eval_runs/`, `envs/tora` (conda), logs |
| SSH | `Host spartan`, user `zhuojiat` |
| Remote helpers | `scripts/remote/pull_and_sbatch.sh`, `job_status.sh`, `fetch_artifacts.sh` |

Default branch is **`master`**. Heavy data on Spartan only: checkpoints, `dataset/`, `eval_runs/`, `raw/`, logs. Local rsync landing zone: `artifacts/`.

**Write rules:** new analysis/code → `scripts/`; versioned Slurm → `scripts/hpc/`; method notes → `docs/notes/`; fetched samples → `artifacts/` (not source); HPC paths → `CLAUDE.local.md`. Do not add files at the TORA root.

**Slurm scripts live in `scripts/hpc/` and are submitted from there**, in the canonical
checkout (`./scripts/remote/pull_and_sbatch.sh scripts/hpc/<job>.slurm`), or through the
workspace's `new_run.sh` for a recorded run. There are no operational copies: the untracked
ones that used to sit in the outer `TORA/` folder (40: 21 identical to these, none different,
19 one-off wrappers with no twin) were archived in `TORA/attic/outer-job-scripts-20261024/`
and removed (ticket
`.scratch/workbench-hygiene/issues/01-submit-from-the-repo.md`, 2026-10-24). Every script
writes its Slurm log to an absolute path, so the directory it is submitted from does not
matter; `python scripts/check_hpc_paths.py` fails any that does not. Do not put a job
script in the outer folder again: two copies drift.

Typical loop:

```bash
git push origin HEAD
./scripts/remote/job_status.sh
./scripts/remote/fetch_artifacts.sh some/remote/path ./artifacts/
```

Workbench layout, and the harvest-then-delete procedure that goes with it: `../docs/agents/workspace-hygiene.md`. Deletion follows `../AGENTS.md` rule 13. Canonical checkout `/data/gpfs/projects/punim2657/TORA/repo`, working area `/data/gpfs/projects/punim2657/TORA/`; `runs/index.tsv` and `attic/` started 2026-10-24 (first entry: the outer job scripts).

## Domain / debugging

TORA is a 3D fracture assembly method (evaluated zero-shot on fractura/juglet/thinwalled sets here). `tora.eval.spatial` is referenced by training-time probing callbacks but absent upstream — its re-exports are disabled in `tora/eval/__init__.py`; do not "fix" imports by re-adding them. Analysis notes live in `docs/notes/`.

**The attempt ranker moved out** (2026-10-15, conservator's request) to its own repo,
`zeejaytan/attempt-ranker`, with its history: the `u17_*`, `l1_*`, `l2_*`, `rank_*`,
`overlap_*`, `label_attempts`, `check_attempt_ranker` and `check_inside_out` scripts, their
Slurm jobs and `.scratch/attempt-ranker/`. Older tickets here that cite those paths mean
that repo now. **The answer key stays here** (`scripts/own_place.py`, `scripts/readout.py`):
the ranker imports it from this folder, so a change to the key also changes the ranker's
labels. Pull Spartan's TORA checkout before a ranker job that depends on a key change.

## Agent skills

Configured here so this repo works when opened on its own, not only from the `C:\PR`
umbrella. The full text of each convention lives at the workspace root; these are the
parts an agent needs before it can act.

- **Issue tracker — local markdown.** One feature per directory: the spec at
  `.scratch/<feature>/spec.md`, tickets one per file at
  `.scratch/<feature>/issues/<NN>-<slug>.md`, numbered from `01` in dependency order.
  Every ticket carries an **`Answers:`** line naming the question in `intent/` it exists
  to settle -- `O1` for this project, `U6` for the workspace, or `none` for routine
  work. Conventions and the ticket template: `../docs/agents/issue-tracker.md`.
- **Triage labels.** `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`,
  `wontfix`, recorded as a `Status:` line near the top of the ticket. Details:
  `../docs/agents/triage-labels.md`.
- **Domain docs — single-context.** Three different things, kept apart: **this file** is
  how to work here and the traps; **`CONTEXT.md`** at the repo root is the glossary, and
  `/domain-modeling` creates it lazily when the first term is actually resolved — do not
  create it empty; **`../docs/glossary.md`** is the cross-project measurement vocabulary
  (`part_acc`, chamfer distance, best-of-N) and outranks any local redefinition. ADRs go
  under `docs/adr/`. Details: `../docs/agents/domain.md`.
- **Intent.** [`intent/`](intent/) holds what we are trying to establish and what would
  settle it -- prefix **`O`**, permanent, numbers never reused. `/to-intent` opens a
  question or writes a finished ticket's result back into one. Check the loop is wired
  with `python ../scripts/check_intent_links.py`.

**Do not run `/setup-matt-pocock-skills` in this repo.** It would replace the above with
its own defaults, and its ticket template has no `Answers:` line -- tickets would stop
being connected to the question they exist to answer, silently.
