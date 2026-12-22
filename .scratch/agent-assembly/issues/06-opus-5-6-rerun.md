# 06: Has the by-sight agent improved with Claude Opus 5.6?

**What to build:** nothing new. The runs of tickets 04 and 05 again, with Claude Opus 5.6 as the
agent, scored by the same scorer on Spartan.

**Answers:** U16

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

Asked by the conservator, 2026-12-22 ("can we test if opus 5.6 ... sherd assembly has improved").

## Same as October

Same task files (`agentasm_tasks_v1_public.tar.gz`, `agentasm_tasks_v1_garf_public.tar.gz`: same
sherds, same scrambles), same `aw_env.py` and `agent_prompt.md` (9679b16), 3 attempts a task, Claude
Code subagents in a cloud thread, no picture of the pot, answer key only on Spartan. October's agent
is recorded only as "Opus"; the commits of that thread are signed Opus 5.5, so the comparison is
read as **Opus 5.5 against Opus 5.6**.

## Read-out fixed before any run (2026-12-22)

- **Main number:** pair attempts with the second sherd in its own place and the right way round,
  by the anchor fit, out of 12. October: **1 of 12**.
- "Improved" needs **6 or more of 12** (one-sided Fisher exact p = 0.034 against 1 of 12; 5 of 12
  gives 0.077). 3 to 5 is a lead, not a finding. 0 to 2 is no change.
- **Whole pot:** movable sherds right way round, of 8, in each of 3 attempts. October: 0, 0, 0.
- **After GARF:** sherds right way round gained or lost against GARF's own 7, 7 and 6 of 9.
  October: none gained in 9 attempts, one attempt lost ground.
- The paper's ruler is printed beside ours and not used for the verdict (it passes a flipped sherd).
- October's 24 runs are rescored in the same job, to show the ruler has not moved.
- An attempt that opened files other than its own rendered views is reported as such.
