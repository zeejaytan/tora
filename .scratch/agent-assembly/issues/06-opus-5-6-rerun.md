# 06: Has the by-sight agent improved with Claude Opus 5.6?

**What to build:** nothing new. The runs of tickets 04 and 05 again, with Claude Opus 5.6 as the
agent, scored by the same scorer on Spartan.

**Answers:** U16

**Blocked by:** None (can start immediately)

**Status:** resolved — written into U16 (2026-12-31)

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

## Result (2026-12-22; Spartan jobs 37441477, 37444902 COMPLETED 0:0; 37446809 COMPLETED 0:0, all 24 together)

**Improved, past the bar set above.** By the anchor fit, right way round:

| task | October (Opus 5.5) | Opus 5.6 |
|---|---|---|
| pair 0-7 | 1 of 3 | 3 of 3 |
| pair 3-6 | 0 of 3 | 2 of 3 |
| pair 4-6 | 0 of 3 | 2 of 3 |
| pair 5-6 | 0 of 3 | 2 of 3 |
| **pairs** | **1 of 12** | **9 of 12** (one-sided Fisher p = 0.001) |
| whole pot, movable sherds of 8 | 0, 0, 0 | **8**, 1, 5 |
| after GARF 7/9 (garf_a) | 7, 7, 7 | 8, 8, 8 |
| after GARF 7/9 (garf_b) | 7, 7, 7 | 6, 5, 7 |
| after GARF 6/9 (garf_c) | 6, 6, 1 (5 best fit) | 4 (6 best fit), 6, 7 |

- **whole r1 is a complete Juglet from scratch**: 9 of 9, worst sherd turned 7 deg, worst centre
  1.0 mm off. Its picture was looked at and overlays the conservator's reassembly.
- Eight of the nine good pairs are within 10 deg and 1.4 mm; pair 3-6 r1 leans 25 deg (2.5 mm).
- After GARF is mixed: 4 attempts gained a sherd, 3 lost ground, 2 were unchanged.
- October's 24 runs rescored in job 37444902 give October's numbers: the ruler has not moved.

**How it differs.** Many attempts, whole r1 included, read break-edge points off several rendered
views, triangulated them into 3D and fitted edges with scripts they wrote themselves. So this is no
longer purely "by looking"; it is measuring from pictures. October's agents had the same shell.

**Checks and caveats.**
- Leak check: no helper script of any attempt opens a mesh, an answer, an earlier run or the
  repositories (searched by path and file name); whole r1's log shows sherds arriving one by one over
  30 minutes. The agents' own transcripts were not available, so this rests on scripts, logs and reports.
- The agents could see the project instructions, as in October. whole_r2 used the Juglet's stated size
  (33 x 60 mm); garf_c_r2 noticed the line that some sherd pairs do not touch.
- The 12 pair attempts shared /tmp, and some overwrote each other's helper scripts. Stray calls
  reached another attempt's scene; those reported were views and read-outs, never moves. The other 12
  had their own folder.
- The first start of the 12 whole-pot and GARF attempts was cut off by the usage limit before any
  finished; all 12 were restarted from the original scenes, and nothing from the first start is scored.
- One pot, small numbers. An attempt cannot yet tell that it is the right one: that is U17.

Poses: `.scratch/agent-assembly/runs_opus56/`. Pictures, logs and whole r1's scripts: project files
`agent-assembly/opus56/`.
