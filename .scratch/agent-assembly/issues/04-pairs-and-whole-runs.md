# 04: Agent runs on Juglet pairs and the whole Juglet

**What to build:** 3 agent runs on each of 4 touching pairs and on the whole 9-sherd Juglet,
scored by 03. Pilot first: 2 pairs and 1 whole run.

**Answers:** U16

**Blocked by:** 01, 02, 03

**Status:** resolved — written into U16 (2026-12-31)

- [x] Pilot (2 pairs x 1, whole x 1), scored job 32819965 (COMPLETED 0:0); pictures looked at
  - pair 0-7 (neck/handle sherd + body strip): strip found its gap but **upside down** (turned 173 deg,
    points 17.6 mm off). Ours: own place yes, right way round **no**. Paper's ruler: **correct, success**.
  - pair 4-6 (two body sherds): wrong join; second sherd 109 deg and 37 mm off. Both rulers: fail.
  - whole: 0 of 8 movable sherds seated; the agent said itself it set 7 sherds in rings "without
    matching any break edges". Only the neck sherd was stood the right way up.
  - Wall time ~4.3 h each (three ran at once; 122-311 tool calls), against the paper's 60 min.
- [x] Full set (4 pairs x 3, whole x 3), scored job 32842542 (COMPLETED 0:0); pictures looked at
- [x] Read-out (`docs/notes/AGENT_ASSEMBLY_JUGLET_2026-10-13.md`): pairs 1 of 12 right way round, 3 of 12 on the paper's ruler (2 of those flipped 166-173 deg), against its ~83%; whole pot 0 of 8 movable sherds in all 3 runs

2026-10-13: calibrated against the authors' released benchmark: the same agent and prompt in `aw_env.py` solve 6 of 6 of their Fantastic Breaks objects, scored by their own code (note, "Calibration"). The Juglet failure is the method, not the rebuild.
