# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500, 15 paid places).

`main.ts` reads one snapshot of Roblox game records from `/input/<id>.in`
(or a path given on the command line) and writes up to 10 game ids under
25,000 visits, likeliest first, to `/output/<id>.out`.

The forecaster is a logistic regression over 19 sustained-growth features
(median log growth, trend slope, fitted daily level, coverage of the gap to
100k visits, favorites/session quality, launch shape, spike discounting),
fitted on the kit's 12 public practice snapshots. Weights live in
`weights.json`; `main.ts` uses only the Node standard library and runs in
well under the 2-second cap per case.

Practice validation (kit checker, 0.4 bar): 5/12 practice cases pass
(ex1 scores 1.0); dev grade-local score 44/100.
