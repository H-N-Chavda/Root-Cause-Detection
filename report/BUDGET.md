# Token budget log (estimate = characters/4)
| Phase | Agent | Files read | Est. tokens | Output |
|---|---|---|---|---|
| 0 | orchestrator | ls tree, notebook cell outline, parallel README | ~25k (incl. prompt/context) | main.tex, REPO_MAP.md, stubs |
| 1 | A Literature Scribe | PC lit review md, slides, docstrings | ~30k read (80k agent total) | intro.tex, background.tex |
| 1 | B Pipeline Engineer | notebook cells, pc_fast | ~30k read (94k total) | method.tex, app_pipeline.tex |
| 1 | C Algorithm Specialist | vectorized_pc, logs, deck | ~22k read (88k total) | algorithms.tex, app_algorithms.tex |
| 1 | D Results Analyst | outputs csv/json, decks | ~25k read (agent total n/a) | results.tex, discussion.tex, 4 figs |
| 2 | Reviewer | sections + repo greps | ~30k read (108k total) | fix list (40 items) |
| 2 | orchestrator | tex edits, abstract, conclusion, refs.bib | ~60k | - |
| | **Total (est., incl. agent totals)** | | **~550k** | over 400k target |
| 4 | orchestrator | t2 baselines script, edits | ~90k | final report, 18 pages |
