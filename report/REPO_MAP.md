# Repo map (triage for report)

**Read deeply**
- `drum_pca_pc/drum_pca_pc.ipynb` (code+markdown only; 33 cells, Steps 0-10; Step 10 empty) - final pipeline.
- `drum_pca_pc/pc_fast.py`, `parallel_pc_experiment/vectorized_pc.py` (687 lines), `parallel_pc.py`, `compare.py`, `standard_pc.py`, `timing.py`, `profile_parallel.py`, `README.md`.
- `presentations/week11/evidence/*.log|*.py` (order_test, compare_small_medium, vectorized_pc_real_data, latest_config_check).
- `drum_pca_pc/outputs/*.csv|json` (head/aggregate only): drum_pca_summary, drum_pc_graph_summary, pc_edges*, pc_dropped_nodes, pc_nodes.json, graphs_json/_all_drums.json (max_k), t2_index, flare_detection_events, confusion_matrix_{overall,per_unit,per_drum}, sensitivity_analysis, false_alarm_episodes, root_causes.
- `references/Literature/PC Literature Review.md`, `Parallel_PC_Review.html` (grep/head).

**Skim**
- Slides: week1 (PC), week4 (PCMCI+/VAR-LiNGAM/LSTE), week7 walkthroughs, week8/9 decks, week10/11 decks + `build_deck.py` (text only).
- `references/Previous Project Reports/*.pdf|pptx` (text head only), `references/CodeByTA/*` (Main.py, R scripts: grep).
- `src/causal_bench/algorithms/*`, `eda/hotelling.py` (docstrings), `unit_drum_grouping/*.json` (counts only).
- `drum_pca_pc/autocorr_sweep.py`, `outputs/autocorr_sweep/` (head).

**Ignore**
- Binaries: *.pkl, *.npy, *.parquet, *.png (except copy for figures), outputs/t2/, checkpoints, graphs_png.
- `drum_pca_pc.backup.ipynb`, `presentations/reference_ppt/` (unrelated McKinsey PDFs), Dataset_HPCL, .env, venv.
- Literature PDFs (no pdftotext available; cite from markdown review only).

**Tooling**: no pdflatex/latexmk/tectonic/pdftotext on this machine. Report written as .tex only; not compiled.
