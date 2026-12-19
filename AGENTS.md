# AGENTS.md

Checks: `pytest` · `ruff check .` · `python benchmarks/run_all.py --skip-damage`.
Every mechanical rule of this repository is a test (`tests/test_contracts.py`, `tests/test_repo_rules.py`, `tests/test_cli.py`, `tests/test_space_js.py`); if a change breaks one, fix the change.

Judgement calls the tests cannot make:

1. **Report, never repair.** rasterpair measures, explains and exits non-zero. Resampling, re-anchoring, cropping or rewriting user files belongs in a different tool.
2. **A check earns its place through the ablation.** Add it as a variant in `benchmarks/ablation.py`; keep it only if leave-one-out shows detections no other rule makes and no new false positives on the healthy categories. Origin, resolution, flip and bounding-box rules were removed because corner drift already implies them.
3. **Thresholds follow the damage curve** (`benchmarks/damage.py`), not intuition. A new default means re-running damage and ablation, then `scripts/report_tables.py`.
4. **Unknown is not wrong.** What cannot be verified (a world file without CRS) is `INFO`; only evidence of a defect may raise the verdict.
5. **Prefer a new example over a new special case.** A real-world failure goes into `examples/broken/` (via `scripts/make_examples.py`) and the corpus before code changes, so the ablation sees it.
