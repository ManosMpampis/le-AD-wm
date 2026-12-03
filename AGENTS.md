# AGENTS.md

This repository uses Python and PyTorch to test LeWM approaches to time-series anomaly detection. The integration is being rebuilt around the workflows below. When reconnecting components, preserve experiment behavior and focus changes on the interfaces between them.

## Intended workflow

- **Entry point.** Run one-phase configs with `lewm.py --config` and two-phase configs with `lewm_reconstruction.py --config`. The two-phase wrapper defaults to SMD reconstruction and passes the best-validation checkpoint into the second phase. Set `pretrained_stage` when the saved stage name differs from the destination stage. `Scorer.py` runs final calibration and evaluation and can replay a saved inference checkpoint.
- **Configuration and construction.** Keep one YAML file per experiment under `configs/`. Give each phase its own backbone, encoder, score mode, optimizer, and scheduler. Start with `utils/config.py` when changing config resolution or run paths, `utils/common_config.py` for data and training factories, and `models/builders.py` for model construction.
- **Training.** `Trainer` in `utils/trainer.py` owns the fit loop, validation loss, evaluation cadence and checkpoint lifecycle. It delegates anomaly evaluation to `Evaluator` and snapshot writes to `Checkpoints` in `utils/checkpointing.py`. Keep validation loss, calibrated test metrics and oracle test metrics distinguishable in logs and checkpoint metadata. Treat encoder transfer and full-run resume as distinct operations.

## Scoring, evaluation and online inference

- **Model scoring.** Put model-specific training and anomaly scoring in `models/` and objectives in `losses/`. The shared inference path calls `model.score` with tensors shaped `(batch, channels, time)`. When wiring a model, verify that the loader yields the expected inputs, the loss consumes the training outputs, and the score rows supplied to the aggregator have a defined time axis and placement within the input window.
- **Aggregation.** `TimeseriesAggregator` in `utils/timeseries_aggregation.py` maps window scores onto a timestep or window axis and tracks overlap and coverage. Use it for both chronological online updates and full-series evaluation. Keep state independent per stream and plan, and reset it when starting a new series or pass.
- **Evaluation plans.** `Evaluator` in `utils/evaluator.py` can run several named plans against the same model. Each plan combines its own `TimeseriesAggregator` with `MappingDataset` in `data/mapping_dataset.py`, which rewindows inputs and maps labels onto the score axis. Keep scores and labels aligned through stride, crop, latency and coverage. Fit normalization on the training split and reuse it for later splits. Calibrate each plan on train-side data. Report thresholds derived from test labels separately as oracle results.

## Verification

Run checks from the repository root with `./venv/bin/python` when the local environment is available. Use `.python-version` and `requirements.txt` when setting up an environment. The existing checks are standalone `tests/check_*.py` scripts. Run the scripts that cover the interfaces you touch and report any baseline failures you encounter.

For a workflow change, verify the affected public entry point with a short CPU run and small data. Check that it builds the selected model, trains and validates, writes a checkpoint, and can load it for the requested resume or scoring path. For multi-phase runs, verify the checkpoint passed between phases. When changing evaluation cadence, exercise an epoch with evaluation and one without it. For evaluation changes, use a small labeled series to check score and label alignment, calibration and agreement between full-series and incremental aggregation for the same windows.

## Agent files

Keep agent notes, research, specs, tickets, experiment reports and their helper files under `AGENTIC_DOCS/`. Put shared project context at its root and use a dedicated subdirectory for each distinct topic. Add a short Markdown file describing what belongs in each new subdirectory. Put changes to project scripts alongside the code they serve and verify them there. Keep datasets and generated run outputs out of Git, and preserve existing local `datasets/` and `results/` links.
