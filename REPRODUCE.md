# Reproduce the next-day LSTM comparison

Use Python 3.12 and run these commands from the extracted study directory. Install the packages once. The forecast models and scoring commands then run offline using the included data panel and checkpoints.

```shell
python -m pip install -r requirements.txt
python evaluate_study.py --self-test
python evaluate_study.py --output replay_evaluation
```

The second command tests the statistical calculations. The third independently joins the saved model predictions to the actual next-session stock-minus-SPY return for every stock and date. It recomputes the model scores, paired intervals and multiple-comparison adjustments. The published run is in `evaluation/`.

## Refit all three model families

These commands regenerate development selections and held-out predictions in the respective results directories. Run them in a second extracted copy to retain the published outputs for comparison.

```shell
python mean_model.py validate
python mean_model.py evaluate
python frozen_head.py
python direction_model.py select
python direction_model.py evaluate
python evaluate_study.py
python content_check.py
```

The residual-return and calibrated-head families use a two-seed price LSTM trained through 2021. The direction family trains LSTMs directly on the next-day outperformance label. The calibrated-head and direction families refit with matured labels each year. The residual-return family fixes its correction before 2024. Candidate grids, temporal splits and training rules are in the [study protocol](PROTOCOL.md), [residual-return protocol](MEAN_PROTOCOL.md) and [direction protocol](DIRECTION_PROTOCOL.md).

## Replay the new-issuer tests

Run the commands below on another extracted copy. Each transfer uses the bundled price histories, article counts and frozen numerical FinBERT inputs for the 12 additional companies. All fitted transformations and forecast weights come from the original 29 companies.

```shell
python transfer_model.py --check --external external/data.npz
python gated_model.py develop
python gated_model.py transfer
python sequence_transfer.py fit
python sequence_transfer.py primary
python sequence_transfer.py external
python external_dense.py
python external_evaluate.py
```

The first command also checks the implementation against all 21,170 original-cohort forecasts for each of four reference models. The final command pairs the three transfer methods and adjusts their directional tests of RMSE improvement for multiple comparisons. [Transfer design](external/PROTOCOL.md) · [Supplementary comparison design](external/SECONDARY.md)

## Inputs

The package includes the prepared price and news panel, the frozen LSTM checkpoints and the training transformations needed for forecast replay. The panel covers 29 stocks, uses the SPY trading calendar, and aligns headline features to the first trading session after their recorded availability date. Original archives changed from FNSPID headlines to retrospective publisher-filtered Google News searches in 2024. The inputs describe this fixed universe and available archive. Each validation and evaluation uses only prior labels for fitting.

The optional `prepare_data.py` script documents how the numeric panel was originally built. Its `--source-root` option expects the original research archives; every forecasting and evaluation command above works directly from the included panel. [Input hashes, fields and coverage](data/provenance.json)
