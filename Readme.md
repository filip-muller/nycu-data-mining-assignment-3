# Human activity prediction based on wrist-worn-accelerometer data

Assignment 3 of Data Mining at NYCU Spring 2026. Consist of a Kaggle competition.

## How to run

```bash
pip install -r requirements.txt
# place the Kaggle data under data/train/train/User_* and data/test/test/User_*

python3 scripts/features.py        # build the 238-feature cache (data/features/)
python3 scripts/train.py --model blend   # 5-fold CV + writes submission to submissions/
```

`scripts/train.py` also accepts `--model lgbm` / `--model xgb`. The final
submission is the blend (public macro-F1 0.7857).

To reproduce every number and figure in the report:

```bash
python3 scripts/report_experiments.py    # writes plots/ and plots/results.json
```

See the full write-up in `report/report.pdf`. The optional GPU deep-learning
experiments (not part of the final model) live in `scripts/dl_all.py` and need
`requirements-dl.txt`.
