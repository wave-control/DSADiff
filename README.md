# DSADiff

## Installation

```bash
pip install -r requirements.txt
```

If a package is missing, install it with `pip install`.


## Data

Place datasets under `data_text/` inside this repository:

```
DSADiff/
  data_text/
    perov_5/
      train.csv
      val.csv
      test.csv
    carbon_24/
    mp_20/
  train.py
```

`train.py` and `evaluate.py` read `data_text/` relative to the project root. 

`<Dataset>` is one of: `perov_5`, `carbon_24`, `mp_20`.

## Train

```bash
python -W ignore train.py --dataset <Dataset> --batch_size 512 --epochs 500 --use_dsadiff
```

Checkpoints are saved under `out/<Dataset>/<date>/<time>/` (`model_<epoch>.pt` and `model_final.pt`).


## Evaluate (CSP)

Replace `<saved_model_path>` with a checkpoint from `out/`, e.g. `out/perov_5/<date>/<time>/model_final.pt`.

k = 1:

```bash
python -W ignore evaluate.py --model_path gen/ --chkpt_path <saved_model_path> --tasks csp --num_evals 1 --dataset <Dataset> --batch_size 1024 --timesteps 1000
python compute_metrics.py --root_path gen/<Dataset>/ --tasks csp
```

