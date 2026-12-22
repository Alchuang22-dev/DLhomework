# Homework 3

Complete the three notebooks; no edits to the Python modules are needed. See `hw3.pdf` for tasks and AI rules.

## Setup

`hw3_data_model.zip` includes all required data, weights and tokenizers for TinyStories, IMDb, GPT-2 and DistilBERT-SST-2. Place it beside the `code/` folder and extract it:

```bash
unzip -o hw3_data_model.zip -d code
cd code
```

The extracted `data/` and `model/` folders should sit beside the notebooks. With Conda installed, run from `code/`:

```bash
conda create -n hw3 python=3.12 pip -y
conda activate hw3
python -m pip install -r requirements.txt
python -m ipykernel install --user --name hw3-notebook --display-name "Python (HW3 Notebook)"
python -m jupyterlab
```

Select **Python (HW3 Notebook)** and run cells in order. Part One uses CPU. For Parts Two and Three, set `DEVICE` to `auto`, `cpu`, `mps` or `cuda`.

## Part One

In `Part_One_Tokenizer.ipynb`, train BPE, compare it with the byte baseline and verify that decoding recovers each example exactly.

## Part Two

Complete the six functions in `Part_Two_Pretraining.ipynb` and run the CPU checks below each. Implement the five Transformer components and train the Transformer, then complete recurrent attention. This part uses the supplied reference tokenizer, independently of Part One.

Configure training in `pretrain/config.json` or `pretrain/config_small.json`. Train both models for 5,000 updates with the same settings; if resources are limited, use `MODEL_SIZE = "small"` and note it in the report. Add your inference experiment to this notebook.

The notebook displays selected settings, separate training and validation loss curves, and a final comparison of validation CE and perplexity.

## Part Three

In `Part_Three_Posttraining.ipynb`, implement the four objective functions and run their checks. It uses IMDb in `data/imdb/`, GPT-2 under `model/` and the frozen reward model in `model/distilbert-sst2/`. All GPT-2 parameters are trainable; DPO and GRPO each start from the SFT checkpoint.

Edit `posttrain/imdb_config.json` for reported runs. `QUICK=True` loads `posttrain/imdb_config_quick.json` for small tests; use `QUICK=False` and a new `RUN_NAME` for reported results. Hyperparameters and batch/step definitions appear in the notebook; the full configuration is saved to `OUT/config.json`.

Training and validation use disjoint, deduplicated subsets of IMDb train. All stages generate from the same eight LM-validation review prefixes, while DPO/GRPO training uses template prompts. The packaged test split is not used by this notebook. Sentiment reward does not measure fluency or consistency. GRPO plots reward per rollout and objective per optimizer update.

## Results and repeat runs

Results are saved under `outputs/part_one/`, `outputs/part_two/` and `outputs/part_three/`; Parts Two and Three save figures in `OUT/figures/`. To view a saved run without training, set its `RUN_NAME` and run only setup, configuration and **view-results** cells.

Use a new `RUN_NAME` for each training run, including after interruptions; runs cannot resume or overwrite existing results. After editing a function, rerun its cell and checks before training.

## Submit

Submit the three saved notebooks and `report.pdf`. Answer questions in order, include required work and results, and end with the AI Use Statement. You may clear large notebook outputs after adding results to the report. Exclude datasets, weights, checkpoints and virtual environments.
