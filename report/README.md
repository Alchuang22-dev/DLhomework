# Homework reports

HW1 and HW2 have separate source files, figures and PDFs in `hw1/` and `hw2/`. Both use the ICLR 2026 style and bibliography files in `template/`.

Template source: [ICLR 2026 author guide](https://iclr.cc/Conferences/2026/AuthorGuide)
and [ICLR Master Template](https://github.com/ICLR/Master-Template/tree/master/iclr2026).
The `.sty` and `.bst` files were copied from the locally bundled ICLR 2026 template.

## Compile

From the repository root, build either report with pdfLaTeX and latexmk.

```sh
make -C report/hw1
make -C report/hw2
```

The PDFs are [HW1](hw1/main.pdf) and [HW2](hw2/report.pdf). Each build uses
the figures in its own report directory. To compile in another checkout, keep
the report directory and its sibling `template/` together.

This Mac already has TeX Live 2026 in `/Library/TeX/texbin`. If it is not on PATH:

```sh
PATH="/Library/TeX/texbin:$PATH" make
```

## Edit and refresh HW1

The following paths and commands are relative to `report/hw1/`.

- `main.tex`: title, student name/ID, package configuration, document structure.
- `sections/part1.tex`: embeds the two handwritten pages, followed by the SGD pseudocode for Task 1.3.4.
- `listings/sgd_pseudocode.py`: exact Python code block extracted from `../../hw1/HW1_Release/results/pseudocode.md`; update this snapshot if the source pseudocode changes.
- `figures/task1_handwritten.pdf`: unchanged copy of `../../hw1/HW1_Release/results/task1.pdf`.
- `sections/part2.tex`: completed NumPy implementation/check/training results.
- `sections/part3.tex`: completed Task 1/2 and inclusion of Task 3.
- `sections/task3_investigation.tex`: fixed-expert gate-weight experiment (Task 3.4.3), with one table and one figure.
- `prepare_gate_ablation.py`: rebuilds the Task 3.4.3 table/CSV and PDF/PNG figure from `data/gate_ablation.json`; `--refresh` updates the snapshot from the release results.
- `sections/ai_use.tex`: factual assistance disclosure requiring author review.
- `data/`: snapshots of the official result JSON files.
- `generated/`: tables generated from those JSON files.
- `figures/`: vector PDF figures suitable for the report.

To refresh from `../../hw1/HW1_Release/results/` after new experiments:

```sh
python prepare_results.py --refresh
```

To rebuild tables/figures from the included snapshots only:

```sh
python prepare_results.py
```

These commands need NumPy and Matplotlib. They never rerun training. Numerical
statements in the prose must be reviewed if refreshed experimental results change.
The bibliography currently cites the supplied course handout only; no unrelated
template/example references were carried into the report.

## Before submission

Replace the name/ID placeholders and review the results and AI Use Statement. This draft does not
claim those unfinished requirements have been completed or independently certify
compliance with the course's AI-use rules.
