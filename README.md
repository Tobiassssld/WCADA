# WCADA — Community-Aware Anomaly Detection in Weighted Networks

**Nael Belhaj Haddou and Yutao Liu** · Leiden University · MSc Computer Science, 2025

Research code accompanying a two-person course project for *Social Network Analysis for Computer Scientists (SNACS)*. The project extends Community-Aware Detection of Anomalies (CADA) to weighted networks (WCADA) and investigates whether community-level and local ego-network anomaly scores provide complementary information.

[Course paper (PDF)](paper/SNACS_Project.pdf) · [Implementation notes](REPRODUCIBILITY.md)

## Method

CADA measures how a node distributes its connections across communities. WCADA substitutes summed interaction weights for edge counts. We compare Louvain and Infomap community partitions, the course implementation of OddBall, and a linear ensemble of independently normalized WCADA and OddBall scores.

The synthetic evaluation uses weighted LFR networks with three injected anomaly families: random connections, replacement of low-degree nodes, and amplified edge weights. The real-world evaluation uses the Enron email network. Structural anomaly scores indicate deviations from network patterns; they do not establish malicious intent or misconduct.

## Results

These figures are archived outputs of the 2025 course experiments, not results from the revised runner. Known discrepancies between the original code and the paper are documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

| Detector comparison | Ensemble coefficient sweep |
|---|---|
| ![Original random anomaly comparison](results/figures/experiment1_random.png) | ![Original replacement anomaly ensemble](results/figures/experiment2_replace.png) |

All six original figures and two numerical arrays are preserved in [`results/`](results/). The original study found that local and community-aware detectors emphasize different anomaly types. The Enron experiment is illustrative, without comprehensive ground-truth labels; the paper reports rankings and top-set overlap, not classification accuracy.

## Quick start

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run a small synthetic experiment (Louvain-only, one repetition; not the paper configuration):

```bash
python experiments/run_experiments.py --experiment 2 --nodes 300 --repeats 1 --louvain-only --output runs/smoke
```

Run the revised full synthetic configurations (10,000 nodes, ten repetitions, including Infomap):

```bash
python experiments/run_experiments.py --experiment 1 --seed 42 --output runs/exp1
python experiments/run_experiments.py --experiment 2 --seed 42 --output runs/exp2
```

Full experiments are computationally expensive. Outputs include configuration, axis metadata, numerical arrays and plots. Choose a new output directory for each run. These commands produce revised experiments, not exact reproductions of the archived figures.

For Enron, obtain the source corpus separately and follow [data setup](data/README.md).

```bash
python scripts/preprocess_enron.py --maildir /path/to/maildir --output data/enron_edgelist.tsv
python experiments/run_experiments.py --experiment 3 --output runs/enron
```

## Repository structure

| Path | Purpose |
|---|---|
| `src/` | CADA/WCADA, OddBall, graph generation and ranking metrics |
| `experiments/` | Revised experiment runner |
| `scripts/` | Enron header preprocessing |
| `tests/` | Core correctness and input-handling tests |
| `results/` | Original course-project result artifacts |
| `paper/` | Original joint course report |

## Reproducibility status

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the validation scope and differences from the original course experiments.

## Authorship and citation

Joint course project by **Nael Belhaj Haddou and Yutao Liu**. No software reuse license has been selected; contact the authors for reuse permissions.
