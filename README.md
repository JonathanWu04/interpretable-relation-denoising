# A Lightweight Noise Filter for Distant Supervision

A sentence can mention two entities without expressing the relation assigned to them. This project tests how much label noise a CPU-based filter can remove while preserving correctly labeled examples. It began as an NLP course project at New York University. The [contribution record](docs/PROVENANCE.md) describes the team's original work and the subsequent implementation and evaluation.

[Repository paper (PDF)](report/technical_report.pdf) · [LaTeX source](report/latex/main.tex) · [Detailed experiment results](report/technical_report.md)

## From hand-written rules to local context

We first scored cues such as entity order and relation keywords by hand. Many clean and noisy examples had the same score, limiting what a threshold could separate. We then fitted logistic regression to the rule features to learn their weights from annotated examples. Finally, we added sparse features for words and word pairs from the text between and around the two mentions. Entity names are masked, and the model learns which expressions are informative for each candidate relation.

### Results at a 90% clean-retention target

All three filters were evaluated on the same five outer folds, with all annotations from each sentence kept together. Clean retention is the percentage of correctly labeled examples kept. Noise removal is the percentage of mislabeled examples discarded. Retained-set purity is the percentage of kept examples that are correctly labeled.

| Evaluation | Filter | Clean retained | Noise removed | Retained-set purity |
| --- | --- | ---: | ---: | ---: |
| Development (4,241) | Hand-weighted rules | 97.99% | 2.00% | 75.19% |
| Development | Rules-only logistic regression | 90.94% | 19.58% | 77.42% |
| Development | Rules + relation-conditioned context | 89.93% | 31.84% | 80.00% |
| Main diagnostic test (3,966) | Hand-weighted rules | 97.09% | 2.04% | 75.15% |
| Main diagnostic test | Rules-only logistic regression | 90.36% | 21.86% | 77.92% |
| Main diagnostic test | Rules + relation-conditioned context | 92.37% | 30.44% | 80.20% |

Cutoffs were selected on development data, separately for no-relation (NA) and other labels. At the same target, adding context raised development noise removal by **12.26 percentage points** over rules-only logistic regression. On the main diagnostic sample, the full model **kept 60 more clean examples and removed 84 more noisy ones**. This sample excludes sentences found in development. The official test data had been examined earlier in the project.

### Where the result changes

On a separate noise-enriched sample of 297 examples, rules-only logistic regression removed more noisy labels (41.53% versus 33.88%), while the full model kept more clean labels (91.23% versus 88.60%). In the development ablation, removing the hand-written rule features from the model with relation-conditioned words and word pairs changed noise removal from 31.84% to 31.75%. The study measures label validity. The effect of filtering on a downstream relation extractor remains open.

### Evaluation and runtime

The release compares six filters under three objectives, targeting 90% or 95% clean retention or 90% noise removal. Learned models use three inner sentence-grouped folds for choosing regularization strength. The full model occupies 4.09 MB as JSON. In a single-threaded run on macOS (ARM64), scoring 4,050 examples took a median of 0.255 seconds over four measurements. The timing covers feature extraction, scoring, and decisions. Disk I/O was excluded.

[Frozen protocol](configs/protocol.json) · [Complete metrics](results/20261114/results.json) · [Bootstrap intervals](results/20261114/oof_paired_bootstrap.json) · [Timing record](results/20261114/timings.json) · [Model weights](results/20261114/models/context_lr.json)

## Reproduce the results

Run these commands from the repository root using Python 3.12 for the locked environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
```

To check the bundled results against the saved decisions, run:

```sh
python scripts/verify_release.py results/20261114
```

To rerun training and evaluation, download the [authors' ARNOR 2.0 data](https://github.com/PaddlePaddle/Research/tree/master/NLP/ACL2019-ARNOR). The download script checks every expected file against its recorded size and SHA-256 digest before writing the verified files to the destination.

```sh
python scripts/download_data.py --out data/arnor
python -m relden.experiment --data-dir data/arnor --out results/reproduction
python scripts/verify_release.py results/reproduction
```

## Score new examples

The command below reads ARNOR-format input and writes one decision per relation mention. Use a new destination for the data download, each experiment run, and the inference output file.

```sh
relden --model results/20261114/models/context_lr.json \
  --input data/arnor/test.json --output decisions.jsonl --policy retain90
```

The inference command uses the sentence, entity spans, and candidate relation. Gold validity labels are optional. It returns `abstain` when the entity mentions cannot be located unambiguously. [Reproduction and input details](docs/REPRODUCIBILITY.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| [src/relden](src/relden) | Data validation, features, models, evaluation, and inference |
| [configs](configs) | Evaluation protocol and dataset checksums |
| [results/20261114](results/20261114) | Metrics, model exports, and per-example decisions |
| [report](report) | Repository paper, LaTeX source, and experiment notes |
| [scripts](scripts) · [tests](tests) | Download, reporting, verification, and tests |
| [docs](docs) | Reproduction instructions and project provenance |

The corpus comes from Jia et al. (ACL 2019). [ARNOR paper](https://aclanthology.org/P19-1135/)
