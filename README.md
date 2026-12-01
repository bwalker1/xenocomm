# XenoComm

XenoComm identifies human-to-mouse signaling in xenograft single-cell RNA-seq
data using a Bayesian model of ligand abundance, receptor expression, and
downstream target programs.

## Installation

Use Python 3.11 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate` instead.

The full setup includes XenoComm and the Python dependencies for the
CellChat/LIANA comparison. Put `R` and `Rscript` on `PATH` before installing.

On Ubuntu 24.04, install R and the native build dependencies first:

```bash
sudo apt-get update
sudo apt-get install -y python3-dev r-base r-base-dev build-essential gfortran cmake pkg-config \
  libcurl4-openssl-dev libssl-dev libxml2-dev libffi-dev libreadline-dev \
  libfontconfig1-dev libfreetype6-dev libpng-dev libtiff-dev libjpeg-dev \
  libharfbuzz-dev libfribidi-dev libglpk-dev
```

In the activated environment on Linux, configure R and a writable R library,
then install the Python dependencies and CellChat:

```bash
export R_HOME="$(R RHOME)"
export LD_LIBRARY_PATH="$R_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export R_LIBS_USER="$VIRTUAL_ENV/lib/R/library"
mkdir -p "$R_LIBS_USER"
python -m pip install --upgrade pip
python -m pip install '.[comparison]'
Rscript scripts/install_cellchat.R
```

Set the R environment variables again when starting a new shell to run the
comparison notebook. Other operating systems need equivalent R development
tools and native libraries.

This installs LIANA 1.7.3 and CellChat 2.2.0.9001. For NVIDIA GPU support on
Linux or WSL2, use `'.[gpu,comparison]'` instead of `'.[comparison]'`.

To install only the `xenocomm` Python package without the R/comparison
dependencies, run `python -m pip install .` (or `python -m pip install '.[gpu]'`
for GPU support).

## Data and notebooks

Download `xenocomm-core.tar.gz` and optionally `xenocomm-mixture-checkpoints.tar.gz`
from the [XenoComm reproduction data record](https://zenodo.org/records/24630750).

The archives already contain a leading `notebooks/` path. Strip that component
when extracting into `reproduction-data/` at the repository root (the directory
expected by the notebooks), so `notebooks/` contains only the six notebooks:

```bash
mkdir -p reproduction-data
tar -xzf xenocomm-core.tar.gz -C reproduction-data --strip-components=1
# Optional full mixture reanalysis; either extraction order works:
tar -xzf xenocomm-mixture-checkpoints.tar.gz -C reproduction-data --strip-components=1
```

`xenocomm-core.tar.gz` contains 119 files: eight inputs, saved checkpoints for
five notebooks, and two summary tables for the mixture figures.
`xenocomm-mixture-checkpoints.tar.gz` contains 240 files: state and posterior
arrays for all 120 mixture fits.

| Notebook | Manuscript figures | Analysis |
| --- | --- | --- |
| [pdx.ipynb](notebooks/pdx.ipynb) | Figures 2–3 | Melanoma PDX ligand, receptor, and target analyses |
| [10x.ipynb](notebooks/10x.ipynb) | Figure 6 | Native 10x human–mouse mixture analysis |
| [bootstrap.ipynb](notebooks/bootstrap.ipynb) | Figure 5k–m | Cell and paired-sample bootstrap stability |
| [ablation.ipynb](notebooks/ablation.ipynb) | Supplementary Figure 8 | Receptor–target ablation across ten seeds |
| [mixtures.ipynb](notebooks/mixtures.ipynb) | Figures 5–6; Supplementary Figure 12 | PDX and 10x source-mixture studies |
| [comparison.ipynb](notebooks/comparison.ipynb) | Supplementary Figure 14 | Comparison with CellChat and LIANA |

Set `REUSE_CHECKPOINTS` in the first code cell of each notebook:

- `True` (default) loads completed fits from saved checkpoints. In
  `mixtures.ipynb`, the core archive alone plots from the precomputed summary
  tables, while extracting all 120 checkpoint directories recomputes the
  summaries from checkpoints.
- `False` refits models from scratch using the same inputs and writes outputs
  under `reproduction-data/outputs/`. In `comparison.ipynb`, this runs all five
  seeds for both comparators, with 100 CellChat bootstraps and 1,000 LIANA
  permutations per seed. Fresh results may vary across devices and numerical
  libraries.

## Use XenoComm with your data

When setting up custom human and mouse `AnnData` files, put raw counts in `.X`, gene symbols
in `var_names`, and Ensembl IDs in `var["gene_id"]` or `var["gene_ids"]`.

```python
import anndata as ad
import scanpy as sc
import xenocomm as xc

mouse = ad.read_h5ad("mouse_counts.h5ad")
human = ad.read_h5ad("human_counts.h5ad")
for data in (mouse, human):
    data.layers["counts"] = data.X.copy()
    data.raw = None
    sc.pp.normalize_total(data, target_sum=10_000)
    sc.pp.log1p(data)

network = xc.prepare_network(mouse, human)
abundance = xc.compute_ligand_abundance(
    mouse, human, network["ligands"], network["human_ligands"],
    network["ligand_receptor_matrix"],
)
model = xc.XenocommModel(mouse, **network, mean_ligand=abundance, epochs=5)
model.train()

results = xc.ligand_result_table(
    model.ligands, model.sample(2_000), model.mean_ligand_np,
    model.ligand_receptor_matrix_np,
    xc.get_receptor_sensitivity(model.get_parameters()),
)
results.loc[results["called"]].to_csv("xenocomm_ligands.csv", index=False)
```

The result table reports ligand effects, uncertainty, human signaling fractions,
and enrichment classifications.

The model defaults to batches of 1,024 mouse cells. If you pass `validation_mouse`
to `train`, its cell count must be a positive multiple of the model's batch size.
