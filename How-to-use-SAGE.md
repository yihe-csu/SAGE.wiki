## Install SAGE

Clone the repository to get SAGE and the example datasets. The commands below use Python 3.12 and the `sage` environment from the [README](https://github.com/yihe-csu/SAGE#installation).

```sh
git clone https://github.com/yihe-csu/SAGE.git
cd SAGE
conda create -n sage python=3.12
conda activate sage
python -m pip install .
```

SAGE supports CPU and CUDA. For GPU setup and optional dependencies, see [Advanced usage](https://github.com/yihe-csu/SAGE/blob/main/docs/advanced-usage.md#optional-dependencies).

## Prepare for the DLPFC tutorial

The DLPFC example uses Mclust. With R installed, run these commands from the repository root in the `sage` environment.

```sh
Rscript -e "install.packages('mclust', repos='https://cloud.r-project.org')"
python -m pip install ".[mclust]"
```

If rpy2 cannot find R, run `R RHOME` and set `R_HOME` to the directory it reports before starting Python.

Continue to [Tutorial 1 · Human DLPFC](https://github.com/yihe-csu/SAGE/wiki/Tutorial-1:-Application-on-10x-Visium-human-dorsolateral-prefrontal-cortex-%28DLPFC%29-dataset).
