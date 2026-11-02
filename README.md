# From Point Estimates to Uncertainty-Informed Quickscan Analyses: A Monte Carlo Approach for EE-MRIO Models

**Authors:** Mohamed Badr, Konstantin Stadler, Juudit Ottelin.  


## Overview

This repository implements a Quickscan approach for estimating changes in EU consumption-based environmental footprints under demand-side, production-side and combined interventions, and examines uncertainty arising from sampled intervention assumptions using Monte Carlo simulation. The examples comprise a dietary shift, a shift from air to rail transport, reduced beef-production GHG intensity, and their combination. Results cover GHG emissions, land use, blue-water consumption and material use. The central contribution is a practical, computationally efficient way to propagate uncertainty in intervention assumptions through a large EE-MRIO model, rather than treating each intervention as a single deterministic estimate.

The implementation uses **EXIOBASE 3.9.6, 2021, product-by-product**. The dataset is **not included** in the repository and must be acquired separately under its applicable access and licensing conditions.



### Point Estimates vs. Monte Carlo Results

Conventional MRIO-based tools typically present the estimated mitigation potential of policy interventions as deterministic point estimates, as illustrated below.

![Reference-case results](analysis_outputs/figures/fig1.png)

However, these estimates depend on several assumptions and parameters that are inherently uncertain, including intervention uptake, the magnitude of behavioural or technological changes, and rebound effects. Representing mitigation potential through a single estimate may therefore obscure the range of possible outcomes.

To address this limitation, the proposed framework incorporates uncertainty through Monte Carlo simulation, producing distributions of mitigation outcomes rather than single point estimates. This provides a more transparent representation of uncertainty and allows users to assess the sensitivity of estimated reductions to the underlying assumptions.

![Monte Carlo results](analysis_outputs/figures/fig3.png)

## Main files

| File | Purpose |
| --- | --- |
| `interventions.py` | Defines sector masks, target regions, scenario assumptions, and `Intervention` factory functions. |
| `quickscan_core.py` | Loads the shared model conventions and implements baseline footprint precomputation, demand transformations, and low-rank intervention calculations. |
| `run_example.py` | Loads EXIOBASE, constructs the three component interventions, evaluates the four reference cases, and writes `results_quickscan_reference.csv`. |
| `run_mc.py` | Samples scenario parameters and runs the parallel Monte Carlo experiment with checkpoint/resource logging. |
| `analysis.py` | Produces manuscript-oriented figures, statistical summaries, sensitivity analyses and convergence diagnostics from the simulation outputs. |
| `environment.yml` | Conda environment definition for Python and required numerical, MRIO and plotting libraries. |


## 1. Obtain the input data and prepare the repository

Put these scripts in one project directory. Download the product-by-product EXIOBASE 3.9.6 input–output table for 2021 (`IOT_2021_pxp.zip`) and place it where `quickscan_core.py` expects it:

```text
project-parent/
├── EXIOBASE_v_3_9_6/
│   └── IOT_2021_pxp.zip
└── Quickscan_monte_carlo/
    ├── interventions.py
    ├── quickscan_core.py
    ├── run_example.py
    ├── run_mc.py
    ├── analysis.py
    ├── environment.yml
    └── README.md
```

The current input path is defined at the beginning of `quickscan_core.py`:

```python
EXIO_RAW_PATH = '../EXIOBASE_v_3_9_6/IOT_2021_pxp.zip'
```


## 2. Install the software

### Conda / Miniforge (recommended)

```bash
cd Quickscan_monte_carlo
conda env create -f environment.yml
conda activate quickscan
python -c "import numpy, pandas, scipy, pymrio, psutil, statsmodels, matplotlib, threadpoolctl; print('Environment OK')"
```

To update an existing environment after editing the file:

```bash
conda env update -f environment.yml --prune
```

### Alternative: Python `venv` (including shared servers without Conda)

```bash
cd Quickscan_monte_carlo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy pymrio psutil threadpoolctl matplotlib statsmodels
python -c "import pymrio, psutil, statsmodels; print('Environment OK')"
```

Activate the same environment each time you reconnect to the server. The exact dependency versions may need adjustment for the installed Python version and the server platform.

## 3. Define an intervention

An intervention is a factory function in `interventions.py` that receives the model's technical-coefficient table `A` and region names, and returns a `quickscan_core.Intervention` instance. Sector selection uses `make_products_mask(A, names)`, where `names` is a list of substrings matched against EXIOBASE product labels. **Inspect the actual labels in your EXIOBASE data before changing targets.**

For example, the implemented air-to-rail intervention follows this pattern:

```python
def my_air_to_rail(A, regions):
    red = ["Air transport services"]
    inc = ["Railway transportation services", "Other land transportation services"]
    return Intervention(
        region_prod=["EU"],
        region_cons=["EU"],
        Reduction_A=1.0,
        Reduction_S=1.0,
        Reduction_Y=0.80,          # retained demand fraction: 20% reduction
        shift_deflation=0.90,     # fraction of saved spending assigned to substitutes
        products_reduce=make_products_mask(A, red),
        products_increase=make_products_mask(A, inc),
        sectors_target_AS=np.zeros(200, dtype=bool),
        name="my_air_to_rail",
        description="Shift air-transport demand to rail and land transport",
        rebound_share=1.0,
        penetration=1.0,
        change_Z=False,
        change_S=False,
    )
```

Paste this function into `interventions.py` (which already imports `Intervention`, `make_products_mask`, and `numpy as np`). The most important fields are:

- `Reduction_Y`: **fraction of the targeted demand remaining**, not the reduction percentage (`0.80` means a 20% cut).
- `Reduction_S`: **fraction of targeted environmental intensity remaining** (`0.65` means a 35% reduction).
- `products_reduce` / `products_increase`: EXIOBASE product categories affected by the demand substitution.
- `shift_deflation`: fraction of released expenditure assigned to substitute products; the remaining eligible expenditure is allocated through the rebound mechanism.
- `change_Z=True`: demand and selected intermediate-input columns are modified, requiring the low-rank structural update.
- `change_S=True`: environmental-intensity (S-only) intervention; the implemented beef case affects matching producing sectors across **all EXIOBASE regions**, not only EU production.
- `sectors_target_AS`: the output sectors whose intermediate-input columns are affected when `change_Z=True`.

For a **Y-only** scenario, use `change_Z=False`, `change_S=False`, and an all-false `sectors_target_AS` mask. For the implemented **S-only** beef scenario, set `change_S=True`, `Reduction_S` to the retained intensity factor, and supply the beef sector mask as in `lower_beef_emissions()`. For a **Z+Y** dietary scenario, consult `diet_shift_vegetarian_20()`; it modifies the selected EU hospitality columns as well as EU household demand.

**Important implementation constraint:** The current `FastQuickscan` core is optimized specifically for the existing dietary Z+Y intervention, air-to-rail Y-only intervention and beef GHG S-only intervention, plus their combination. Merely adding a factory function to `interventions.py` or its `ALL` list does **not** make a new scenario runnable. For a new scenario, update `load_model()` in `run_example.py` and the corresponding scenario branches/basis calculations in `FastQuickscan` (`quickscan_core.py`), then add its name and sampling logic to `run_mc.py`. New structural target columns or new environmental-intensity targets require appropriate core modifications and validation. Do not assume the hard-coded masks or precomputed low-rank basis will automatically generalize.

## 4. Run the reference cases

First verify that the input path and dependencies work:

```bash
python run_example.py
```

This loads EXIOBASE, creates the existing three intervention components, computes the four reference-case scenarios (`diet`, `transport`, `beef`, `combined`) and writes:

```text
results_quickscan_reference.csv
```

Check the resulting values and targeted sectors before launching a large Monte Carlo job.

## 5. Specify Monte Carlo distributions and iteration count

In `run_mc.py`, the current settings are Python constants near the top:

```python
N = 10_000                  # iterations PER scenario; change to 50_000 to reproduce the paper's final scale
RNG_SEED = 1234
PROGRESS_EVERY = 1_000
CHUNK_SIZE = 200
WORKERS = int(os.environ.get('QUICKSCAN_WORKERS', '50'))
SCENARIOS = ('diet', 'transport', 'beef', 'combined')
```

`draw_params(rng, scenario)` defines the random input distributions. In the current supplied code:

```python
if scenario == 'diet':
    return dict(penetration=rng.uniform(.20, .60),
                rebound_share=rng.uniform(.10, .90))
if scenario == 'transport':
    return dict(transport_Ry=rng.uniform(.70, .90),
                rebound_share=rng.uniform(.10, .90))
if scenario == 'beef':
    return dict(beef_Rs=rng.uniform(.50, .75))
if scenario == 'combined':
    return dict(penetration=rng.uniform(.25, .70),
                rebound_share=rng.uniform(.10, .90),
                transport_Ry=rng.uniform(.70, .90),
                beef_Rs=rng.uniform(.50, .75))
```

Here `transport_Ry` and `beef_Rs` are **remaining fractions**, not reduction fractions. For example, `beef_Rs=0.65` means a 35% GHG intensity reduction, and `transport_Ry=0.8` means a 20% demand reduction. 

To change a distribution, edit the appropriate `rng.uniform(lower, upper)` call. For other distributions, use another `numpy.random.Generator` method (e.g. `rng.beta(...)`) and ensure resulting samples satisfy the core's expected parameter bounds. Within a run, the combined scenario's dietary penetration is also used to scale its transport change; one rebound draw controls the combined demand reallocation. The four scenarios draw parameters in the order listed in `SCENARIOS`.

**Example: 50,000 runs per scenario.** Set `N = 50_000` in `run_mc.py`, keeping `PROGRESS_EVERY = 1_000` and `CHUNK_SIZE = 200`. The script requires `N` to be divisible by `PROGRESS_EVERY` and `PROGRESS_EVERY` to be divisible by `CHUNK_SIZE`. Four scenarios × 50,000 runs × four indicators produce 800,000 output rows.

## 6. Deploy on a Linux server and assign CPU workers

The Monte Carlo runner is written for Linux/Unix multiprocessing with the **`fork`** start method. It loads the large EXIOBASE model once in the parent process, then makes it available to worker processes via copy-on-write memory. This reduces repeated model-loading overhead. The core also precomputes baseline multipliers (`S L`), EU demand-response vectors, and the reduced matrices used in the Woodbury/low-rank update for the structural dietary intervention. This avoids recomputing a full 9,800 × 9,800 Leontief inverse in each draw. The GPU is not used by the current runner.

Copy the project directory to a Linux server using your preferred transfer method, for example **from your local terminal**:

```bash
scp -r Quickscan_monte_carlo username@server.example.org:~/
```

Log in and prepare the environment:

```bash
ssh username@server.example.org
cd ~/Quickscan_monte_carlo
# Activate the Conda environment, OR:
source .venv/bin/activate
```

Check the available CPUs and memory:

```bash
nproc
free -h
```

**Choose workers explicitly**. The following runs up to 20 worker processes (plus the parent), even if the machine has more cores:

```bash
QUICKSCAN_WORKERS=20 python -u run_mc.py
```

To use 50 workers, as in the reported large-server analysis:

```bash
QUICKSCAN_WORKERS=50 python -u run_mc.py
```

The script itself forces BLAS and similar numerical thread pools to one thread per process. On a shared server, use no more workers than the CPUs allocated to your job and leave room for memory and other users. If your job scheduler allocates cores via Slurm, request the CPUs there and set `QUICKSCAN_WORKERS` accordingly; follow your institution's allocation and memory policies.

For persistent interactive sessions, `tmux` can keep the run active after an SSH disconnect:

```bash
tmux new -s quickscan
QUICKSCAN_WORKERS=20 python -u run_mc.py 2>&1 | tee quickscan.log
# Detach: Ctrl+B, then D
# Reconnect later:
tmux attach -t quickscan
```

`tmux` does **not** replace a batch scheduler or grant additional CPU resources. On managed HPC systems, use the approved Slurm/PBS workflow instead.

**Resuming and output safety:** The supplied `run_mc.py` writes the main CSV with mode `'w'` and starts from the beginning on each launch; it does **not** resume an interrupted run from a checkpoint. Move or rename existing result files before restarting if you need to retain them. Checkpoint entries in `results_quickscan_resources.csv` are progress/resource records, not restartable model states.

## 7. Inspect results and resource use


The Monte Carlo runner produces the following CSV files:

| Output | Contents |
| --- | --- |
| `results_quickscan_mc.csv` | Complete Monte Carlo results, including sampled parameters and footprint estimates for each intervention, iteration, and environmental indicator. |
| `results_quickscan_resources.csv` | Computational performance records, including runtime, CPU usage, memory consumption, and progress checkpoints. |

**Note:** The complete Monte Carlo results (`results_quickscan_mc.csv`) could not be uploaded to GitHub due to file size limitations but are available from the authors upon request.


Use the wall-clock measurements when discussing elapsed runtime. Summing resident set size (RSS) across forked workers **double-counts shared memory**; the script also reports unique set size (USS) and proportional set size (PSS) where available. Memory measurements are samples at task completion, not guaranteed peak allocations. The total elapsed runtime also includes EXIOBASE loading, which can be a material fraction of a highly optimized simulation.

## 8. Create figures, tables and sensitivity/convergence diagnostics

Ensure the manuscript analysis script is named `analysis.py`. From the project directory, with the expected CSV inputs present:

```bash
python analysis.py
```

The manuscript-oriented script reads the reference, Monte Carlo and resource CSV files and creates `analysis_outputs/figures/` and `analysis_outputs/tables/`. It produces footprint comparisons, scenario distributions, parameter correlations, sensitivity analyses, convergence checks, and runtime plots. 

To retrieve results from a server to your local machine, run this **locally** (not inside the server's SSH shell):

```bash
scp username@server.example.org:~/Quickscan_monte_carlo/results_quickscan_*.csv ./
scp -r username@server.example.org:~/Quickscan_monte_carlo/analysis_outputs ./
```

## Reproducibility and interpretation

Set the random seed (`RNG_SEED`) to make sampling reproducible. The parent generates draws sequentially and passes fixed chunks to the workers; changing the number of workers does not change the parameter draws. The Monte Carlo 2.5th–97.5th percentile range is an **empirical interval of simulated outcomes under the chosen input distributions**, not a confidence interval for structural uncertainty in EXIOBASE. Convergence should be checked for each new intervention and sampling design; 50,000 iterations were used for the final manuscript analysis, but the required number may differ with computational resources and the desired numerical precision.



## Licence and Usage

This project is open-source and freely available for academic, research, educational, and other non-commercial purposes. Commercial use requires prior permission from the authors.

Users are encouraged to adapt and extend the framework for their own applications. When using the code or methodology in academic work, please cite the following paper:

**Badr et al. (under review).** *From Point Estimates to Uncertainty-Informed Quickscan Analyses: A Monte Carlo Approach for EE-MRIO Models.* Journal of Industrial Ecology.

As the framework builds on the original Quickscan methodology, users are also encouraged to cite:

Wood, R., Moran, D., Stadler, K., et al. (2018). Prioritizing Consumption-Based Carbon Policy Based on the Evaluation of Mitigation Potential Using Input-Output Methods. *Journal of Industrial Ecology*, 22, 540–552.

https://doi.org/10.1111/jiec.12702

The software is provided "as is", without warranty of any kind. Users are responsible for assessing the suitability of the framework, input data, and assumptions for their particular applications.
