# GP_Bootstrap

Julia code accompanying the manuscript:

**Quantifying parameter and predictive uncertainty with generalised profiling**  
Matthew J. Simpson and Eamon Conway  
Queensland University of Technology, Brisbane, Australia.

## Overview

We combine generalised profiling with parametric bootstrap simulation to quantify parameter and predictive uncertainty for differential equation models. The code illustrates parameter estimation, practical identifiability, frequentist coverage of joint parameter confidence regions, and pointwise confidence and prediction intervals for three examples:

- Logistic growth with Gaussian observations.
- A three-compartment chemical reaction network with multinomial observations.
- An advection–diffusion PDE with Poisson observations.

## Repository organisation

| Directory | Contents |
| --- | --- |
| `01_Logistic` | Logistic growth notebook and production Julia script |
| `02_Compartment` | Compartment model notebook and production Julia script |
| `03_Advection_Diffusion` | Advection–diffusion notebook, production Julia script and saved main bootstrap results |
| `Coverage_Results` | Saved production coverage results and ADE merge log |
| `Figures` | Figures 1–9 from the manuscript |

## Software requirements

The notebooks have been tested using Julia 1.12.6 with the package environment specified in `Project.toml` and `Manifest.toml`. The original production coverage calculations used Julia 1.12.1.

To reproduce the figures, install [Julia](https://julialang.org/downloads/) and use Jupyter with a Julia kernel ([IJulia](https://github.com/JuliaLang/IJulia.jl)). Download or clone this repository, preserving its directory structure. The first code cell in each notebook activates the repository's Julia environment and installs any missing dependencies. Alternatively, from a terminal in the repository root, initialise the environment using:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Reproducing the figures

Open each notebook from its corresponding model directory and execute all cells in order using the Julia 1.12.6 kernel.

| Notebook | Manuscript figures |
| --- | --- |
| `01_Logistic/Logistic.ipynb` | Figures 1–3 |
| `02_Compartment/Compartment.ipynb` | Figures 4–6 |
| `03_Advection_Diffusion/Advection_Diffusion.ipynb` | Figures 7–9 |

The logistic and compartment notebooks each perform 1,000 main parametric bootstrap fits locally. By default, the advection–diffusion notebook loads the saved main bootstrap results (`ADE_LogD_LinearV_Main_Bootstrap.jld2`). To repeat the main ADE bootstrap experiment, set `recompute_main_bootstrap = true` in that notebook.

All three notebooks load the saved production coverage results rather than repeat the coverage experiments. No HPC access is required to reproduce the figures. Running the notebooks overwrites the corresponding PDFs in `Figures`.

## Coverage results

Each production coverage experiment comprises 500 completed outer simulations with 1,000 retained bootstrap estimates per outer simulation. The saved JLD2 files contain the parameter estimates, bootstrap estimates, empirical coverage probabilities and Monte Carlo standard errors.

| Example | Empirical coverage at nominal 95% | Figure |
| --- | ---: | --- |
| Logistic growth | 0.958 | 2 |
| Compartment model | 0.950 | 5 |
| Advection–diffusion | 0.976 | 8 |

Original archive filenames are retained for provenance. In particular, the compartment filename includes `bw2`, but the stored bandwidth scaling factor is 1 (unscaled Scott bandwidths).

## Repeating the production coverage experiments

The original production scripts are provided for researchers who wish to repeat the full experiments. These calculations are computationally expensive and are not needed to reproduce the figures. The logistic coverage calculation was performed locally; the compartment and advection–diffusion coverage calculations were performed using HPC resources.

The scripts write results and checkpoints to the current working directory. To avoid overwriting the supplied results, run them in a separate directory. For example, from the repository root:

```sh
mkdir Coverage_Reproduction
cd Coverage_Reproduction
```

The logistic and compartment production scripts can then be executed separately:

```sh
julia --project=.. ../01_Logistic/Logistic_Coverage.jl
julia --project=.. ../02_Compartment/Compartment_Coverage.jl
```

The ADE experiment is divided into five independent parts, each comprising 100 completed outer simulations. Run the five parts (sequentially or in separate processes sharing the same output directory), then merge the completed results:

```sh
julia --project=.. ../03_Advection_Diffusion/ADE_Coverage.jl 1
julia --project=.. ../03_Advection_Diffusion/ADE_Coverage.jl 2
julia --project=.. ../03_Advection_Diffusion/ADE_Coverage.jl 3
julia --project=.. ../03_Advection_Diffusion/ADE_Coverage.jl 4
julia --project=.. ../03_Advection_Diffusion/ADE_Coverage.jl 5
julia --project=.. ../03_Advection_Diffusion/ADE_Coverage.jl merge
```

The scripts retain their original numerical settings and random seeds. The supplied package environment reproduces the final local notebook environment, not necessarily every dependency version used in the original HPC runs. Small numerical differences can arise across Julia versions, package versions and computing platforms.

## Reference

Simpson, M. J. and Conway, E. *Quantifying parameter and predictive uncertainty with generalised profiling*. Manuscript.
