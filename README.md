# HAEOS

Histopathology AI Experiment Orchestration System (HAEOS) with GUI components for combinatorial STAMP-based experimentation on Whole Slide Images via configuration file automation and execution Bash scripts, along with a standalone multimodal clinical-image HAEOS-Multimodal platform. HAEOS was developed for research use, and is not validated for clinical deployment. Those wishing to explore validation routes through regulatory authorization can begin by evaluating our associated review on the matter at [https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1863382/full](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1863382/full).

## Software components and platform compatibility

HAEOS was originally developed using native Windows Python components alongside STAMP running under Ubuntu 22.04 via WSL2. However, its Python components predominantly use cross-platform libraries and should be readily portable to native Linux environments with minor platform-specific adjustments.

Please see https://github.com/RichardMatzko/HAEOS/Hierarchy_Overview.txt for the intended directory structure of HAEOS. Note that HAEOS_Multimodal_v1_2_3 operates independently of HAEOS_For_STAMP for training on extracted features (which can be performed via STAMP), and optionally fused with structured data. HAEOS_For_STAMP directory requires the installation of STAMP (https://github.com/KatherLab/STAMP).

**Note:** Several HAEOS directories begin with a dot (`.`) and are therefore hidden by default on Linux and macOS. Ensure that hidden directories are visible when navigating or copying the repository structure. Use `ls -a` to display hidden directories in a Linux terminal. The original directory names should be retained to preserve compatibility with the supplied scripts. Naturally, you may wish to adapt this folder naming convention on your own installation.

### HAEOS orchestration and data preparation

| Script | Purpose |
| --- | --- |
| `HAEOS-GUI-Preprocessing_2.py` | Feature extraction configuration GUI |
| `HAEOS-GUI_26.py` | Experiment configuration, orchestration and results inspection GUI |
| `FINAL_FEATURE_ENGINEERING_4.py` | Clinical data preparation and target engineering for the DLBCL-Morphology case study |

These scripts were originally used with native Windows Python. Linux portability primarily requires adjustment of default directory paths, directory-opening commands and, where applicable, OpenSlide library configuration.

### STAMP execution

| Script | Purpose |
| --- | --- |
| `run_all_pending_preprocessing.sh` | Batch feature extraction and feature encoding |
| `run_all_pending_experiments.sh` | Batch modelling and statistical evaluation |
| `run_all_pending_heatmap_configs.sh` | Batch heatmap generation |

These Bash scripts operate within the STAMP environment and can be used in WSL2 or a native Linux environment with an appropriately configured STAMP installation.

### HAEOS-Multimodal

| Script | Purpose |
| --- | --- |
| `HAEOS_Multimodal_GUI.py` | Experiment configuration and orchestration GUI |
| `Module_Multimodal_Config.py` | Configuration and project management |
| `Module_Multimodal_Data.py` | Data loading, cohort construction and clinical feature preprocessing |
| `Module_Multimodal_Models.py` | Neural network and feature fusion architectures |
| `Module_Multimodal_Reporting.py` | Performance evaluation and results aggregation |
| `Module_Multimodal_Runner.py` | Model training and experiment execution |

HAEOS-Multimodal is independent of STAMP for downstream modelling and supports both native and WSL execution backends. Native Windows execution does not require WSL2.

## Installation and requirements

HAEOS comprises a GUI-supported orchestration layer for STAMP and HAEOS-Multimodal (v1.2.3), a standalone downstream image–clinical modelling solution.

### Recorded environments

The original experimental workstation used Windows, Ubuntu 22.04 via Windows Subsystem for Linux (WSL2), and an NVIDIA RTX PRO 5000 Blackwell GPU (48 GB VRAM).

Two recovered Python environment snapshots are provided:

- [requirements-Windows-Python310.txt](https://github.com/RichardMatzko/HAEOS/blob/main/requirements-Windows-Python310.txt): Native Windows Python 3.10 environment for GUI and utility scripts.
- [requirements-STAMP-WSL.txt](https://github.com/RichardMatzko/HAEOS/blob/main/requirements-STAMP-WSL.txt): STAMP virtual environment under WSL2, including foundation model dependencies and Git revisions.

These snapshots are preserved as recovered, rather than presented as minimal installation specifications or verified lockfiles for every experiment. The exact WSL Python version, NVIDIA driver version and historical multimodal execution backend have not been established. A fresh installation has not been validated.

## HAEOS for STAMP

The native Windows GUI components require Python with Tkinter and PyYAML. The modelling GUI also requires pandas and optionally uses Matplotlib for results visualization. OpenSlide Python and the native OpenSlide libraries support slide metadata inspection in the preprocessing GUI. The feature engineering script uses pandas. STAMP itself is not imported by these GUIs.

Relevant package versions in the Windows snapshot:

| Package | Version |
| --- | --- |
| PyYAML | 6.0.3 |
| pandas | 2.3.3 |
| Matplotlib | 3.10.8 |
| OpenSlide Python | 1.4.3 |

### STAMP installation

HAEOS uses STAMP without direct modification.

The STAMP Git revision identified in the recovered WSL environment is:

[61ce63c99c05232e918b9f2b1b1dd9e22d91a663](https://github.com/KatherLab/STAMP/commit/61ce63c99c05232e918b9f2b1b1dd9e22d91a663)

Install [STAMP](https://github.com/KatherLab/STAMP) using the installation instructions corresponding to this revision.

For example, within Ubuntu under WSL2:

```bash
mkdir -p ~/pathology_pipelines
cd ~/pathology_pipelines
git clone https://github.com/KatherLab/STAMP.git
cd STAMP
git checkout 61ce63c99c05232e918b9f2b1b1dd9e22d91a663
```

Consult the checked-out STAMP documentation to create and install the virtual environment with appropriate Python, GPU drivers and system libraries.

The recovered WSL environment used PyTorch 2.7.1+cu128 and TorchVision 0.22.1+cu128. CUDA-specific wheels and compiled extensions may require additional package sources or build steps. Foundation model downloads may require access permissions.

The provided environment snapshots are not guaranteed to install using a single pip command.

### HAEOS directory structure

Copy the contents of:

`HAEOS_For_STAMP/pathology_pipelines/STAMP/.experiments/`

Including its hidden subdirectories, into:

`~/pathology_pipelines/STAMP/.experiments/`

The accompanying `data/` hierarchy illustrates the expected dataset layout. Supply the relevant data and adjust paths to match the local installation.

See [Hierarchy_Overview.txt](https://github.com/RichardMatzko/HAEOS/blob/main/Hierarchy_Overview.txt) for additional information.

### Configuration generation

For configuration generation in `HAEOS-GUI_26.py`, provide a suitable base STAMP YAML through the Template YAML field.

By default, the GUI looks for `template.yaml` alongside the script in `.experiments/`.

The original template was not recovered. Consult the documentation for the checked-out STAMP revision to generate a default configuration, or select an existing valid STAMP configuration.

Where the STAMP `init` command is supported, the following may be used:

```bash
stamp --config .experiments/template.yaml init
```

This command has not been tested against the recovered STAMP revision.

HAEOS modifies the selected parameters while retaining other base settings. Generated experiment configurations do not require the original template at execution time.

### GUI and experiment execution

Launch the following scripts using native Windows Python:

- `HAEOS-GUI-Preprocessing_2.py`
- `HAEOS-GUI_26.py`

Set the WSL distribution, dataset paths, feature directories and output paths to match the local installation, replacing any original workstation-specific defaults.

Use the preprocessing GUI to generate feature extraction configurations and the modelling GUI to generate experimental configurations.

Activate the STAMP virtual environment within WSL before executing the Bash launchers:

```bash
cd ~/pathology_pipelines/STAMP
source .venv/bin/activate
```

From the STAMP root directory, run the relevant batch launcher:

```bash
# Feature extraction
bash .experiments/.pending_preprocessing_configs/run_all_pending_preprocessing.sh

# Modelling and statistics
bash .experiments/run_all_pending_experiments.sh

# Optional heatmap generation
bash .experiments/run_all_pending_heatmap_configs.sh
```

## HAEOS-Multimodal (v1.2.3)

HAEOS-Multimodal uses existing image feature banks and structured clinical data to conduct downstream unimodal and multimodal modelling experiments.

**Native Windows execution does not require Linux, WSL2, a STAMP installation or the STAMP virtual environment.**

Image features must already have been extracted into compatible HDF5 feature files, including the `feats` dataset expected by the data loader. Feature extraction from raw WSIs is a separate workflow, performed using STAMP in the associated study.

### Core dependencies

The following core dependencies were identified from the source code and are included in both recovered environment snapshots:

| Package | Windows snapshot | WSL snapshot |
| --- | --- | --- |
| PyTorch | 2.11.0+cu128 | 2.7.1+cu128 |
| NumPy | 2.2.6 | 2.2.6 |
| pandas | 2.3.3 | 2.3.1 |
| h5py | 3.16.0 | 3.14.0 |
| scikit-learn | 1.7.2 | 1.6.1 |
| joblib | 1.5.3 | 1.5.1 |
| PyYAML | 6.0.3 | 6.0.3 |
| OpenPyXL | 3.1.5 | 3.1.5 |

Python with Tkinter is required for the GUI. OpenPyXL supports XLSX input; legacy XLS input requires a suitable additional reader, such as xlrd.

### Native Windows installation (no WSL required)

Keep all six Python scripts in the `HAEOS_Multimodal_v1_2_3/` directory together.

Using Python 3.10, open PowerShell in the repository root and create a separate virtual environment:

```powershell
cd HAEOS_Multimodal_v1_2_3
py -3.10 -m venv .venv

.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 pandas==2.3.3 h5py==3.16.0 scikit-learn==1.7.2 joblib==1.5.3 PyYAML==6.0.3 openpyxl==3.1.5
```

Install PyTorch in the same virtual environment, selecting an appropriate CPU or CUDA build using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

The recovered Windows snapshot records `torch==2.11.0+cu128`. Use this build if available and compatible with the local hardware and drivers when attempting to reconstruct the recorded environment.

The package versions above are taken from the recovered snapshot, not a separately tested minimal environment.

Launch the GUI:

```powershell
.\.venv\Scripts\python.exe HAEOS_Multimodal_GUI.py
```

Select the `native` execution backend (the default). The experiment runner uses the same Python interpreter as the GUI.

Replace original workstation-specific paths with Windows-accessible paths and configure the preprocessing root, feature sources, clinical and slide reference tables, target definitions and clinical feature sets.

Experiment configurations and results are stored in the `.multimodal_experiments` directory alongside the GUI script.

Add an experiment to the queue and use **Validate Selected** before execution.

The default `auto` device setting selects CUDA when available and CPU otherwise. An explicit `cpu` device can also be selected, although CPU execution may be substantially slower.

A fresh Windows-only installation and end-to-end training run have not been validated.

### Optional WSL execution

WSL is an alternative execution backend, not a prerequisite for HAEOS-Multimodal.

To use WSL, select the `wsl` execution backend in the GUI. Specify the correct WSL distribution and the absolute path to the desired Python interpreter.

For example, if reusing the STAMP virtual environment:

`/home/<username>/pathology_pipelines/STAMP/.venv/bin/python`

The selected interpreter must have the required dependencies installed. Selecting WSL alone does not activate the virtual environment.

The Windows GUI also imports the multimodal data module and therefore requires its dependencies locally, even when the experiment runner uses WSL.

Example clinical feature sets are provided in:

[Example_Feature_Sets/Feature_Sets.txt](https://github.com/RichardMatzko/HAEOS/blob/main/HAEOS_Multimodal_v1_2_3/Example_Feature_Sets/Feature_Sets.txt)

## Data and reproducibility

The DLBCL-Morphology dataset used in the associated study is available from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/).

The manuscript and its supplementary materials provide the experimental methodology and reported results.

Data and foundation model weights should be obtained under their respective access and licensing terms. The repository software licence does not replace third-party data or model licences.

## Licence

HAEOS is distributed under the [MIT Licence](https://github.com/RichardMatzko/HAEOS/blob/main/LICENSE).
