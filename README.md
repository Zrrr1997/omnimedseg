# 🏥 OmniMedSeg

<p align="center">
  <img src="assets/banner.png" alt="OmniMedSeg Banner" width="100%">
</p>

<div align="center">

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square&logo=opensourceinitiative&logoColor=white)](https://opensource.org/licenses/MIT)
[![Datasets](https://img.shields.io/badge/datasets-155-brightgreen.svg?style=flat-square&logo=databricks&logoColor=white)](https://zrrr1997.github.io/omnimedseg-datasets/)
[![Modalities](https://img.shields.io/badge/modalities-9-orange.svg?style=flat-square&logo=academia&logoColor=white)](https://zrrr1997.github.io/omnimedseg-datasets/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square&logo=github&logoColor=white)](http://makeapullrequest.com)

**A comprehensive tool for downloading, extracting, and converting medical imaging segmentation datasets into a standardized format.**

</div>

---

## 📊 Dataset Browser

**Explore all 155 datasets** in a searchable, sortable table with filters by modality, license, and more.

<p align="center">
  <a href="https://zrrr1997.github.io/omnimedseg-datasets/">
    <img src="https://img.shields.io/badge/🔍_Browse_All_Datasets-0f3460?style=for-the-badge&logo=github&logoColor=white" alt="Browse Datasets">
  </a>
  <a href="https://publikationen.bibliothek.kit.edu/1000194202">
    <img src="https://img.shields.io/badge/📖_Read_Paper-1a1a2e?style=for-the-badge&logo=arxiv&logoColor=white" alt="Read Pre-print Paper">
  </a>
</p>

👉 **[https://zrrr1997.github.io/omnimedseg-datasets/](https://zrrr1997.github.io/omnimedseg-datasets/)**

---

## 📖 Overview

Medical image segmentation datasets are the foundation of modern deep learning in healthcare, yet *"public" rarely means "directly usable."* Datasets are scattered across incompatible formats, locked behind restrictive access procedures, and buried under idiosyncratic directory structures that demand weeks of engineering before any model can be trained.

**OmniMedSeg fixes this.** We provide a unified, large-scale benchmark of **155 open-licensed, directly accessible datasets** across **9 imaging modalities** — all standardized into a consistent format (PNG for 2D, NIfTI for 3D) with binary labels per class and full traceability to original sources. Behind the scenes, a modular three-layer pipeline automates everything, so you can focus on building models, not wrestling with data.

<p align="center">
  <img src="assets/dataset_stats.svg" alt="OmniMedSeg dataset statistics" width="100%">
  <br>
  <em>Figure 1: 155 datasets across 9 modalities.</em>
</p>

<p align="center">
  <img src="assets/diversity.svg" alt="Data diversity" width="100%">
  <br>
  <em>Figure 2: The messy reality of medical imaging data — before standardization.</em>
</p>

---

### Supported Modalities

<div align="center">

<!-- Modality badges with hover effects -->
<p align="center">
  <span style="background:#1e40af;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(30,64,175,0.3);">🏥 CT <sup style="font-weight:400;opacity:0.8;"></sup></span>
  <span style="background:#3730a3;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(55,48,163,0.3);">🧠 MRI <sup style="font-weight:400;opacity:0.8;"></sup></span>
  <span style="background:#9d174d;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(157,23,77,0.3);">👁️ Fundus <sup style="font-weight:400;opacity:0.8;"></sup></span>
  <span style="background:#065f46;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(6,95,70,0.3);">📡 Ultrasound <sup style="font-weight:400;opacity:0.8;"></sup></span>
  <span style="background:#92400e;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(146,64,14,0.3);">🔬 Microscopy <sup style="font-weight:400;opacity:0.8;"></sup></span>
  <span style="background:#78350f;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(120,53,15,0.3);">🏥 Endoscopy <sup style="font-weight:400;opacity:0.8;"></sup></span>
  <span style="background:#4338ca;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(67,56,202,0.3);">👁️ OCT <sup style="font-weight:400;opacity:0.8;"></sup></span>
  <span style="background:#7f1d1d;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(127,29,29,0.3);">🔍 Dermoscopy <sup style="font-weight:400;opacity:0.8;"></sup></span>
  <span style="background:#1f2937;color:white;padding:8px 20px;border-radius:25px;font-weight:600;display:inline-block;margin:4px;font-size:0.9rem;box-shadow:0 2px 8px rgba(31,41,55,0.3);">📷 X-Ray <sup style="font-weight:400;opacity:0.8;"></sup></span>
</p>

**📊 155 datasets across 9 modalities**

</div>

---

## ✨ Features

<table align="center">
  <tr>
    <td width="33%" align="center">
      <h3>🚀 Core Capabilities</h3>
      <ul align="left">
        <li><strong>155+ Datasets</strong> — One command access</li>
        <li><strong>9 Modalities</strong> — Comprehensive coverage</li>
        <li><strong>Standardized Output</strong> — Ready for ML pipelines</li>
        <li><strong>Parallel Processing</strong> — Fast multi-threading</li>
      </ul>
    </td>
    <td width="33%" align="center">
      <h3>📦 Download Management</h3>
      <ul align="left">
        <li><strong>Multi-source Support</strong> — Figshare, Zenodo, TCIA, Google Drive, GitHub</li>
        <li><strong>Integrity Checking</strong> — Verify downloaded files</li>
      </ul>
    </td>
    <td width="33%" align="center">
      <h3>🔧 Smart Tool Management</h3>
      <ul align="left">
        <li><strong>Automatic Installation</strong> — 7zip, unrar, dcm2niix, plastimatch</li>
        <li><strong>Path Management</strong> — Environment setup scripts included</li>
      </ul>
    </td>
  </tr>
</table>

---

## 🛠️ Installation

### Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.10+ |
| System | Linux |

### Quick Install

```bash
# Create environment
conda create -n omnimedseg python=3.10 -y
conda activate omnimedseg

# Clone the repository
git clone https://github.com/Zrrr1997/omnimedseg.git
cd omnimedseg

# Install the package with the tested versions of the conversion tools
pip install -e . -c constraints.txt

# Install system dependencies (7zip, unrar, dcm2niix, plastimatch)
sh scripts/install_tools.sh
source setup_path.sh
```

> **Versions:** `pyproject.toml` only sets minimum versions. `constraints.txt` pins the versions the
> converters were validated with, notably dcm2niix, dcmqi, SimpleITK and platipy for the DICOM
> datasets. `pip install -e .` without it installs the newest releases, which usually work too.

> **Older Linux (glibc < 2.28, e.g. Ubuntu 18.04):** use `pip install --prefer-binary -e .`
> so pip picks prebuilt wheels instead of trying to compile `pyarrow` from source.

Optional extras:

```bash
pip install -e ".[dev]"            # pytest, for running the test suite
```

### Running the tests

```bash
pytest -m "not golden"   # fast: imports, CLI, dataset registry (no data needed)
pytest -m golden         # re-converts HRF, KVASIR_SEG, MSD_SPLEEN and compares to stored checksums
```

The golden tests need the raw data on disk once:
`omnimedseg prepare HRF KVASIR_SEG MSD_SPLEEN --keep-raw`.

## 🎯 Usage

```bash
omnimedseg <command> [DATASET ...] [--modality M] [--all] [options]
omnimedseg <command> --help
```

| Command | What it does |
|---------|--------------|
| `list` | All datasets with license, commercial-use terms and local status |
| `info DATASET` | The full dataset card (source, license, citation, RADAR4KIT DOI) |
| `prepare DATASET` | Download **and** convert — the usual way to get a dataset |
| `download` / `extract` / `convert` | The individual pipeline steps |
| `verify DATASET` | Check that converted files and their sources exist |
| `clean DATASET --raw` | Delete extracted raw data (`--empty-labels`: drop empty samples) |
| `cite DATASET ...` | BibTeX for exactly the datasets you used (+ OmniMedSeg) |
| `browse` | Web-based dataset browser |

### Find datasets

```bash
omnimedseg list                                   # everything
omnimedseg list --modality Fundus                 # one modality (repeat -m for several)
omnimedseg list --license commercial-ok           # licenses allowing commercial use
omnimedseg list --format csv > datasets.csv       # or --format json
omnimedseg info KVASIR_SEG
```

### Get datasets

```bash
omnimedseg prepare PAPILA                         # download + convert one dataset
omnimedseg prepare HRF KVASIR_SEG --keep-raw      # several; keep raw data after conversion
omnimedseg prepare --modality Fundus              # a whole modality
omnimedseg convert PAPILA --force                 # convert again without re-downloading
omnimedseg verify PAPILA
```

If some datasets fail, the others still run; failures are summarized at the end and the exit code is 1.

### Choosing where data is stored

By default everything goes to `./datasets` (relative to where you run the command). To use another
location, e.g. scratch space on a cluster, pass `--data-root` or set an environment variable:

```bash
omnimedseg prepare PAPILA --data-root /scratch/$USER/omnimedseg
# or, for all commands in this shell:
export OMNIMEDSEG_DATA_ROOT=/scratch/$USER/omnimedseg
```

### Memory and parallel workers

Conversion runs several images or volumes in parallel, and each worker holds its data in memory.
By default OmniMedSeg uses one worker per 4 GB of memory that is free when the conversion starts,
at most one per CPU core, so closing other programs can allow more workers. If a large CT or
MRI dataset still runs out of memory (the conversion stops with `BrokenProcessPool` or the process
is killed), use fewer workers; on a large machine you can use more:

```bash
omnimedseg prepare TOTAL_SEGMENTATOR --workers 2
# or, for all commands in this shell:
export OMNIMEDSEG_WORKERS=2
```

### Cite what you used

```bash
omnimedseg cite HRF KVASIR_SEG PAPILA -o references.bib
```

### Browse dataset images

```bash
omnimedseg browse                                 # serves the data root on http://localhost:5000
omnimedseg browse --port 8080 --max-images 20
```

> The previous flag syntax (`omnimedseg --dataset PAPILA --download --convert`) still works,
> but prints a deprecation note with the equivalent command.

<p align="center">
  <img src="assets/dataset_browser.png" alt="Dataset browser" width="100%">
  <br>
  <em>Figure 3: Our data visualization tool for an example chest X-Ray image.</em>
</p>



## 📁 Dataset Format
<p align="center">
  <img src="assets/standardized_everything.svg" alt="Standardized format" width="100%">
  <br>
  <em>Figure 4: Our unified output format: PNG/NIfTI + binary labels + full metadata.</em>
</p>

## Standardized Output Structure
After conversion, each dataset follows this structure:
```
datasets/
└── [MODALITY]/
    └── [DATASET_NAME]/
        ├── converted/
        │   ├── images/
        │   │   ├── 000000.png
        │   │   ├── 000001.png
        │   │   └── ...
        │   ├── labels/
        │   │   ├── [label_type_1]/
        │   │   │   ├── 000000.png
        │   │   │   └── 000001.png
        │   │   ├── [label_type_2]/
        │   │   │   ├── 000000.png
        │   │   │   └── 000001.png
        │   │   └── ...
        │   └── filename_map.json
        ├── compressed/          # Original archives
        └── extracted/           # Raw extracted data
```

## filename_map.json
Tracks original file paths for reproducibility:
```
{
  "000000.png": {
    "image": "/path/to/original/image.jpg",
    "optic_disc": "/path/to/disc_contour.txt",
    "optic_cup": "/path/to/cup_contour.txt"
  },
  "000001.png": {
    "image": "/path/to/original/image.png",
    "optic_disc": "/path/to/disc_mask.png",
    "optic_cup": "/path/to/cup_mask.png"
  }
}
```



---


## 🔄 Pipeline Overview
<p align="center">
  <img src="assets/conversion.svg" alt="Three-layer pipeline" width="100%">
  <br>
  <em>Figure 5: The Download → Convert → Data pipeline.</em>
</p>

```mermaid
graph LR
    A[Dataset URL] --> B[Download]
    B --> C[Extract]
    C --> D[Convert]
    D --> E[Standardized Output]
    
    F[Figshare] --> B
    G[Zenodo] --> B
    H[TCIA] --> B
    I[Google Drive] --> B
```


## 📝 Adding a New Dataset

Every dataset is described by a **dataset card**, a small YAML file in
`src/omnimedseg/cards/<Modality>/<NAME>.yaml`. It is the single source of truth for where the data comes
from, how it is extracted, and under which license it may be used:

```yaml
name: HRF
modality: Fundus
download:
  method: auto            # or: manual (+ instructions) when there is no working direct download
  urls:
  - https://www5.cs.fau.de/fileadmin/research/datasets/fundus-images/all.zip
extract:
  filter_patterns: []     # only extract archive members under these paths
  new_folder: false       # extract each archive into its own folder
license:
  spdx: CC-BY-4.0         # SPDX id, or null for non-standard licenses
  text: CC-BY 4.0         # license statement as published
  non_commercial: false   # true / false / null (unknown)
source:
  homepage: https://www5.cs.fau.de/research/data/fundus-images/
  citation: |-
    @article{budai2013robust, ...}
radar_doi: 10.35097/mkxqraa69emyrzre   # converted data on RADAR4KIT
depends_on: []            # datasets that must be downloaded first
notes: null
```

To add a dataset:

1. Add a card `src/omnimedseg/cards/<Modality>/<NAME>.yaml` (copy an existing one)
2. Add a converter `src/omnimedseg/converters/<modality>/<name>.py` that defines
   `convert_<name_in_lowercase>()` (no required arguments). It is found automatically by name;
   helper functions may use any other name.
3. Run `pytest -m "not golden"`; it validates all cards and checks that every card has exactly one converter
4. Make a PR

### Datasets that need a manual download

Some sources can no longer be downloaded automatically (currently: **BUSI**). For these,
`omnimedseg download BUSI` stops with instructions on where to place the original archive
(e.g. `datasets/Ultrasound/BUSI/Dataset_BUSI.zip`); once it is there, the same command extracts it and
`omnimedseg convert BUSI` works as usual. Failed or partial conversions are moved to `converted.failed/` and raw data is
kept, so nothing has to be downloaded twice.
If a conversion is killed (closed session, out of memory), a `converted.incomplete` file stays behind: `omnimedseg list` shows
the dataset as `incomplete`, and the next `convert` or `prepare` converts it again.



## 🚀 What's Next?

### 🧠 Model Training (Coming Soon)

This dataset converter is the first step in building a comprehensive medical imaging benchmarking platform. **Model training is the next major feature** currently in development, which will include:

- **Unified Training Pipeline** - Train on any dataset with one command
- **Model Zoo** - A large pool of pre-trained models
- **Multi-modal Support** - Train on 2D and 3D data
- **Automatic Evaluation** - Compute standard metrics (Dice, IoU, Sensitivity, Specificity)
- **Visualization** - Visualize predictions on validation sets


---

