<p align="center">
  <img src="assets/banner.svg" alt="OmniMedSeg API: 156 open medical image segmentation datasets across 9 imaging modalities, converted into one format" width="100%">
</p>

<p align="center">
  <a href="https://zrrr1997.github.io/omnimedseg-datasets/"><b>Dataset list</b></a> &nbsp;·&nbsp;
  <a href="https://zrrr1997.github.io/omnimedseg-datasets/format.html">Data format</a> &nbsp;·&nbsp;
  <a href="https://zrrr1997.github.io/omnimedseg-challenge/">Challenge 2027</a> &nbsp;·&nbsp;
  <a href="https://doi.org/10.35097/qkc5m4kzran3g1yc">Dataset DOI · RADAR4KIT</a> &nbsp;·&nbsp;
  <a href="https://publikationen.bibliothek.kit.edu/1000194202/183125916">Preprint</a>
</p>

---

Public medical image segmentation data is rarely ready to use. Every dataset comes in its own
format, folder layout and label convention, and getting one into a training loop takes days.

**OmniMedSeg** downloads **156 openly available datasets** across **9 imaging modalities** and
converts them into one format: PNG for 2D, NIfTI for 3D, one binary mask per class, and a map back
to every source file. One command per dataset.

**CT · MRI · Ultrasound · X-ray · Fundus · OCT · Endoscopy · Dermoscopy · Microscopy**

Browse and filter all 156 datasets by modality, target and license in the
[dataset list](https://zrrr1997.github.io/omnimedseg-datasets/).

<p align="center">
  <img src="assets/dataset_stats.svg" alt="Datasets per modality" width="100%">
  <br>
  <em>156 datasets across 9 modalities.</em>
</p>

<p align="center">
  <img src="assets/diversity.svg" alt="Data diversity before standardization" width="100%">
  <br>
  <em>The source data before standardization.</em>
</p>

## Challenge 2027

**Fix the model. Choose the data.** The [OmniMedSeg Challenge](https://zrrr1997.github.io/omnimedseg-challenge/)
gives every team the same interactive nnU-Net and the same 156 training datasets. The only lever is
the training data, and the best recipe wins. All training data is available now through this API.

| Date | Step |
|------|------|
| Dec 2026 | Data release: all 156 training datasets |
| 1 Apr 2027 | Launch: recipe template, baselines, scribble simulator, evaluation code |
| Apr – Jul 2027 | Preliminary phase |
| 1 Aug 2027 | Final submission |
| Autumn 2027 | Results |

Dates are tentative. See the [challenge page](https://zrrr1997.github.io/omnimedseg-challenge/) for
rules, targets and prizes.

## Install

Python 3.10 or newer, on Linux.

```bash
conda create -n omnimedseg python=3.10 -y
conda activate omnimedseg

git clone https://github.com/Zrrr1997/omnimedseg.git
cd omnimedseg

# the package, with the tool versions the converters were tested with
pip install -e . -c constraints.txt

# 7zip, unrar, dcm2niix and plastimatch
sh scripts/install_tools.sh
source setup_path.sh
```

`pyproject.toml` sets only minimum versions. `constraints.txt` pins the versions the converters were
validated with, notably dcm2niix, dcmqi, SimpleITK and platipy for the DICOM datasets. Without it,
pip installs the newest releases, which usually work too.

On older Linux (glibc < 2.28, e.g. Ubuntu 18.04), use `pip install --prefer-binary -e .` so pip
takes prebuilt wheels instead of compiling `pyarrow` from source.

For the test suite, install the dev extra:

```bash
pip install -e ".[dev]"
pytest -m "not golden"   # fast: imports, CLI, dataset cards (no data needed)
pytest -m golden         # converts HRF, KVASIR_SEG and MSD_SPLEEN again and compares checksums
```

The golden tests need the raw data on disk once: `omnimedseg prepare HRF KVASIR_SEG MSD_SPLEEN --keep-raw`.

## Usage

```bash
omnimedseg <command> [DATASET ...] [--modality M] [--all] [options]
omnimedseg <command> --help
```

| Command | What it does |
|---------|--------------|
| `list` | All datasets with license, commercial-use terms and local status |
| `info DATASET` | The dataset card: source, license, citation, RADAR4KIT DOI |
| `prepare DATASET` | Download and convert. The usual way to get a dataset |
| `download` / `extract` / `convert` | The single pipeline steps |
| `verify DATASET` | Check that converted files and their sources exist |
| `clean DATASET --raw` | Delete extracted raw data (`--empty-labels`: drop empty samples) |
| `cite DATASET ...` | BibTeX for exactly the datasets you used, plus OmniMedSeg |
| `browse` | Web viewer for converted images and masks |

### Find datasets

```bash
omnimedseg list                                   # everything
omnimedseg list --modality Fundus                 # one modality (repeat -m for several)
omnimedseg list --license commercial-ok           # licenses that allow commercial use
omnimedseg list --format csv > datasets.csv       # or --format json
omnimedseg info KVASIR_SEG
```

### Get datasets

```bash
omnimedseg prepare PAPILA                         # download and convert one dataset
omnimedseg prepare HRF KVASIR_SEG --keep-raw      # several; keep the raw data
omnimedseg prepare --modality Fundus              # a whole modality
omnimedseg convert PAPILA --force                 # convert again without downloading
omnimedseg verify PAPILA
```

If some datasets fail, the others still run. Failures are listed at the end and the exit code is 1.

### Where data is stored

Everything goes to `./datasets`, relative to where you run the command. To use another location,
such as scratch space on a cluster, pass `--data-root` or set an environment variable:

```bash
omnimedseg prepare PAPILA --data-root /scratch/$USER/omnimedseg
export OMNIMEDSEG_DATA_ROOT=/scratch/$USER/omnimedseg   # for all commands in this shell
```

### Memory and workers

Conversion runs several images or volumes in parallel, and each worker holds its data in memory.
OmniMedSeg starts one worker per 4 GB of memory that is free when the conversion starts, at most one
per CPU core. If a large CT or MRI dataset still runs out of memory (the conversion stops with
`BrokenProcessPool` or the process is killed), use fewer workers. On a large machine you can use more:

```bash
omnimedseg prepare TOTAL_SEGMENTATOR --workers 2
export OMNIMEDSEG_WORKERS=2                             # for all commands in this shell
```

### Cite what you used

```bash
omnimedseg cite HRF KVASIR_SEG PAPILA -o references.bib
```

### Look at the data

```bash
omnimedseg browse                                 # serves the data root on http://localhost:5000
omnimedseg browse --port 8080 --max-images 20
```

The old flag syntax (`omnimedseg --dataset PAPILA --download --convert`) still works and prints the
equivalent new command.

<p align="center">
  <img src="assets/dataset_browser.png" alt="Dataset browser" width="100%">
  <br>
  <em>The dataset browser on a chest X-ray.</em>
</p>

## Data format

<p align="center">
  <img src="assets/standardized_everything.svg" alt="Standardized format" width="100%">
  <br>
  <em>One format for every dataset: PNG / NIfTI, one binary mask per class, a map to the source files.</em>
</p>

Every dataset ends up in the same layout:

```
datasets/
└── <Modality>/
    └── <DATASET>/
        ├── converted/
        │   ├── images/
        │   │   ├── 000000.png          # .nii.gz for 3D
        │   │   └── ...
        │   ├── labels/
        │   │   ├── <class_1>/
        │   │   │   ├── 000000.png      # binary mask, same name as the image
        │   │   │   └── ...
        │   │   └── <class_2>/
        │   └── filename_map.json
        ├── extracted/                  # raw data, removed after conversion unless --keep-raw
        └── <downloaded archives>
```

`filename_map.json` links every converted file to the files it came from:

```json
{
  "000000.png": {
    "image": "/path/to/original/image.jpg",
    "optic_disc": "/path/to/disc_contour.txt",
    "optic_cup": "/path/to/cup_contour.txt"
  }
}
```

The [data format page](https://zrrr1997.github.io/omnimedseg-datasets/format.html) has the full
description.

## Pipeline

<p align="center">
  <img src="assets/conversion.svg" alt="Three-layer pipeline" width="100%">
  <br>
  <em>Download, convert, data.</em>
</p>

Sources include Figshare, Zenodo, TCIA, Google Drive and GitHub. Conversion tools
(7zip, unrar, dcm2niix, plastimatch) are installed by `scripts/install_tools.sh`.

## Add a dataset

Every dataset is described by a **dataset card**, a small YAML file in
`src/omnimedseg/cards/<Modality>/<NAME>.yaml`. It is the single record of where the data comes from,
how it is extracted and under which license it may be used:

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

1. Add a card `src/omnimedseg/cards/<Modality>/<NAME>.yaml`. Copy an existing one.
2. Add a converter `src/omnimedseg/converters/<modality>/<name>.py` that defines
   `convert_<name_in_lowercase>()` with no required arguments. It is found by name; helper
   functions may use any other name.
3. Run `pytest -m "not golden"`. It validates all cards and checks that every card has exactly one converter.
4. Open a pull request.

### Datasets that need a manual download

Some sources can no longer be downloaded automatically (currently **BUSI**). For these,
`omnimedseg download BUSI` stops and says where to put the original archive, for example
`datasets/Ultrasound/BUSI/Dataset_BUSI.zip`. Once it is there, the same command extracts it and
`omnimedseg convert BUSI` works as usual.

Failed or partial conversions are moved to `converted.failed/` and the raw data is kept, so nothing
is downloaded twice. If a conversion is killed (closed session, out of memory), a
`converted.incomplete` file stays behind: `omnimedseg list` shows the dataset as `incomplete`, and
the next `convert` or `prepare` converts it again.

## Cite

If you use OmniMedSeg, cite the [preprint](https://publikationen.bibliothek.kit.edu/1000194202/183125916)
and the [converted dataset](https://doi.org/10.35097/qkc5m4kzran3g1yc); GitHub's "Cite this repository"
button gives both from `CITATION.cff`. Cite every dataset you use as well: `omnimedseg cite` writes
their BibTeX.

## License

Code: MIT. Each dataset keeps its original license; check `omnimedseg info DATASET` or the original
source before use, and cite the original publication.

---

<p align="center">
  <sub>OmniMedSeg is part of the DFG project OpenMedSeg at Karlsruhe Institute of Technology.</sub>
</p>
