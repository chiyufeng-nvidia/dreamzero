# DreamZero profiling entries

This directory is the source of truth for DreamZero engine construction,
serving simulation, NSys/NCU capture, and layer-input extraction. The companion
`dreamzero-profile` command resolves entries from the current checkout, so run
scripts and model source stay on the same Git revision.

## Reproduce on another server

```bash
git clone --branch codex/integrated-profiling \
  https://github.com/chiyufeng-nvidia/dreamzero.git
cd dreamzero
python -m pip install -e .
dreamzero-profile root
```

Use the Python environment required by `pyproject.toml`. GPU runs additionally
require the NVIDIA driver/CUDA stack and the tools used by the selected entry:
TensorRT/modelopt for engine work, Nsight Systems for NSys capture, Nsight
Compute for NCU capture, and Slurm for `.sbatch` entries.

The profiling inputs remain site-local. Bind them with environment variables
rather than editing scripts:

- `DREAMZERO_CHECKPOINT`
- `DREAMZERO_WAN_SNAPSHOT`
- `DREAMZERO_TOKENIZER_SNAPSHOT`
- `WAM_STUDY_ROOT` and `WAM_ARTIFACT_ROOT` for controller/run storage
- `WAM_ENV_ACTIVATE` for the server environment activation script
- `WAM_NSYS_BIN`, `WAM_NCU_BIN`, and `WAM_VELOQ` when applicable

## Entry map

Print a tracked entry path:

```bash
dreamzero-profile entry semantic
dreamzero-profile entry profile-nsys --slurm
dreamzero-profile entry profile-ncu --slurm
```

Run Python entries and pass remaining arguments through unchanged:

```bash
dreamzero-profile run semantic --help
dreamzero-profile run analyze-nsys --help
dreamzero-profile run analyze-ncu --help
dreamzero-profile run report-metrics --help
dreamzero-profile run extract-traces --help
dreamzero-profile run extract-nvfp4 --help
dreamzero-profile run verify-nvfp4 --help
```

The portable Slurm kinds are:

- `semantic`
- `build-engine`
- `golden`
- `serving-sim`
- `prompt-cache-ab`
- `serve`
- `profile-nsys`
- `profile-ncu`
- `extract-traces`
- `extract-nvfp4`

Submit one without copying it out of the checkout:

```bash
sbatch "$(dreamzero-profile entry profile-nsys --slurm)"
```

NCU target definitions and cache-policy contracts are versioned under
`profiling/contracts/`. Capture scripts validate input inventories with the
source-owned `groot.vla.profiling` package and do not import an outer study
repository.
