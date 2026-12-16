# Running paper-extracting on Vaxtron

This guide covers the Vaxtron-specific runtime preparation and execution of the schema-aware Gemma cohort metadata extraction pipeline. See the [main README](../readme.md) for the pinned development checkpoint, explicit EMX2 validation profile, output checks, provenance and general troubleshooting.

The instructions describe the code at the validated development checkpoint `73072980808694c7d831d98ca5661159ff388b3b`. They are based on inspected scripts, not a newly completed Vaxtron deployment test. Confirm the current infrastructure's authorized access, modules, partition, GPU allocation and storage before submitting jobs.

## Vaxtron settings

| Component | Setting in source |
| --- | --- |
| SSH alias used by the project author | `foyer+vaxtron` (local SSH configuration) |
| Extraction entrypoint | `run_vaxtron_cohort.sbatch` |
| Runtime wrapper | `src/run_vaxtron_cohort.sh` |
| Extraction partition | `gpu_xe7745` |
| GPUs requested | `gpu:rtx6000:2` |
| Extraction resources | 1 node, 1 task, 4 CPUs, 64 GB host RAM, 1 hour |
| Python module | `Python/3.10.4-GCCcore-11.3.0` |
| GCCcore module | `GCCcore/11.3.0` |
| CUDA module | `CUDA/13.3.1` |
| Setup CUDA root default | `/apps/software/CUDA/13.3.1` |
| CUDA build architecture | `120` |
| Setup seed directory default | `/groups/umcg-gcc/tmp04/users/$USER` |
| Main model | `gemma-4-31B-it-Q4_K_M.gguf` |
| OCR model/projector | `GLM-OCR-Q8_0.gguf`, `mmproj-GLM-OCR-Q8_0.gguf` |
| llama.cpp configured revision | `e21cdc11a0461d8b0cbd28cc356d993bf6be7282` |

GPU resource names are scheduler labels, not a substitute for inspecting the actual device. Do not reuse the Nibbler CUDA build (CUDA 12.2.0; architectures 86/89) without checking compatibility.

## 1. Obtain the approved source

From your local computer, the project author's Vaxtron connection command is:

```bash
ssh foyer+vaxtron
```

This alias relies on local SSH configuration and authorized cluster access. Use your own approved equivalent if your alias differs. The Nibbler alias `tunnel+nibbler` connects to a different cluster; do not use it for the Vaxtron workflow. After connecting, select your authorized storage; the setup seed defaults to `/groups/umcg-gcc/tmp04/users/$USER`, but this is not guaranteed to be your checkout location. Follow [Obtain the exact implementation](../readme.md#2-obtain-the-exact-implementation) in the main README, or use an existing verified checkout of that revision.

Stay in the repository root for subsequent commands. Do not use the original MOLGENIS checkout or the fork’s earlier `main` as a substitute for the validated development commit. When reusing an existing runtime, keep the original installation unchanged and use the explicit paths and dependency checks in the main README.

## 2. Choose the appropriate setup route

### A. Existing complete runtime

Check the Python interpreter, executable and all model files as described in the [runtime verification](../readme.md#3-verify-the-prepared-runtime).

If the runtime is complete and verified, it is not necessary to rebuild or reinstall everything before each run. Use the actual verified runtime paths when submitting the extraction.

### B. New runtime (llama-server does not exist)

The Vaxtron CPU setup job does not build llama.cpp. To prepare a fresh runtime, use `setup_vaxtron_runtime.sh` with `BUILD_LLAMA=1` in an approved compute session.

First request an authorized compute allocation. This is an example consistent with the Vaxtron GPU resource labels in the extraction wrapper; confirm the permitted setup walltime and partition before using it:

```bash
srun --partition=gpu_xe7745 --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --mem=64G --gres=gpu:rtx6000:2 \
  --time=04:00:00 --pty bash -i
```

Inside the allocated compute session, from the repository root:

```bash
module purge
module load GCCcore/11.3.0
module load CUDA/13.3.1
module load Python/3.10.4-GCCcore-11.3.0
module avail CMake
```

Load the CMake module approved for the current Vaxtron compiler/CUDA stack if `cmake` is not already available. The fresh-build script requires CMake but does not itself specify a Vaxtron CMake module version. Verify rather than substituting the Nibbler module name.

```bash
command -v cmake
command -v python3
command -v nvcc
cmake --version
nvcc --version
nvidia-smi
```

Resolve missing prerequisites first. The default CUDA root is set by the setup script; if the approved toolkit is installed elsewhere, explicitly set `CUDA_HOME` to that toolkit root after confirming it matches the loaded module.

Build and provision the runtime:

```bash
BUILD_LLAMA=1 \
BUILD_JOBS="${SLURM_CPUS_PER_TASK:-4}" \
bash setup_vaxtron_runtime.sh
```

This checks out the pinned llama.cpp revision, builds with CUDA architecture 120, fetches or reuses checksum-verified Gemma and GLM-OCR artifacts, and installs the Python environment. It needs approved network access or verified local seeds. It may update existing files; use a fresh runtime for a new build rather than a protected historical environment.

Verify the full runtime once setup has completed. Leave the interactive allocation when setup work is finished.

### C. Existing llama-server; models or dependencies need installation/refresh

If the default executable already exists and is compatible with the intended pinned build:

```bash
test -x .runtime/llama.cpp/build/bin/llama-server &&
  sbatch --export=ALL setup_vaxtron_models.sbatch
```

The batch script requests partition `cpu_r6625`, 1 node, 1 task, 4 CPUs, 16 GB host RAM and 4 hours. It requires the default executable path, loads the Python module, forces `BUILD_LLAMA=0` and calls `setup_vaxtron_runtime.sh`. Its logs are `vaxtron_setup-<jobid>.out` and `vaxtron_setup-<jobid>.err`.

This refresh can change source checkout/model files and dependencies without rebuilding the executable. Verify the actual build, model hashes and dependency versions afterwards; do not assume checkout revision and binary identity are equivalent. With a custom runtime root, use the setup shell script within a suitable approved allocation instead of assuming the CPU batch script's fixed executable check supports the override.

## 3. Submit an extraction

From the repository root, follow the main README's [input and explicit run profile](../readme.md#4-select-the-input-and-run-profile). In particular, keep the EMX2 source revision pinned and enable `COHORT_STRICT_EMX2_IMPORT=1` for staging candidates.

Submit using **Vaxtron's** launcher in the same shell:

```bash
test -r "$PDF" && test ! -e "$OUTPUT" &&
  sbatch --parsable --export=ALL run_vaxtron_cohort.sbatch \
    -p all --pdfs "$PDF" -o "$OUTPUT"
```

The default OCR path uses the same repository-local llama-server binary unless `OCR_VLM_LLAMA_BIN` is set. Verify real OCR support with an authorized weak/scanned development PDF, in addition to an ordinary text-based PDF smoke test.

## 4. Monitor, validate and retrieve

Use the actual job ID with the [monitoring commands](../readme.md#6-monitor-the-job). Check Slurm completion, the issue report and the original generated workbook as described in [Output and validation](../readme.md#output-and-validation). Retrieve approved files using the [transfer instructions](../readme.md#7-review-and-retrieve-the-result) and your Vaxtron SSH alias.

A nonzero exit status, unresolved import-contract failure, wrong model/schema revision or missing required result is not a staging-ready export. Preserve diagnostics and seek a controlled correction.

## Source references

The source of the selected commit is the authority for scheduler and runtime defaults: [extraction batch wrapper](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/run_vaxtron_cohort.sbatch), [runtime script](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/src/run_vaxtron_cohort.sh), [setup shell script](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/setup_vaxtron_runtime.sh) and [CPU model refresh wrapper](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/setup_vaxtron_models.sbatch). The original MOLGENIS repository's Nibbler documentation is not a Vaxtron installation guide.

## Operational acceptance

Before enabling an automated EMX2 integration on Vaxtron, verify a fresh end-to-end run with the pinned code and intended model/configuration, check a weak-PDF OCR path, and confirm the candidate can be reviewed/imported into the intended staging data model. Preserve the original workbook and run provenance. Use only approved cluster networking and service identities; the Vaxtron load balancer and model servers bind to loopback in the inspected runner.

Consult [Testing and reproducibility](../readme.md#testing-and-reproducibility) and [EMX2 integration](../readme.md#emx2-integration) for research and deployment acceptance requirements.
