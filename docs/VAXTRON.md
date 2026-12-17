# Vaxtron deployment

This guide describes installation and execution of the paper-extracting pipeline on Vaxtron. See the [main README](../readme.md) for the implementation reference, shared run configuration, export contract and reproducibility requirements. The cluster-specific route is defined in the repository scripts; an end-to-end acceptance test is required on the target allocation.

## Cluster configuration

| Component | Configured value |
| --- | --- |
| SSH alias (GCC client configuration) | `foyer+vaxtron` |
| Extraction entrypoint | `run_vaxtron_cohort.sbatch` |
| Runtime wrapper | `src/run_vaxtron_cohort.sh` |
| Extraction partition | `gpu_xe7745` |
| GPU request | `gpu:rtx6000:2` |
| Extraction resources | 1 node, 1 task, 4 CPUs, 64 GB host memory, 1 hour |
| Python module | `Python/3.10.4-GCCcore-11.3.0` |
| GCCcore module | `GCCcore/11.3.0` |
| CUDA module | `CUDA/13.3.1` |
| Default CUDA root | `/apps/software/CUDA/13.3.1` |
| CUDA build architecture | `120` |
| Setup seed location | `/groups/umcg-gcc/tmp04/users/$USER` |

The GPU partition and resource label agree with the [official Vaxtron technical specifications](https://docs.gcc.rug.nl/vaxtron/specifications/) and [GPU job instructions](https://docs.gcc.rug.nl/vaxtron/gpu/). Verify the available modules, resources, walltime and authorized storage on the target cluster. Use a Vaxtron-compatible runtime; a binary built for the Nibbler CUDA toolkit and GPU architectures is not assumed to be compatible.

## Installation

Configure authorized SSH access according to the [official Vaxtron login instructions](https://docs.gcc.rug.nl/vaxtron/logins-macos-linux/). Connect from the local workstation:

```bash
ssh foyer+vaxtron
```

Navigate to the allocated project storage (the default setup seed uses `tmp04` rather than Nibbler's `tmp02`) and [obtain the source](../readme.md#1-connect-and-obtain-the-source), either by cloning or transferring a verified checkout. Use the repository root for subsequent commands. Check available partitions with `sinfo -s`. For an existing complete runtime, proceed directly to [runtime artifact verification](../readme.md#3-verify-runtime-artifacts).

### New runtime

`setup_vaxtron_models.sbatch` does not build llama.cpp. An initial build uses `setup_vaxtron_runtime.sh` with `BUILD_LLAMA=1` in a compatible compute allocation. For example, subject to the site's permitted GPU setup resources:

```bash
srun --partition=gpu_xe7745 --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --mem=64G --gres=gpu:rtx6000:2 \
  --time=04:00:00 --pty bash -i
```

Inside the compute allocation, load the required modules:

```bash
module purge &&
  module load GCCcore/11.3.0 CUDA/13.3.1 Python/3.10.4-GCCcore-11.3.0 &&
  module avail CMake
```

Load a CMake module compatible with the Vaxtron compiler and CUDA stack if CMake is not already available. The setup script does not prescribe a specific Vaxtron CMake version. Verify the tools and GPU allocation:

```bash
command -v cmake
command -v python3
command -v nvcc
cmake --version
nvcc --version
nvidia-smi
```

Resolve any missing prerequisite before proceeding. Set `CUDA_HOME` to the compatible toolkit root if the configured default is not appropriate. Build and provision the runtime:

```bash
BUILD_LLAMA=1 \
BUILD_JOBS="${SLURM_CPUS_PER_TASK:-4}" \
bash setup_vaxtron_runtime.sh
```

This provisions the pinned llama.cpp source and CUDA build, checksum-verified Gemma and GLM-OCR artifacts, and the Python environment. The setup shell script accepts `SETUP_SUFFIX=_test` for an isolated runtime; select its actual paths before extraction. Verify the [runtime artifacts](../readme.md#3-verify-runtime-artifacts), then exit the interactive allocation. In the submission shell, set those verified runtime paths again.

### Existing executable: refresh models and dependencies

If `.runtime/llama.cpp/build/bin/llama-server` is present and compatible, submit the CPU setup job:

```bash
test -x .runtime/llama.cpp/build/bin/llama-server &&
  sbatch --export=ALL setup_vaxtron_models.sbatch
```

This wrapper requests `cpu_r6625`, 1 node, 1 task, 4 CPUs, 16 GB host memory and four hours. It loads the Python module and invokes `setup_vaxtron_runtime.sh` with `BUILD_LLAMA=0`. Logs are `vaxtron_setup-<jobid>.out` and `vaxtron_setup-<jobid>.err`. The wrapper checks the default executable path; a custom runtime requires invoking the setup shell script with appropriate overrides in a suitable allocation. Refresh may update source, model files or dependencies without rebuilding the executable. Wait for successful completion using Slurm accounting, then verify actual binary compatibility and artifact identity.

## Execution

Set the [verified runtime paths](../readme.md#3-verify-runtime-artifacts), [explicit development-validation profile](../readme.md#explicit-development-validation-profile) and [input paths](../readme.md#1-stage-input) in the submission shell. From the repository root, using the authorized GPU partition:

```bash
test -r "$PDF" && test ! -e "$OUTPUT" &&
  SUBMISSION="$(sbatch --parsable --partition=gpu_xe7745 --export=ALL run_vaxtron_cohort.sbatch \
    -p all --pdfs "$PDF" -o "$OUTPUT")" &&
  JOB_ID="${SUBMISSION%%;*}" &&
  printf 'Job ID: %s\n' "$JOB_ID"
```

The default OCR executable is `LLAMA_BIN`; `OCR_VLM_LLAMA_BIN` can select an alternative compatible executable. Include a weak/scanned PDF in OCR acceptance testing.

Follow the main README's [monitoring](../readme.md#3-monitor-execution), [output validation](../readme.md#output-and-validation) and [retrieval](../readme.md#4-retrieve-the-result) instructions. Vaxtron's model servers and load balancer bind to loopback. Refer to the [EMX2 integration contract](../readme.md#emx2-integration-contract) for service integration and staging acceptance.

## Implementation references

- [Extraction batch script](../run_vaxtron_cohort.sbatch)
- [Runtime wrapper](../src/run_vaxtron_cohort.sh)
- [Runtime setup script](../setup_vaxtron_runtime.sh)
- [Model/dependency refresh batch script](../setup_vaxtron_models.sbatch)
