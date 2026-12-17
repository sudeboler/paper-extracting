# paper-extracting

Schema-aware extraction of cohort metadata from scientific publications for the MOLGENIS research data catalogue. The pipeline accepts one or more PDF publications and produces a multi-sheet Excel workbook for validation, curator review and import into MOLGENIS EMX2.

The extraction model is Gemma 4 31B Instruct, served locally by llama.cpp using quantized `Q4_K_M` weights in GGUF format. Text is extracted from the PDF; optical character recognition (OCR) with GLM-OCR is available when the text layer is insufficient. Task-specific prompts guide metadata extraction. The EMX2 data model defines the target fields and relationships, and its ontologies supply controlled vocabulary terms. These inputs constrain extraction and normalization; export checks assess key, reference and schema integrity. No hosted LLM API is required for the documented inference route.

This repository is derived from [MOLGENIS/paper-extracting](https://github.com/molgenis/paper-extracting), originally developed in [PieterJansma/paper-extracting](https://github.com/PieterJansma/paper-extracting).

**Implementation status:** development version with regression tests and an end-to-end Nibbler extraction. See [Testing and reproducibility](#testing-and-reproducibility) for the validated source revision and scope of validation.

## Contents

- [Requirements and cluster configuration](#requirements-and-cluster-configuration)
- [Installation](#installation)
- [Run configuration](#run-configuration)
- [Execution](#execution)
- [Output and validation](#output-and-validation)
- [EMX2 integration contract](#emx2-integration-contract)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Troubleshooting](#troubleshooting)
- [Repository structure](#repository-structure)

## Requirements and cluster configuration

- Access to a Slurm HPC cluster with the required NVIDIA GPUs, compatible CUDA/compiler modules and sufficient storage for the runtime, models, PDFs and results.
- Git, Bash, Python 3.10 or later, and a compatible CMake installation for building llama.cpp.
- Access to the model, package and EMX2 source repositories or verified institutional caches.
- A PDF authorized for processing and an appropriate input/output storage location.
- SSH and `rsync` for manual transfers between a workstation and the cluster.

| Setting | Nibbler | Vaxtron |
| --- | --- | --- |
| SSH alias (GCC client configuration) | `tunnel+nibbler` | `foyer+vaxtron` |
| Extraction batch script | `run_cluster_cohort.sbatch` | `run_vaxtron_cohort.sbatch` |
| Execution wrapper | `src/run_cluster_cohort.sh` | `src/run_vaxtron_cohort.sh` |
| Partition declared in extraction script | `gpu` | `gpu_xe7745` |
| GPU partition listed in GCC specifications | `gpu_a40` | `gpu_xe7745` |
| GPU request | `gpu:a40:2` | `gpu:rtx6000:2` |
| Nodes / tasks / CPUs per task | 1 / 1 / 4 | 1 / 1 / 4 |
| Host memory / extraction walltime | 64 GB / 1 hour | 64 GB / 1 hour |
| Python module | `Python/3.10.4-GCCcore-11.3.0` | `Python/3.10.4-GCCcore-11.3.0` |
| CUDA module | `CUDA/12.2.0` | `CUDA/13.3.1` |
| Build CUDA architectures | `86;89` | `120` |
| Setup seed directory | `/groups/umcg-gcc/tmp02/users/$USER` | `/groups/umcg-gcc/tmp04/users/$USER` |

The resource requests and module versions are repository settings, not guarantees of availability. The GCC technical specifications list the GPU partitions shown above; the Nibbler script declares `gpu`, so the submission examples use an explicit `gpu_a40` override where that partition is available and authorized. Verify the partition, account, time limit and modules on the actual cluster. Slurm's `--mem` specifies host memory, not GPU memory. Build and run CUDA workloads in compute allocations, not on login nodes. Use cluster-compatible runtimes.

Official GCC documentation: [Nibbler SSH configuration](https://docs.gcc.rug.nl/nibbler/logins-macos-linux/), [Nibbler technical specifications](https://docs.gcc.rug.nl/nibbler/specifications/), [Nibbler GPU jobs](https://docs.gcc.rug.nl/nibbler/gpu/); [Vaxtron SSH configuration](https://docs.gcc.rug.nl/vaxtron/logins-macos-linux/), [Vaxtron technical specifications](https://docs.gcc.rug.nl/vaxtron/specifications/), [Vaxtron GPU jobs](https://docs.gcc.rug.nl/vaxtron/gpu/).

## Installation

### 1. Connect and obtain the source

Configure SSH access using the official instructions above. From the local workstation, connect to the target cluster using the corresponding configured alias:

```bash
# Nibbler
ssh tunnel+nibbler
```

```bash
# Vaxtron
ssh foyer+vaxtron
```

On the cluster, navigate to an allocated project directory. For example, where the corresponding user storage is provisioned:

```bash
# Nibbler; for Vaxtron use tmp04 instead of tmp02.
PROJECT_ROOT="/groups/umcg-gcc/tmp02/users/$USER"
test -d "$PROJECT_ROOT" && test -w "$PROJECT_ROOT" &&
  mkdir -p "$PROJECT_ROOT/Repositories" "$PROJECT_ROOT/paper-extracting-inputs" &&
  cd "$PROJECT_ROOT/Repositories"
```

Check the available partitions with `sinfo -s` and select the authorized GPU partition. Clone the development branch containing the validated implementation (the fork's default branch and upstream repository need not contain these corrections):

```bash
git clone --branch fix/emx2-safe-reconciliation-8910807 \
  https://github.com/sudeboler/paper-extracting.git paper-extracting &&
  cd paper-extracting
```

If the cluster cannot clone directly from GitHub, use an approved mirror or transfer a fresh, clean clone from the workstation. The following alternative retains the Git history without transferring an existing runtime or virtual environment. Run it on the workstation, using a new local directory and an empty authorized remote destination whose parent already exists:

```bash
SSH_ALIAS=tunnel+nibbler  # or foyer+vaxtron
REMOTE_REPO="/path/to/cluster/Repositories/paper-extracting"
git clone --branch fix/emx2-safe-reconciliation-8910807 \
  https://github.com/sudeboler/paper-extracting.git paper-extracting-transfer &&
  rsync -avhP -- paper-extracting-transfer/ "$SSH_ALIAS:$REMOTE_REPO/"
```

Connect to the cluster and enter the transferred repository. In either installation route, verify the implementation against the reference commit. Documentation-only descendants are permitted by this comparison; continue only if all checks succeed.

```bash
REFERENCE=73072980808694c7d831d98ca5661159ff388b3b
git merge-base --is-ancestor "$REFERENCE" HEAD &&
  git diff --exit-code "$REFERENCE" HEAD -- . \
    ':(exclude)readme.md' ':(exclude)docs/VAXTRON.md' &&
  test -z "$(git status --porcelain)" &&
  git rev-parse HEAD &&
  echo "PASS: validated implementation and clean checkout."
```

Record the full checked-out revision. An automated deployment should use an approved immutable revision rather than a mutable branch reference. Preserve existing working installations; reuse compatible model files or binaries on the same cluster only after verifying them. The Python environment must correspond to this checkout, including its dependencies and editable installation. If an existing runtime is complete, skip setup and proceed to [runtime artifact verification](#3-verify-runtime-artifacts).

### 2. Prepare the runtime

The setup scripts provision the pinned llama.cpp source, checksum-verified Gemma and GLM-OCR files, and a Python virtual environment. By default they install the dependencies from `requirements.lock` when present and install the project in editable mode. `BUILD_LLAMA=1` enables the CUDA build. Setup requires access to the relevant repositories or approved configured sources. An existing model file is reused only if its checksum matches. Setup may update files, source checkouts and dependencies; use a separate runtime when preserving a validated installation.

#### Nibbler

From the repository root:

```bash
sbatch --partition=gpu_a40 --export=ALL,BUILD_LLAMA=1 setup_cluster_runtime.sbatch
```

The setup allocation requests 1 node, two A40 GPUs, 4 CPUs, 32 GB host memory and four hours. The setup batch script does not specify a partition; the example supplies the documented GPU partition explicitly. Use the authorized partition and walltime for your allocation. It attempts to load GCCcore/11.3.0, CMake/3.23.1-GCCcore-11.3.0, CUDA/12.2.0 and Python/3.10.4-GCCcore-11.3.0 before calling `setup_cluster_runtime.sh`. The setup script defaults `CUDA_HOME` to `/usr/local/cuda` if unset. Verify the CUDA toolkit and module loads; module-load failures in the batch wrapper are non-fatal. If required, set `CUDA_HOME` to the compatible toolkit before submission.

Monitor the returned setup job ID with `squeue -j JOB_ID` and `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed` (replace `JOB_ID` with the actual number). Check `setup_cluster_runtime_<jobid>.out` and `setup_cluster_runtime_<jobid>.err` and wait for successful completion. `BUILD_LLAMA=0` can refresh an existing runtime without building llama.cpp; verify executable compatibility before reuse.

For manual setup, request an authorized compute allocation (example):

```bash
srun --partition=gpu_a40 --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --mem=32G --gres=gpu:a40:2 --time=04:00:00 --pty bash -i
```

Inside the compute allocation, from the repository root:

```bash
module purge &&
  module load GCCcore/11.3.0 CMake/3.23.1-GCCcore-11.3.0 \
    CUDA/12.2.0 Python/3.10.4-GCCcore-11.3.0 &&
  command -v cmake && command -v nvcc && command -v python3
```

Confirm `CUDA_HOME` matches the loaded toolkit (set it explicitly if needed), then build:

```bash
BUILD_LLAMA=1 BUILD_JOBS="${SLURM_CPUS_PER_TASK:-4}" \
  bash setup_cluster_runtime.sh
```

Leave the interactive allocation when setup is complete. Both setup shell scripts support `SETUP_SUFFIX=_test` for separate `.runtime_test/` and `.venv.cluster_test/` directories when no explicit path overrides are supplied. For extraction, select those paths explicitly. The Nibbler batch setup accepts the suffix via `--export=ALL,BUILD_LLAMA=1,SETUP_SUFFIX=_test`.

#### Vaxtron

Follow the [Vaxtron installation guide](docs/VAXTRON.md) to build a new CUDA-compatible runtime. For an existing compatible executable at `.runtime/llama.cpp/build/bin/llama-server`, the model and dependency refresh can be submitted with:

```bash
sbatch --export=ALL setup_vaxtron_models.sbatch
```

This CPU job uses `BUILD_LLAMA=0` and does not compile llama.cpp. Wait for successful completion before verifying the runtime.

### 3. Verify runtime artifacts

The default repository-local layout is:

```text
.runtime/
  llama.cpp/build/bin/llama-server
  GGUF/
    gemma-4-31B-it-Q4_K_M.gguf
    GLM-OCR/
      GLM-OCR-Q8_0.gguf
      mmproj-GLM-OCR-Q8_0.gguf
.venv.cluster/
  bin/python
```

`WORKDIR` is a setup seed location for existing model files (for example, under `$WORKDIR/Models/GGUF`); it does not define the checkout or runtime root. To use verified existing artifacts, adjust the supported runtime paths below. Set these paths from the repository root in the shell that will submit the extraction job:

```bash
# Runtime paths (adjust for a verified external runtime)
export RUNTIME_ROOT="$PWD/.runtime"
export VENV_DIR="$PWD/.venv.cluster"
export LLAMA_BIN="$RUNTIME_ROOT/llama.cpp/build/bin/llama-server"
export MODEL_PATH="$RUNTIME_ROOT/GGUF/gemma-4-31B-it-Q4_K_M.gguf"
export OCR_VLM_MODEL_PATH="$RUNTIME_ROOT/GGUF/GLM-OCR/GLM-OCR-Q8_0.gguf"
export OCR_VLM_MMPROJ_PATH="$RUNTIME_ROOT/GGUF/GLM-OCR/mmproj-GLM-OCR-Q8_0.gguf"
```

Verify the executable, interpreter and configured model checksums at the selected paths. Continue only when all checks pass:

```bash
test -x "$VENV_DIR/bin/python" &&
  test -x "$LLAMA_BIN" &&
  printf '%s  %s\n' \
    4f369f8fe0e1bedc5caee9abb89316887f548f80f3035398a5d222a737e699e6 "$MODEL_PATH" \
    45bc244a6446aff850521dc41f18bc8d7105ad5f0c2c8c28af04e7cc4f4d50b1 "$OCR_VLM_MODEL_PATH" \
    9c4b58e33e316ed142eb5dcb41abec3844d3e6e5dc361ffb782c3fa9d175141f "$OCR_VLM_MMPROJ_PATH" |
  sha256sum -c - &&
  echo "PASS: configured runtime files verified."
```

| Configured artifact | Revision |
| --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `e21cdc11a0461d8b0cbd28cc356d993bf6be7282` |
| [Gemma GGUF distribution](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF) | `31311383e7f05e21e39dc69b39285be9cdeb1257` |
| [GLM-OCR GGUF distribution](https://huggingface.co/ggml-org/GLM-OCR-GGUF) | `65a42de1148dbed2297e922b5dbc7d9b70c36578` |

These are configured setup revisions and expected file hashes, not measurements of historical jobs. Retain the measured hashes from the actual selected paths. A matching source revision alone does not establish binary identity or CUDA compatibility.

## Run configuration

### Inference and OCR

The wrappers start two independent Gemma inference replicas, one per allocated GPU, and route requests through a TCP load balancer. The model is not split across the two GPUs in this extraction mode. For weak PDFs, the conditional OCR path can prefetch text using GLM-OCR before starting Gemma. Nibbler may select an accessible legacy shared OCR executable; otherwise it uses `LLAMA_BIN`. Vaxtron defaults to `LLAMA_BIN`. An alternative compatible OCR executable can be selected with `OCR_VLM_LLAMA_BIN`.

| Setting | Script/base configuration |
| --- | --- |
| Context (`CTX`) | 20,000 tokens (wrapper default) |
| Slots (`SLOTS`) | 1 per extraction server |
| Generated token limit / temperature | 12,000 / 0.0 (base TOML) |
| Reasoning | Disabled by default when supported by the server |
| Port allocation | Automatic by default (`AUTO_PORTS=1`) |

Historical client configuration or status identifiers may contain NuExtract or Qwen terminology. Model identity is established from the selected `MODEL_PATH`, verified weight artifact and inference server metadata.

### EMX2 schema and ontology

The schema source is [molgenis/molgenis-emx2](https://github.com/molgenis/molgenis-emx2); the data-model profile is `UMCGCohortsStaging`. The profile identifies the data model, not a connection to a staging database. The runtime registry supplies schema restrictions, ontology labels, key/reference structure and catalogue defaults. Catalogue-derived defaults must be distinguished from facts extracted from a source publication.

The wrappers default to `main` for EMX2 source retrieval. For reproducible strict imports, use a full 40-character pinned EMX2 commit and enable the dynamic runtime and strict validation. Strict final import validation is opt-in (`COHORT_STRICT_EMX2_IMPORT=1`).

### Explicit development-validation profile

The following settings define the recommended profile for technical validation of the extraction and import workflow. The 40,960-token context was used for the Nibbler Maastricht development run; verify that it fits the target allocation. This profile is not a frozen evaluation configuration.

After verifying the runtime paths above, set the following environment variables in the same submission shell from the repository root:

```bash
# EMX2 schema, ontology and import validation
export MOLGENIS_EMX2_REPO=molgenis/molgenis-emx2
export MOLGENIS_EMX2_REF=1cb350abd1538e0f6d1b0bfea575ea9ad4f85cae
export EMX2_PROFILE=UMCGCohortsStaging
export AUTO_FETCH_EMX2_ONTOLOGIES=1
export EMX2_REQUIRED_PATHS_STRICT=1
export COHORT_DYNAMIC_EMX2_RUNTIME=1
export COHORT_STRICT_EMX2_IMPORT=1

# Maintained prompt templates with dynamic registry constraints
export COHORT_DYNAMIC_PROMPTS=0
export COHORT_PROMPT_SCHEMA_SYNC=0
export COHORT_PROMPT_SCHEMA_SYNC_LLM=0
export COHORT_PROMPT_SCHEMA_PUSH_GIT=0

# Inference
export CTX=40960
export AUTO_PORTS=1
export SLOTS=1
export NGL=999
export LLM_MAX_TOKENS=12000
export LLM_CHUNKING_ENABLED=false
export LLM_DISABLE_THINKING=1
export LLM_REASONING_BUDGET=0
export STRIP_REFERENCES=1

# Conditional OCR and explicit result retrieval
export OCR_VLM_ENABLE=1
export OCR_VLM_PREFETCH_MODE=1
export SYNC_OUTPUT_ENABLE=0
```

`COHORT_DYNAMIC_PROMPTS=0` retains the maintained task definitions; it does not disable registry constraints. The schema-sync settings disable optional prompt rewriting. Preserve revision-specific EMX2 caches (the default cache is run-specific). Do not combine source files from different EMX2 revisions. Set `OCR_VLM_LLAMA_BIN` explicitly when adopting a verified external OCR executable; test OCR with a document that requires it.

## Execution

### 1. Stage input

Transfer an authorized PDF to an existing input directory on the selected cluster. From a local workstation, for example:

```bash
SSH_ALIAS=tunnel+nibbler  # or foyer+vaxtron
LOCAL_PDF="/path/to/paper.pdf"
REMOTE_INPUT="/path/to/cluster/input-directory"
test -r "$LOCAL_PDF" &&
  rsync -avhP -- "$LOCAL_PDF" "$SSH_ALIAS:$REMOTE_INPUT/"
```

On the cluster, from the repository root, set the actual input path and a unique output filename. The repository also contains development examples; an authorized text-based example such as `data/oncolifes.pdf` may be used for a smoke test.

```bash
PDF="/path/to/cluster/input-directory/paper.pdf"
OUTPUT="cohort_$(date -u +%Y%m%dT%H%M%SZ)_$$.xlsx"
```

### 2. Submit the job

Apply [the run configuration](#explicit-development-validation-profile) in the same submission shell. Choose **one** cluster-specific setting (adjust the partition only if required by the authorized scheduler configuration):

```bash
# Nibbler
BATCH_SCRIPT=run_cluster_cohort.sbatch
PARTITION=gpu_a40
```

```bash
# Vaxtron
BATCH_SCRIPT=run_vaxtron_cohort.sbatch
PARTITION=gpu_xe7745
```

Submit the extraction:

```bash
test -r "$PDF" && test ! -e "$OUTPUT" &&
  SUBMISSION="$(sbatch --parsable --partition="$PARTITION" --export=ALL "$BATCH_SCRIPT" \
    -p all --pdfs "$PDF" -o "$OUTPUT")" &&
  JOB_ID="${SUBMISSION%%;*}" &&
  printf 'Job ID: %s\n' "$JOB_ID"
```

`-p all` selects extraction passes and belongs after the batch-script name. Slurm resource options belong before the script name. Submit from the repository root, as the launchers use the Slurm submission directory. Always specify input and output explicitly; the wrappers otherwise select a bundled development example. `--parsable` returns the job identifier, optionally with a cluster suffix. Submission does not establish successful completion.

### 3. Monitor execution

Using the submitted numeric job ID:

```bash
squeue -j "$JOB_ID"
sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed,AllocTRES
scontrol show job "$JOB_ID"
```

The default extraction job log names are `cohort_extract-<jobid>.out` and `cohort_extract-<jobid>.err`. Application status is written under `logs/runs/<jobid>/` as the job progresses. Once the files exist, inspect them with:

```bash
tail -n 40 "cohort_extract-${JOB_ID}.out" "cohort_extract-${JOB_ID}.err"
tail -n 20 "logs/runs/$JOB_ID/status.jsonl"
```

The `StdOut` and `StdErr` fields in `scontrol show job` identify the scheduler log paths when overridden. A pending job may have no logs; a job that has left the queue should be checked using accounting.

### 4. Retrieve the result

After successful completion and the checks in [Output and validation](#output-and-validation), transfer the candidate workbook and associated run artifacts. From a workstation:

```bash
SSH_ALIAS=tunnel+nibbler  # or foyer+vaxtron
REMOTE_OUTPUT="/path/to/paper-extracting/cohort_output.xlsx"
LOCAL_DEST="$(mktemp -d "$HOME/Documents/cluster_data.XXXXXX")" &&
  rsync -avhP -- "$SSH_ALIAS:$REMOTE_OUTPUT" "$LOCAL_DEST/"
```

Retrieve the relevant run record and sidecars using their actual paths. Retain the original workbook independently of curator edits.

### Additional options

With the same configured environment, the launcher accepts multiple inputs and selected passes:

```bash
sbatch --partition="$PARTITION" --export=ALL "$BATCH_SCRIPT" -p all \
  --pdfs /path/to/first.pdf /path/to/second.pdf \
  --paper-names first second -o multi_cohort.xlsx

sbatch --partition="$PARTITION" --export=ALL "$BATCH_SCRIPT" -p A C E \
  --pdfs "$PDF" -o partial_cohort.xlsx
```

Selected passes are intended for development/debugging, not a complete export; strict validation may reject incomplete results. Use unique output filenames.

| Option | Function |
| --- | --- |
| `--ocr` | Force OCR prefetch for selected PDFs |
| `--ocr-force-use` | Force prefetch and prefer OCR text |
| `--ocr-dump` | Generate text comparison artifacts |
| `OCR_VLM_ENABLE=0` | Disable OCR for an explicitly text-only condition |
| `RUNTIME_ROOT`, `VENV_DIR`, `LLAMA_BIN`, `MODEL_PATH` | Select runtime paths |
| `OCR_VLM_LLAMA_BIN`, `OCR_VLM_MODEL_PATH`, `OCR_VLM_MMPROJ_PATH` | Select OCR runtime paths |
| `LOCAL_RSYNC_DEST`, `LOCAL_RSYNC_HOST`, `SYNC_OUTPUT_ENABLE`, `SYNC_REQUIRED` | Optional transfer controls |

OCR CLI flags follow the batch-script name. Inside an allocated GPU compute session with the required modules and configured environment, direct invocation is also available for debugging:

```bash
# Nibbler
bash src/run_cluster_cohort.sh -p all --pdfs "$PDF" -o "$OUTPUT"
# Vaxtron: use bash src/run_vaxtron_cohort.sh with the same arguments.
```

Batch submission is the standard execution route. Optional automatic transfer requires authorized compute-node connectivity to the destination; manual retrieval is the documented default.

## Output and validation

The primary output is the multi-sheet `.xlsx` file specified by `-o`. Sheets depend on the input and data model, and may include Collections, Publications, Organisations, Contacts, Subpopulations and Collection events.

The default run directory is `logs/runs/<Slurm-job-id>/`:

| Artifact | Description |
| --- | --- |
| `status.jsonl` | Execution state and progress |
| `config.runtime.toml` | Effective runtime configuration |
| `prompts.runtime.toml` | Run-specific maintained prompts, when generated |
| `pipeline_issues.json` | Pipeline findings, when generated |
| `emx2_cache/` | Run-specific EMX2 source cache, when fetched |
| `logs/` | Runtime and model logs |
| `ocr_prefetch/` | Prefetched OCR text, when applicable |

Output sidecars can include `<output>.dynamic_emx2_registry.json`, `<output>.dynamic_prompt_constraints.json`, `<output>.dynamic_prompts.toml`, `<output>.narrative_audit.json` and `<output>.organisation_review.json`. Artifact availability depends on the configuration and execution stage.

### Acceptance criteria

1. Slurm reports successful completion and a zero exit status.
2. The source revision, model artifacts, effective configuration and EMX2 registry match the intended run.
3. The workbook passes the strict import-contract checks and blocking issues are resolved; review diagnostic findings separately from informational/default-value records.
4. The export conforms to the target schema, exact ontology labels, required fields, primary/composite keys, references and multivalue encoding.
5. A qualified curator verifies source-supported cohort facts and reviews catalogue-derived defaults before staging import.

Strict-validation failures can leave a workbook and diagnostics on disk while returning a nonzero exit status. File existence or structural validity alone does not establish factual accuracy or readiness for production publication.

## EMX2 integration contract

The repository provides PDF-to-workbook extraction and its validation artifacts. The catalogue-side PDF submission, HPC scheduling and result-return service is outside this repository's current end-to-end implementation.

| Interface | Contract |
| --- | --- |
| Input | Authorized PDF path on cluster storage; explicit extraction pass selection with `-p all` for a complete export |
| Execution | Cluster-specific Slurm batch launcher, immutable implementation revision and explicit model/schema configuration |
| Submission result | Slurm job identifier from `sbatch --parsable` |
| Progress and completion | Slurm state/exit code and application `status.jsonl` when available |
| Output | Unique workbook path supplied via `-o`, plus associated diagnostics and provenance |
| Failure | Nonzero exit, missing result, wrong revision or unresolved blocking validation issue; retain diagnostics and do not import the candidate |

A service integration should associate a unique request identifier with the input identity, Slurm job identifier, output path and provenance; track state transitions and reconcile job status before retrying. Use the repository root as the submission directory, pass an explicit readable PDF path and unique output path, and isolate request artifacts. It must enforce strict schema validation and preserve workbook semantics, including composite references and multivalued columns. Any conversion to per-table CSV requires staging-import verification. Validate both successful and failing requests against the intended staging data model before automated import.

Use authorized service identities, job isolation and approved transfer paths. In the current wrappers, Gemma and OCR servers bind to loopback; the Nibbler TCP load balancer binds to all compute-node interfaces, while Vaxtron's binds to loopback. The wrappers do not constitute an authenticated public inference service. Confirm network isolation and access controls before service deployment.

## Testing and reproducibility

Use a separate compatible test environment with project and development dependencies installed (`dev` optional dependency group in `pyproject.toml`):

```bash
python -B -m pytest tests -q --tb=short -p no:cacheprovider
```

The [implementation reference `73072980808694c7d831d98ca5661159ff388b3b`](https://github.com/sudeboler/paper-extracting/commit/73072980808694c7d831d98ca5661159ff388b3b) passed 181 CPU regression tests and was used for the cumulative Maastricht development extraction on Nibbler. This is development validation, not an independent estimate of extraction accuracy or an experimental freeze. Before operational deployment, confirm extraction and the OCR path on the target cluster and verify staging import. The Vaxtron deployment route is documented but this cumulative checkpoint has not been newly validated end to end on Vaxtron.

For each research run, retain the following in authorized storage:

- Implementation commit and working-tree state; input-document identity and SHA-256.
- Actual model, projector and executable hashes; llama.cpp revision/build, GPU model and driver, Python environment and dependency versions.
- Effective inference settings, OCR path/policy, runtime prompts and configuration; EMX2 revision, registry and ontology snapshot.
- Slurm identifier, allocation, status, exit code, elapsed time, original workbook and diagnostics; record failed jobs and reruns.
- Reference annotations, curator corrections and review-time measurements, separately from the original output.

Example provenance commands from the configured repository environment:

```bash
git rev-parse HEAD
git status --short
git -C "$RUNTIME_ROOT/llama.cpp" rev-parse HEAD
sha256sum "$MODEL_PATH" "$LLAMA_BIN" "$OCR_VLM_MODEL_PATH" "$OCR_VLM_MMPROJ_PATH"
sha256sum "$PDF" "$OUTPUT"
"$VENV_DIR/bin/python" -m pip freeze
```

Record the OCR executable hash separately when it differs from `LLAMA_BIN`, and GPU/driver details within the compute allocation. Retain the resolved runtime prompt and registry artifacts and their hashes. A compatible source checkout is not proof of the exact historical binary. For independent evaluation, version the experimental configuration, separate development and evaluation corpora, and treat changes to the code, model, prompts, schema, OCR or context as distinct experimental conditions.

Do not commit restricted PDFs, model weights, credentials, private logs, virtual environments or evaluation outputs. Review permissions for distributing tracked examples. Store research records according to institutional retention and backup requirements; cluster temporary storage may not be backed up.

## Troubleshooting

| Symptom | Investigation |
| --- | --- |
| Job pending | Inspect `squeue` and `scontrol show job`; reconcile existing submissions before retrying. |
| Missing model or server | Check selected runtime paths, executable compatibility and artifact checksums. |
| CUDA or module error | Check the target cluster's modules, toolkit, GPU architecture and build output. |
| Out of memory or health timeout | Inspect allocation, model logs, context and server readiness. |
| OCR failure | Verify the model, projector, OCR executable and weak-PDF test. |
| EMX2 fetch or validation failure | Verify the pinned revision/cache and retain diagnostics; do not import failed exports. |
| Unexpected model label | Verify weight identity and server metadata rather than legacy status identifiers. |
| Transfer failure | Verify permissions and the actual output location. |

## Repository structure

| Path | Role |
| --- | --- |
| [`run_cluster_cohort.sbatch`](run_cluster_cohort.sbatch), [`run_vaxtron_cohort.sbatch`](run_vaxtron_cohort.sbatch) | Slurm extraction entrypoints |
| [`src/run_cluster_cohort.sh`](src/run_cluster_cohort.sh), [`src/run_vaxtron_cohort.sh`](src/run_vaxtron_cohort.sh) | Runtime orchestration |
| [`setup_cluster_runtime.sh`](setup_cluster_runtime.sh), [`setup_vaxtron_runtime.sh`](setup_vaxtron_runtime.sh) | Runtime provisioning |
| [`setup_cluster_runtime.sbatch`](setup_cluster_runtime.sbatch), [`setup_vaxtron_models.sbatch`](setup_vaxtron_models.sbatch) | Setup batch entrypoints |
| `src/main_cohort.py` | Extraction orchestration and workbook export |
| `src/extract_pipeline.py`, `src/llm_client.py` | PDF processing and LLM interaction |
| `src/emx2_dynamic_runtime.py`, `src/cohort_dynamic_prompts.py` | EMX2 registry and dynamic constraints |
| `src/cohort_runtime_utils.py`, `src/cohort_narrative_policy.py` | Runtime and narrative policies |
| `src/fix_molgenis_staging_types_dynamic.py` | EMX2 export normalization |
| `config.cohort.toml`, `prompts/prompts_cohort.toml` | Base settings and maintained prompts |
| `prompts/archive/`, `schemas/` | Historical prompt configurations and schema documentation |
| `tests/`, `pyproject.toml`, `requirements.lock` | Regression tests and dependency configuration |
| [`docs/VAXTRON.md`](docs/VAXTRON.md) | Vaxtron-specific runtime installation and execution |

See [LICENSE.txt](LICENSE.txt) for the repository license. The model artifacts and upstream components are subject to their respective licenses and terms.
