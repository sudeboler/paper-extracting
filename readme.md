# paper-extracting

Schema-aware, locally executed large language model (LLM) extraction of cohort metadata from scientific publications for the MOLGENIS research data catalogue.

The pipeline accepts one or more PDF publications and produces a multi-sheet Excel workbook containing structured cohort metadata for review and import into MOLGENIS EMX2. It uses Gemma 4 31B Instruct for extraction, optional GLM-OCR for weak or scanned PDFs, and the EMX2 data model and ontologies for metadata constraints and normalization.

This repository is a development fork of [MOLGENIS/paper-extracting](https://github.com/molgenis/paper-extracting), which in turn derives from [PieterJansma/paper-extracting](https://github.com/PieterJansma/paper-extracting).

**Status:** Validated development implementation; experimental freeze and independent scientific evaluation pending. The extraction has been demonstrated on Nibbler, including the cumulative Maastricht development run, and the implementation has a Vaxtron-specific execution route. A fresh end-to-end run on each deployment environment is required before operational acceptance. The workbook is a candidate for curator review, not a guarantee of factual correctness or authorization to publish data.

## Source version and deployment status

The instructions below describe the **validated development implementation**, [commit `7307298`](https://github.com/sudeboler/paper-extracting/commit/73072980808694c7d831d98ca5661159ff388b3b), on [`fix/emx2-safe-reconciliation-8910807`](https://github.com/sudeboler/paper-extracting/tree/fix/emx2-safe-reconciliation-8910807). Do not assume that a normal clone of the fork's default `main` branch or the original MOLGENIS repository contains these cumulative corrections. Always select and verify the intended commit before preparing a run. The instructions are source-checked as of 16 December 2026; the cluster resources, module availability and existing binary compatibility still require confirmation on the actual infrastructure.

## Contents

- [Choose your cluster](#choose-your-cluster)
- [Quick start with a prepared runtime](#quick-start-with-a-prepared-runtime)
- [Prepare a new runtime](#prepare-a-new-runtime)
- [Model and metadata configuration](#model-and-metadata-configuration)
- [Output and validation](#output-and-validation)
- [Additional run options](#additional-run-options)
- [Testing and reproducibility](#testing-and-reproducibility)
- [EMX2 integration](#emx2-integration)
- [Troubleshooting](#troubleshooting)
- [Repository structure](#repository-structure)

## Choose your cluster

Nibbler and Vaxtron use different Slurm partitions, GPU resource names and CUDA builds. Use the launcher and runtime prepared for your cluster; do not copy a compiled CUDA runtime or virtual environment between clusters without validating compatibility.

| Setting | Nibbler | Vaxtron |
| --- | --- | --- |
| SSH alias used in this project (local configuration) | `tunnel+nibbler` | `foyer+vaxtron` |
| Extraction launcher | `run_cluster_cohort.sbatch` | `run_vaxtron_cohort.sbatch` |
| Execution wrapper | `src/run_cluster_cohort.sh` | `src/run_vaxtron_cohort.sh` |
| Extraction partition in script | `gpu` | `gpu_xe7745` |
| GPU resource in script | `gpu:a40:2` | `gpu:rtx6000:2` |
| Nodes / tasks / CPUs per task | 1 / 1 / 4 | 1 / 1 / 4 |
| Host RAM / extraction time limit | 64 GB / 1 hour | 64 GB / 1 hour |
| Python module in wrappers | `Python/3.10.4-GCCcore-11.3.0` | `Python/3.10.4-GCCcore-11.3.0` |
| CUDA module in wrappers | `CUDA/12.2.0` | `CUDA/13.3.1` |
| CUDA architecture configured by build script | `86;89` | `120` |
| Setup | `setup_cluster_runtime.sbatch` | `setup_vaxtron_runtime.sh`; `setup_vaxtron_models.sbatch` for an existing build |
| Typical setup seed directory | `/groups/umcg-gcc/tmp02/users/$USER` | `/groups/umcg-gcc/tmp04/users/$USER` |

These are **settings in the inspected source code**, not a guarantee that every partition, module, GPU or storage path is currently available to every account. Confirm authorized resources with the HPC administrators. Slurm's `--mem` is host RAM, not GPU memory. See the [Vaxtron guide](docs/VAXTRON.md) for site-specific details.

## Quick start with a prepared runtime

### 1. Prerequisites and SSH access

- Authorized access to the selected HPC cluster, an appropriate Slurm allocation, and sufficient approved storage for the models, runtime, PDFs and run artifacts.
- Bash, Git, Python (project requires Python >= 3.10), Slurm, and the necessary CUDA/compiler environment.
- A prepared, cluster-compatible `llama-server`, model artifacts and Python environment. If these are missing, use [Prepare a new runtime](#prepare-a-new-runtime).
- Access from the relevant setup/run node to the approved model, package and EMX2 source repositories, or a separately verified institutional mirror/cache.
- A publication PDF that you are authorized to process.
- An approved SSH configuration and `rsync` (or another approved transfer mechanism) if working from a local machine.

Only connect or submit jobs when the infrastructure team has authorized access. Do not run extraction or compile CUDA code on the login node.

From your **local computer**, choose the appropriate SSH command. These are the SSH aliases used by the project author, not universal hostnames; the colleague running the tool must have equivalent authorized SSH configuration and access.

**Nibbler**

```bash
ssh tunnel+nibbler
```

**Vaxtron**

```bash
ssh foyer+vaxtron
```

If access is unavailable, contact the infrastructure team or use their approved connection instructions; do not bypass an access restriction. Do not copy another user's credentials or SSH private keys.

Once connected, identify your authorized project storage. The setup scripts use the following default seed locations; the actual checkout and input directories may be elsewhere. Select only your own approved directory or a team location for which you have permission. The examples below assume the corresponding storage has already been provisioned for your account.

Set the appropriate project root first (choose **one**):

Nibbler:

```bash
PROJECT_ROOT="/groups/umcg-gcc/tmp02/users/$USER"
```

Vaxtron:

```bash
PROJECT_ROOT="/groups/umcg-gcc/tmp04/users/$USER"
```

Then, on the selected cluster:

```bash
test -d "$PROJECT_ROOT" && test -w "$PROJECT_ROOT" &&
  mkdir -p "$PROJECT_ROOT/Repositories" "$PROJECT_ROOT/paper-extracting-inputs" &&
  cd "$PROJECT_ROOT/Repositories"
```

If the checks fail, stop and use the correct authorized storage supplied by the administrator. The group paths are examples consistent with the setup scripts, not a promise that a given account has access. On temporary filesystems, preserve approved run records in backed-up institutional storage.

### 2. Obtain the exact implementation

On the target cluster, from your approved repository-storage directory, clone into a **new** checkout. If the cluster cannot access GitHub directly, use an approved Git transfer or mirror of the same commit.

```bash
git clone --branch fix/emx2-safe-reconciliation-8910807 \
  https://github.com/sudeboler/paper-extracting.git paper-extracting
cd paper-extracting

# Allow a reviewed documentation-only descendant of the validated source.
VALIDATED=73072980808694c7d831d98ca5661159ff388b3b
git merge-base --is-ancestor "$VALIDATED" HEAD &&
  git diff --exit-code "$VALIDATED" HEAD -- . \
    ':(exclude)readme.md' ':(exclude)docs/VAXTRON.md' &&
  test -z "$(git status --porcelain)" &&
  echo "PASS: validated implementation and clean checkout."
git rev-parse HEAD
```

Continue only if the PASS message appears. The check allows the corrected README and Vaxtron guide to be committed separately without changing the validated source. Record the full checked-out commit. If exact historical replay of the code is required, the immutable code checkpoint is `73072980808694c7d831d98ca5661159ff388b3b`; the documentation at that historical commit is older. For an automated deployment, pin the approved full checkout commit, not a mutable branch name. Do not continue with a different implementation if the comparison fails.

If you already have this fork at the desired revision, use that checkout instead. Do not overwrite another working repository or move its existing runtime. The commit above identifies the cumulative development implementation used for the final Maastricht run; update only to an explicitly approved newer revision.

If migrating a working upstream installation, keep it intact. Reusing verified model files or a compatible executable on the same cluster can avoid downloading or compiling again, but the Python environment must include the dependencies of this checkout. An editable installation from the original repository is not proof that this fork is installed correctly. Prefer a separate environment for the fork and verify the actual executable, model hashes and dependency versions before adopting shared runtime paths. Do not reuse the upstream checkout or an unpinned schema cache as the source of the corrected implementation.

### 3. Verify the prepared runtime

Run from the repository root on the cluster. These checks assume the default repository-local runtime paths.

```bash
test -x .venv.cluster/bin/python &&
test -x .runtime/llama.cpp/build/bin/llama-server &&
test -s .runtime/GGUF/gemma-4-31B-it-Q4_K_M.gguf &&
test -s .runtime/GGUF/GLM-OCR/GLM-OCR-Q8_0.gguf &&
test -s .runtime/GGUF/GLM-OCR/mmproj-GLM-OCR-Q8_0.gguf &&
echo "Required runtime files are present."
```

Resolve any missing file before continuing. File presence alone does not establish correct model identity, CUDA compatibility or dependency versions. For existing shared runtimes, verify each artifact and use the explicit runtime overrides below.

For the standard model distribution, verify the expected setup checksums once when provisioning or adopting an existing runtime. The following commands assume the default paths on the Linux cluster:

```bash
sha256sum -c <<'CHECKSUMS'
4f369f8fe0e1bedc5caee9abb89316887f548f80f3035398a5d222a737e699e6  .runtime/GGUF/gemma-4-31B-it-Q4_K_M.gguf
45bc244a6446aff850521dc41f18bc8d7105ad5f0c2c8c28af04e7cc4f4d50b1  .runtime/GGUF/GLM-OCR/GLM-OCR-Q8_0.gguf
9c4b58e33e316ed142eb5dcb41abec3844d3e6e5dc361ffb782c3fa9d175141f  .runtime/GGUF/GLM-OCR/mmproj-GLM-OCR-Q8_0.gguf
CHECKSUMS
```

These checksum values match the inspected setup scripts. A mismatch must be resolved using the approved model artifact, not by accepting an arbitrary new hash.

### 4. Select the input and run profile

Transfer the intended PDF to approved cluster storage if it is not already there. In a separate terminal on your **local computer**, set the alias and the actual absolute input directory printed/confirmed on the cluster. Choose only the matching alias. Replace all placeholder paths before execution; the remote directory must exist and be accessible to your authorized account.

```bash
# Choose one alias:
SSH_ALIAS=tunnel+nibbler
# SSH_ALIAS=foyer+vaxtron
LOCAL_PDF="/path/to/authorized-paper.pdf"
REMOTE_INPUT="/path/to/approved/input-directory"

test -r "$LOCAL_PDF" &&
  rsync -avhP -- "$LOCAL_PDF" "$SSH_ALIAS:$REMOTE_INPUT/"
```

The following commands run **on the cluster**, from the repository root. Replace the PDF path and choose a new output name per run.

```bash
PDF="/path/to/approved/input-directory/authorized-paper.pdf"
OUTPUT="cohort_$(date -u +%Y%m%dT%H%M%SZ)_$$.xlsx"
```

Check that the PDF is readable and the output does not already exist. The submission blocks below repeat those checks.

Use the following explicit **recommended development-validation profile**. It preserves the maintained task prompts, applies constraints from a pinned EMX2 registry and enables strict import checks. It is based on the cumulative Maastricht configuration; the full historical environment and artifact checksums must still be verified before an exact scientific replay or experimental freeze.

```bash
export MOLGENIS_EMX2_REPO=molgenis/molgenis-emx2
export MOLGENIS_EMX2_REF=1cb350abd1538e0f6d1b0bfea575ea9ad4f85cae
export EMX2_PROFILE=UMCGCohortsStaging
export AUTO_FETCH_EMX2_ONTOLOGIES=1
export EMX2_REQUIRED_PATHS_STRICT=1
export COHORT_DYNAMIC_EMX2_RUNTIME=1
export COHORT_STRICT_EMX2_IMPORT=1

# Maintain the curated prompts; apply registry constraints at runtime.
export COHORT_DYNAMIC_PROMPTS=0
export COHORT_PROMPT_SCHEMA_SYNC=0
export COHORT_PROMPT_SCHEMA_SYNC_LLM=0
export COHORT_PROMPT_SCHEMA_PUSH_GIT=0

# Match the observed Maastricht inference context and output budget.
export CTX=40960
export AUTO_PORTS=1
export SLOTS=1
export NGL=999
export LLM_MAX_TOKENS=12000
export LLM_CHUNKING_ENABLED=false
export LLM_DISABLE_THINKING=1
export LLM_REASONING_BUDGET=0
export STRIP_REFERENCES=1

# OCR is conditional; normal text PDFs need not start the OCR model.
export OCR_VLM_ENABLE=1
export OCR_VLM_PREFETCH_MODE=1

# Retrieve outputs manually; do not initiate an outbound transfer from the job.
export SYNC_OUTPUT_ENABLE=0

# Explicit paths prevent accidentally selecting a different checkout's runtime.
export RUNTIME_ROOT="$PWD/.runtime"
export VENV_DIR="$PWD/.venv.cluster"
export LLAMA_BIN="$RUNTIME_ROOT/llama.cpp/build/bin/llama-server"
export MODEL_PATH="$RUNTIME_ROOT/GGUF/gemma-4-31B-it-Q4_K_M.gguf"
export OCR_VLM_MODEL_PATH="$RUNTIME_ROOT/GGUF/GLM-OCR/GLM-OCR-Q8_0.gguf"
export OCR_VLM_MMPROJ_PATH="$RUNTIME_ROOT/GGUF/GLM-OCR/mmproj-GLM-OCR-Q8_0.gguf"
```

On Nibbler the legacy shared OCR executable may be selected automatically if present. For a service deployment, explicitly select a verified compatible OCR executable using `OCR_VLM_LLAMA_BIN` after testing it; do not assume the previous installation's executable is identical. The text-only Maastricht run does not establish OCR readiness.

Run these commands in the same shell in which you submit the job. Keep existing environment overrides under review; in particular, do not point EMX2 cache/root variables at a mixed-revision cache. The default cache is run-specific. If using a previously prepared runtime outside this checkout, adjust the explicit runtime path exports to the verified locations; do not rebuild or overwrite the original working installation merely to test the fork.

The 40,960-token context worked in the historical Nibbler run, but resource availability and GPU memory must be checked on the actual deployment environment. Reducing context, changing OCR, model weights, prompt policy or source revision creates a different experimental condition. Do not silently substitute settings during evaluation.

### 5. Submit the extraction job

Choose **one** of the following commands.

**Nibbler**

```bash
test -r "$PDF" && test ! -e "$OUTPUT" &&
  sbatch --parsable --export=ALL run_cluster_cohort.sbatch \
    -p all --pdfs "$PDF" -o "$OUTPUT"
```

**Vaxtron**

```bash
test -r "$PDF" && test ! -e "$OUTPUT" &&
  sbatch --parsable --export=ALL run_vaxtron_cohort.sbatch \
    -p all --pdfs "$PDF" -o "$OUTPUT"
```

A successful submission with `--parsable` prints a Slurm job identifier (and, on some federated configurations, a cluster suffix); it does not mean extraction has completed. Retain the numeric job ID for monitoring. Here `-p all` is an extraction-program argument **after** the script name, not a Slurm partition option. Always supply explicit input and output arguments: running a batch script without them selects its bundled development example.

Slurm resource overrides, when needed and approved, belong **before** the script name. Do not change the extraction implementation merely to accommodate a different cluster allocation.

### 6. Monitor the job

Set `JOB_ID` to the actual numeric ID returned by Slurm. Monitor from the submission directory:

```bash
JOB_ID=123456  # replace with your actual job ID
squeue -j "$JOB_ID"
sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed,AllocTRES
```

With the default job name, the wrapper logs are `cohort_extract-${JOB_ID}.out` and `cohort_extract-${JOB_ID}.err`:

```bash
tail -n 80 "cohort_extract-${JOB_ID}.out"
tail -n 80 "cohort_extract-${JOB_ID}.err"
tail -n 20 "logs/runs/$JOB_ID/status.jsonl"
```

Files appear as the job advances. A pending job may have no logs yet. Job names and paths can differ when overridden. Use `sacct` for the final state after a job leaves `squeue`. An early connection-refused message during server health polling is not, on its own, a failed extraction; check subsequent readiness or timeout messages.

### 7. Review and retrieve the result

Check job completion and exit status, then inspect the candidate workbook, issue report and sidecar files as described in [Output and validation](#output-and-validation).

On your local computer, retrieve only approved files from the actual output location. Use the same cluster alias as when transferring the PDF; replace the example values with the run's real output and log paths. A unique local result directory avoids overwriting a previous run.

```bash
# Choose one alias:
SSH_ALIAS=tunnel+nibbler
# SSH_ALIAS=foyer+vaxtron
REMOTE_OUTPUT="/path/to/paper-extracting/ACTUAL_OUTPUT.xlsx"
LOCAL_DEST="$(mktemp -d "$HOME/Documents/cluster_data.XXXXXX")"
rsync -avhP -- "$SSH_ALIAS:$REMOTE_OUTPUT" "$LOCAL_DEST/"
```

Retrieve the relevant sidecars and run record separately using their exact paths if authorized. Avoid copying secrets or unrelated/private data.

Keep the original generated output and its associated run record before any curator edits.

## Prepare a new runtime

Both setup shell scripts prepare a repository-local runtime and Python environment. They fetch or reuse checksum-verified Gemma **and** GLM-OCR artifacts, check out a pinned llama.cpp revision, install the locked Python dependencies when `requirements.lock` is present and install the project in editable mode. A CUDA build is performed when `BUILD_LLAMA=1`.

Setup may replace an invalid model file, change the llama.cpp checkout or update the target virtual environment. Use a fresh checkout/runtime or an approved isolated path, never a protected evaluation environment. Confirm disk space, approved connectivity and module availability.

### Nibbler: complete Slurm setup

From the repository root on Nibbler:

```bash
sbatch --export=ALL,BUILD_LLAMA=1 setup_cluster_runtime.sbatch
```

The setup wrapper requests 1 node, 2 A40 GPUs, 4 CPUs, 32 GB host RAM and 4 hours. It does not specify a partition; use the approved Slurm default or an explicit approved partition. It attempts to load GCCcore/11.3.0, CMake/3.23.1-GCCcore-11.3.0, CUDA/12.2.0 and Python/3.10.4-GCCcore-11.3.0, then calls `setup_cluster_runtime.sh`.

The shell build script defaults `CUDA_HOME` to `/usr/local/cuda` if it is not already set. Confirm that the loaded CUDA module exposes the intended toolkit; where necessary, export the approved toolkit root as `CUDA_HOME` before submitting with `--export=ALL`. The module-load attempts in the setup wrapper are non-fatal, so a failed module load must not be treated as evidence that the build environment is correct.

Check `setup_cluster_runtime_<jobid>.out` and `setup_cluster_runtime_<jobid>.err`, and the final Slurm state. If setup is successful, verify the prepared runtime as above. If you already have a compatible built binary, `BUILD_LLAMA=0` skips the build; that does not verify that the existing binary corresponds to the requested source revision.

### Vaxtron: complete setup versus model/environment refresh

Vaxtron's `setup_vaxtron_models.sbatch` is **not** a fresh-install CUDA build. It checks for an existing executable at `.runtime/llama.cpp/build/bin/llama-server` and forces `BUILD_LLAMA=0`.

For a new runtime, follow the full build instructions in [docs/VAXTRON.md](docs/VAXTRON.md). Once the appropriate CUDA executable exists, the CPU setup/refresh job can be used:

```bash
sbatch --export=ALL setup_vaxtron_models.sbatch
```

Its script requests `cpu_r6625`, 1 node, 1 task, 4 CPUs, 16 GB host RAM and 4 hours; logs use `vaxtron_setup-<jobid>.out` and `vaxtron_setup-<jobid>.err`. Confirm that this partition is authorized for your allocation.

### Expected default runtime layout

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

`WORKDIR` is used by the setup scripts to locate potential existing model files. It is not necessarily the repository or runtime destination. For custom paths, use supported overrides consistently at both setup and execution.

## Model and metadata configuration

### Inference and artifact identity

| Component | Configured setup/default |
| --- | --- |
| Main extraction model | Gemma 4 31B Instruct; `gemma-4-31B-it-Q4_K_M.gguf` |
| Quantization | Q4_K_M |
| GGUF distribution | [ggml-org/gemma-4-31B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF) |
| Configured GGUF revision | `31311383e7f05e21e39dc69b39285be9cdeb1257` |
| Configured Gemma SHA-256 | `4f369f8fe0e1bedc5caee9abb89316887f548f80f3035398a5d222a737e699e6` |
| llama.cpp source commit | `e21cdc11a0461d8b0cbd28cc356d993bf6be7282` |
| Optional OCR | GLM-OCR Q8_0 with matching multimodal projector |
| Configured OCR revision | `65a42de1148dbed2297e922b5dbc7d9b70c36578` |
| Context (`CTX`) | Wrapper default 20,000; historical Maastricht run 40,960 |
| Parallel slots (`SLOTS`) | 1 per extraction server |
| Max generated tokens / temperature | 12,000 / 0.0 in base TOML |
| Reasoning | Disabled by default when supported by the installed server |
| Ports | Allocated automatically by default (`AUTO_PORTS=1`) |

The hashes and revisions above are the **configured expected setup values**, not proof of the files or build used by a particular historical job. Verify the actual model file hashes, executable hash/version and runtime logs for research.

The wrappers start two independent replicas of the same Gemma model, one on each allocated GPU, with a TCP load balancer for inference requests. This is not a two-GPU split of a single extraction model. The OCR path may use both GPUs for its separate model, prefetch text and stop that server before Gemma startup.

The current base `config.cohort.toml` still contains a historical NuExtract client model string, and some status events contain Qwen wording. The model loaded by the GPU servers is selected by `MODEL_PATH`; the validated run reported Gemma in the server response. Keep these legacy labels distinct from actual weight identity. Do not change the API model string or status identifiers without testing client/server and integration compatibility.

**OCR portability:** both wrappers default to the repository-local GLM-OCR model/projector. Nibbler currently prefers a historical shared OCR executable if accessible, otherwise the main `LLAMA_BIN`; Vaxtron defaults to `LLAMA_BIN`. For a self-contained deployment, explicitly set `OCR_VLM_LLAMA_BIN` to a verified OCR-compatible executable and test a document that actually needs OCR. A text-based PDF that skips OCR does not validate this path.

### Schema-aware extraction

The pipeline processes PDF text, preserves relevant post-bibliography evidence, runs task-specific prompts, applies schema and ontology constraints through the EMX2 runtime registry, reconciles and normalizes workbook records, then checks the final export.

The registry profile is `UMCGCohortsStaging`. This is a data-model profile, not a live staging database connection. Schema and ontology files are obtained from [molgenis/molgenis-emx2](https://github.com/molgenis/molgenis-emx2). The recommended development-validation revision is `1cb350abd1538e0f6d1b0bfea575ea9ad4f85cae`. Although the wrappers default to `main`, an explicitly pinned 40-character revision is required for strict import validation.

| Environment variable | Purpose |
| --- | --- |
| `COHORT_DYNAMIC_EMX2_RUNTIME=1` | Enable the schema/ontology runtime registry. |
| `COHORT_DYNAMIC_PROMPTS=0` | Retain maintained task definitions; runtime constraints still apply. |
| `COHORT_PROMPT_SCHEMA_SYNC=0` | Disable optional rewriting/synchronization of maintained prompt templates. |
| `COHORT_PROMPT_SCHEMA_SYNC_LLM=0` | Disable the LLM-assisted schema-sync rewrite path. |
| `COHORT_STRICT_EMX2_IMPORT=1` | Require the pinned registry and run strict final import-contract checks. Default is off unless explicitly enabled. |
| `EMX2_REQUIRED_PATHS_STRICT=1` | Treat missing required EMX2 inputs as a preflight failure. |

Use the authoritative registry for exact ontology values, identifier/reference structure, required fields and applicable catalogue defaults. Catalogue-derived defaults are not evidence that the paper explicitly stated the value; preserve that distinction in the issue report and scientific evaluation. Do not substitute invented facts to populate missing metadata.

## Output and validation

The primary result is the multi-sheet `.xlsx` file specified by `-o`. Available sheets depend on the source paper and data model, for example Collections, Publications, Organisations, Contacts, Subpopulations and Collection events.

The run directory defaults to `logs/runs/<Slurm-job-id>/`:

| Artifact | Purpose |
| --- | --- |
| `status.jsonl` | Execution state and progress |
| `config.runtime.toml` | Effective runtime TOML |
| `prompts.runtime.toml` | Run-specific copy of maintained prompts when used |
| `pipeline_issues.json` | Extraction, reconciliation and validation findings when produced |
| `emx2_cache/` | Run-specific EMX2 source snapshot/cache when fetched |
| `logs/` | Model and runtime logs |
| `ocr_prefetch/` | OCR text when prefetch is needed |

With dynamic runtime enabled, output sidecars can include `<output>.dynamic_emx2_registry.json`, `<output>.dynamic_prompt_constraints.json`, `<output>.dynamic_prompts.toml`, `<output>.narrative_audit.json` and `<output>.organisation_review.json`. Artifacts are created as execution proceeds; a failed run may not contain them all.

### Acceptance checklist

1. Confirm the job is completed successfully and has a zero exit status.
2. Confirm that the actual source revision, Gemma weights, configuration, prompts and EMX2 registry match the intended run.
3. Review the issue report, organisation-review report and narrative audit. Not every informational finding is an error; distinguish catalogue defaults, review warnings and blocking validation failures.
4. Verify schema compatibility, allowed labels, primary/composite keys, references, required field handling and multivalued formatting.
5. Check extracted facts against the source publication, including population scope, subgroup counts, timepoints, dates, funding and organisation roles.
6. Import the reviewed candidate into an approved staging environment, not directly into production. Preserve the original output before human corrections.

Strict-validation failures can leave a candidate workbook and diagnostics on disk while returning a nonzero exit status. **A file's existence is not import approval.** Do not suppress a failed check or submit the candidate automatically. Technical validity also does not establish factual extraction accuracy.

## Additional run options

Keep the same explicit run profile and select the appropriate cluster batch script first:

```bash
# Choose one:
BATCH_SCRIPT=run_cluster_cohort.sbatch
# BATCH_SCRIPT=run_vaxtron_cohort.sbatch

# Multiple explicitly selected papers (use an authorized input for each).
sbatch --export=ALL "$BATCH_SCRIPT" -p all \
  --pdfs /path/to/first.pdf /path/to/second.pdf \
  --paper-names first second -o multi_cohort.xlsx

# Selected passes for development/debugging; not a full metadata export.
sbatch --export=ALL "$BATCH_SCRIPT" -p A C E \
  --pdfs "$PDF" -o partial_cohort.xlsx
```

Ensure each output filename is unused before submission. For independently evaluated papers, prefer one run and original workbook per paper.

| Option | Meaning |
| --- | --- |
| `--ocr` | Force OCR prefetch for selected PDFs. |
| `--ocr-force-use` | Force prefetch and prefer the OCR text. |
| `--ocr-dump` | Write text comparison artifacts for inspection. |
| `OCR_VLM_ENABLE=0` | Disable OCR; only use for an intentionally separate text-only run. |
| `VENV_DIR`, `RUNTIME_ROOT`, `LLAMA_BIN`, `MODEL_PATH` | Explicitly select verified runtime paths. |
| `OCR_VLM_LLAMA_BIN`, `OCR_VLM_MODEL_PATH`, `OCR_VLM_MMPROJ_PATH` | Select a verified OCR runtime. |
| `LOCAL_RSYNC_DEST`, `LOCAL_RSYNC_HOST`, `SYNC_OUTPUT_ENABLE`, `SYNC_REQUIRED` | Optional transfer controls; enable only with approved connectivity and destination. |

Use OCR flags after the batch-script name. Do not change the model, OCR policy, context or schema revision silently when comparing evaluation runs.

For debugging only, inside an approved GPU compute allocation with the appropriate modules, the corresponding shell wrapper can be called directly: `bash src/run_cluster_cohort.sh -p all --pdfs "$PDF" -o "$OUTPUT"` or `bash src/run_vaxtron_cohort.sh -p all --pdfs "$PDF" -o "$OUTPUT"`.

## Testing and reproducibility

The cumulative development checkpoint passed 181 CPU regression tests. This is software regression evidence, not an independent measure of extraction accuracy.

In a compatible, separately prepared Python test environment with project and test dependencies installed:

```bash
python -B -m pytest tests -q --tb=short -p no:cacheprovider
```

Use a dedicated test environment rather than modifying the validated inference environment to install development packages. The project declares a `dev` optional dependency group in `pyproject.toml`. Check the lock and installed package versions before choosing the local test installation.

For each research run, preserve in approved storage:

- exact source commit, clean/modified state, input-document identity and SHA-256;
- actual model-artifact and executable SHA-256 hashes, source revisions, inference engine build and GPU/software environment;
- effective model settings, runtime TOML, prompt configuration, registry, ontology snapshot and revision;
- job ID, exit state, timings, logs, original workbook and diagnostics;
- independent human reference annotations and curator changes, separately from the generated output.

For example, on the cluster with the default runtime:

```bash
git rev-parse HEAD
git status --short
git -C .runtime/llama.cpp rev-parse HEAD
sha256sum "$MODEL_PATH" "$LLAMA_BIN" "$OCR_VLM_MODEL_PATH" "$OCR_VLM_MMPROJ_PATH"
sha256sum "$PDF" "$OUTPUT"
"$VENV_DIR/bin/python" -m pip freeze
```

Record hashes of the actual selected artifacts; do not infer them from filenames or configured expected hashes. A current source checkout does not prove which historical binary was built.

The independent corpus, reference annotation rules, analysis protocol and final experimental release will be fixed before independent evaluation. Keep development/pilot papers separate from the primary evaluation corpus. The Maastricht development result and 181 software tests are not independent scientific estimates of extraction accuracy.

Before the evaluation, also record the actual hardware and software environment (e.g. GPU model and driver reported by `nvidia-smi` inside an authorized allocation), model server settings, selected OCR path, and the hashes of the resolved registry and runtime prompt artifacts. Record failed jobs and reruns with their original identifiers and reasons; do not silently omit them. Keep untouched model outputs, reference annotations, reviewer corrections and time measurements separate. If the schema, code, model, prompts, OCR policy or context changes, document and version the new experimental condition rather than mixing it into a frozen evaluation. Publication materials should identify the immutable release commit and actual model/ontology artifacts and report limitations of the evaluation. The evaluation harness and release manifest are planned separately; they are not claimed to be implemented by the current checkout.

## EMX2 integration

This repository provides the extraction pipeline and candidate-workbook export. The automated catalogue PDF submission, HPC scheduling and result-return service is a separate integration task; it is not implemented or validated end to end by this README.

An integration client should pin the approved source revision and model/schema profile, submit the cluster-specific wrapper with explicit input and output, record the returned job ID, monitor completion and preserve the original workbook plus diagnostics. Assign a unique request identifier and output path for each submission; link it to the Slurm job ID, input identity, and provenance. Do not create real jobs on a login node or launch duplicate jobs on a temporary polling error. Test the integration against an authorized staging instance with explicit success/failure states before automating any import. Failures must not be interpreted as importable results. Any conversion to per-table CSV must preserve the EMX2 relational and multivalue semantics, and must be validated against the staging importer before automated use.

Use authorized service identities, transfer paths and job isolation. Do not open inference endpoints to the public or assume the current wrappers provide an authenticated service: the Nibbler load balancer currently binds to all interfaces on its compute node, whereas Vaxtron binds to loopback. Restrict access under institutional infrastructure policy; review network isolation and endpoint hardening before deploying an automated service. Gemma and OCR servers bind to loopback in the inspected wrappers. Only staging review and explicit approval should precede production publication.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Job remains pending | Inspect `squeue` and `scontrol show job`; wait for the requested resources. Do not submit duplicates. |
| Missing server or model file | Check the selected runtime paths; prepare/verify the cluster-specific runtime. |
| Module or CUDA build failure | Confirm cluster module availability, GPU architecture and approved toolkit; do not use a binary copied from another cluster without validation. |
| GPU out of memory or health timeout | Inspect the actual GPU logs, allocation and context configuration; record any changed experimental condition. |
| OCR error | Confirm the model, projector, executable and support for OCR. Do not silently disable OCR for a weak PDF. |
| EMX2 source fetch failure | Check authorized access and the exact pinned revision/cache. Do not substitute an unpinned `main` snapshot. |
| Validation failure | Preserve the candidate and issue report, resolve issues in a controlled development step, rerun and revalidate. |
| Wrong model name in logs | Compare the launched `MODEL_PATH`, server-reported identity and verified weight hash, not the legacy client alias/status wording. |
| Transfer failure | Check authorized access and retrieve the candidate from its actual output path after validation. |

Cluster temporary directories may be unbacked; follow institutional retention and backup guidance. Never commit model weights, virtual environments, credentials, private PDFs, private logs, evaluation outputs or other restricted artifacts. Review permissions before distributing any existing tracked example data.

## Repository structure

| Path | Role |
| --- | --- |
| `src/main_cohort.py` | Main extraction orchestration and workbook export |
| `src/extract_pipeline.py`, `src/llm_client.py` | PDF processing and LLM interaction |
| `src/emx2_dynamic_runtime.py`, `src/cohort_dynamic_prompts.py` | Registry and dynamic constraints |
| `src/cohort_runtime_utils.py`, `src/cohort_narrative_policy.py` | Shared runtime and narrative policies |
| `src/fix_molgenis_staging_types_dynamic.py` | Dynamic EMX2 workbook normalization |
| `config.cohort.toml`, `prompts/prompts_cohort.toml` | Base settings and maintained prompts |
| `prompts/archive/` | Historical prompt configurations |
| `schemas/` | Schema-related documentation |
| `tests/` | Regression tests |
| `pyproject.toml`, `requirements.lock` | Package and dependency configuration |
| [docs/VAXTRON.md](docs/VAXTRON.md) | Vaxtron-specific runtime and execution instructions |

### Implementation references

For operational questions, consult the source of the selected commit rather than copying parameters from an older README:

- Nibbler: [batch launcher](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/run_cluster_cohort.sbatch), [setup wrapper](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/setup_cluster_runtime.sbatch), [setup script](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/setup_cluster_runtime.sh) and [runtime wrapper](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/src/run_cluster_cohort.sh).
- Vaxtron: [batch launcher](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/run_vaxtron_cohort.sbatch), [setup script](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/setup_vaxtron_runtime.sh), [model refresh wrapper](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/setup_vaxtron_models.sbatch) and [runtime wrapper](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/src/run_vaxtron_cohort.sh).
- Extraction and validation: [main program](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/src/main_cohort.py), [base configuration](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/config.cohort.toml) and [EMX2 runtime](https://github.com/sudeboler/paper-extracting/blob/73072980808694c7d831d98ca5661159ff388b3b/src/emx2_dynamic_runtime.py).

See [LICENSE.txt](LICENSE.txt) for the repository's license. See [llama.cpp](https://github.com/ggml-org/llama.cpp), the [Gemma GGUF distribution](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF), the [GLM-OCR GGUF distribution](https://huggingface.co/ggml-org/GLM-OCR-GGUF) and [MOLGENIS EMX2](https://github.com/molgenis/molgenis-emx2) for the upstream components and their respective terms.
