# CADDForge Core

Core **0.27.0**. Toolbox bundle **0.30.0** pins Core **0.27.0**.

CADDForge Core provides the **shared abstractions, config models, and CLI** that all CADDForge
plugin tools build on. It is intentionally lightweight and backend-agnostic so that tool-specific
packages (e.g., `cadd_qm`, `cadd_md`, `cadd_fep`, `cadd_descriptors`) can focus on scientific logic
while still benefiting from standardized execution, logging, and results handling.

This repo is designed to be **open-source friendly**: a clean API surface, simple configuration,
and a CLI that is discoverable and reproducible.

---

## Table of Contents
- [Key Features](#key-features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Python API](#python-api)
- [Pipelines](#pipelines)
- [Core Concepts](#core-concepts)
- [Configuration](#configuration)
- [CLI Reference](#cli-reference)
- [Job Layout & Registry](#job-layout--registry)
- [Backends](#backends)
- [Plugin Architecture](#plugin-architecture)
- [Development & Testing](#development--testing)
- [License](#license)

---

## Key Features
- **Stable core abstractions**: `Dataset`, `MoleculeSet`, `Workflow`, `Job`, `Backend`, `Result`.
- **Config validation** via Pydantic models, with YAML/JSON support.
- **Backend-agnostic execution** (local + Slurm built in).
- **Standardized run directories**, metadata, and result serialization.
- **Plugin discovery** through Python entry points or dev overrides.
- **CLI-first UX** with `run`, `show-config`, `status`, `logs`, and more.

---

## Installation

Requirements: **Python 3.10+**

Install only core infrastructure and the CLI:

```bash
python -m pip install caddforge-core
```

`pip install caddforge` installs the complete public toolbox through a metadata-only
bundle, including GUI and user-facing extras. Individual plugins install core automatically.
The core distribution remains independent of scientific plugins; Python imports and the
`caddforge` command retain their names.

For an existing environment using the former `caddforge` core distribution, prefer a fresh
environment. For in-place migration, uninstall `caddforge` first, then install `caddforge-core`
and upgrade all retained plugins to their migrated releases (or install the complete bundle).
The old and renamed core distributions own the same Python files and must not coexist.
If both were already installed, uninstall the old distribution and force-reinstall core.

Runtime version queries now use `importlib.metadata.version("caddforge-core")`.
`version("caddforge")` reports the optional bundle version. Configuration formats,
plugin entry-point groups, job registries, and historical results remain compatible.

From source (editable):
```bash
cd caddforge-core
python -m pip install -e .
```

If you are using multiple tool plugins, install them in the same environment so the CLI can
discover their entry points.

---

## Quick Start

List installed tools:
```bash
caddforge list-tools
```

Show a tool's default config template:
```bash
caddforge show-config descriptors ani-psa
```

Run a tool from config:
```bash
caddforge run descriptors ani-psa --config path/to/config.yaml
```

Check status and logs:
```bash
caddforge status <job-id>
caddforge logs <job-id>
caddforge logs <job-id> --follow
```

---

## Python API

Use `submit_workflow` when Python code should follow the same backend selection,
run-directory, metadata, and registry path as the CLI:

```python
from caddforge.core.execution import load_result_for_job, submit_workflow
from caddforge.plugins import get_tool

spec = get_tool("descriptors", "ani-psa")
cfg = spec.config_cls.from_yaml("ani_psa.yaml")
workflow = spec.workflow_cls(cfg)

job = submit_workflow(workflow, cfg, backend_name=cfg.backend)
result = load_result_for_job(job)
if result is not None:
    print(result.status.value, result.metrics)
```

Calling `workflow.prepare_job()` followed by `workflow.run(job)` is still useful for
tests or custom inline execution, but it does not submit to a backend. Backend
submission is handled by `submit_workflow`, `submit_prepared_workflow_job`, or a
`Backend` instance such as `LocalBackend` / `SlurmBackend`.

---

## Pipelines

Pipelines chain multiple CADDForge workflows through file-based artifact references. This keeps
large data on disk, works with local and Slurm backends, and lets downstream stages receive paths
produced by upstream stages.

Create a pipeline YAML file, for example `pipeline.yaml`:
```yaml
version: 1
name: docking-screen

defaults:
  backend: local
  registry_path: runs/job_registry.sqlite
  job_name: unidock-screen-test

stages:
  - id: unidock_screen
    tool: docking/unidock
    config: unidock.yaml
    scatter:
      by: ligand_multisdf_path
      chunk_size: 50000
    outputs:
      scores: best_scores_csv
      poses: poses_dir

  - id: top_score_filter
    type: filter.tabular
    inputs:
      table: unidock_screen.scores
    config:
      sort_by: best_score
      ascending: true
      top_n: 1000
      output_name: filtered_scores.csv

  - id: retain_unidock_poses
    type: filter.molecules
    inputs:
      molecules: unidock_screen.poses
      ids: top_score_filter.filtered_table
    config:
      id_column: ligand

  - id: gnina_rescore
    tool: docking/gnina
    config: gnina.yaml
    inputs:
      ligand_paths: retain_unidock_poses.molecules
    outputs:
      scores: best_scores_csv
      poses: poses_dir
```

Run it:
```bash
caddforge pipeline run --config pipeline.yaml
```

Inspect the pipeline and its artifacts:
```bash
caddforge pipeline status <pipeline-id>
caddforge pipeline show-artifacts <pipeline-id>
```

Important details:
- `tool` uses the same `section/name` pair shown by `caddforge list-tools`.
- `config` can be an inline mapping or a YAML/JSON config file for that tool.
- `defaults.job_name` names the parent pipeline job. If omitted, CADDForge generates one with
  the same pet-name helper used by normal workflow configs.
- `outputs` maps pipeline artifact names to keys in the workflow `Result.paths`, such as
  `best_scores_csv` or `poses_dir`.
- Tool plugins can also declare default output ports. Optional ports are skipped when the workflow
  did not produce that result path, and manifest-backed ports can expose a CSV path column as a
  multi-path artifact for scatter.
- `inputs` maps downstream config fields to upstream artifacts using `stage_id.artifact_name`.
- `scatter` splits a large file input into shard jobs. Supported split strategies are `sdf`,
  `csv`, `tsv`, `lines`, or `auto`.
- Tool plugins may declare a `SplitContract` for structured collection fields. The contract selects
  the path member to split, preserves the other entry fields in every shard, and declares how shard
  outputs are reduced.
- `scatter` can also fan out a multi-path artifact, such as `poses.extract.poses`. If the target
  config field is a single `Path`, each path becomes one shard job. If it is `list[Path]`, paths are
  chunked according to `chunk_size` or `chunks`.
- When a scattered stage receives additional path-collection inputs with the same number of paths as
  the scatter input, those paths are bound by row order for each shard. This supports paired files
  selected from the same provenance table, such as ABFE `ligand_sdf` and matching `protein_pdb`
  inputs. If the paired config field is typed as `list[Path]`, each shard receives a one-item list
  containing the matching path, for example plain MD `molecule_sdf_paths`.
- In the current implementation, scatter shards are submitted as separate child jobs and reduced
  before downstream stages run.
- Pipeline tool stages support transparent `.csv.gz`, `.tsv.gz`, and `.sdf.gz` boundaries. Plugins
  declare gzip-capable inputs with `InputPort.config_field` and gzip-capable outputs by setting
  `OutputPort(..., config_field="output_path")`. Core stream-decompresses declared inputs only when
  the tool starts, lets the tool write a plain staging output, and atomically creates the requested
  gzip result. On single-node Slurm jobs, plain inputs live under `$SLURM_TMPDIR`; local jobs use
  job-scoped system temporary storage. Multi-node jobs use a private shared staging directory because
  one node's local scratch is not visible to the other nodes.
  This explicit contract prevents existing outputs, unrelated archives such as Conda `.tar.gz`
  packs, and same-named files from being misclassified.
- Original compressed paths remain in saved configs and results; runtime materializations are
  reused within a job and removed after it finishes. If local scratch fills, the job fails clearly
  instead of silently expanding the input on shared storage. Plugins mark native compressed inputs
  with `InputCompressionPolicy.NATIVE`; the Glide `.sdfgz` convention remains separate and unchanged.
- Plugin contracts may select nested paths with dotted collection syntax, for example
  `InputPort("inputs", ArtifactKind.FILE, "input_files", runtime_selector="input_files[].path")`.
  `config_field` remains the pipeline binding target, while `runtime_selector` only identifies paths
  to stage. The default compression policy is transparent gzip for backward compatibility. Use
  `compression=InputCompressionPolicy.NATIVE` when a tool consumes the gzip stream itself or when
  `.gz` is part of its native file format.
- Scattering a gzip source with `chunk_size` reads the data in one streaming pass and writes gzip
  shards on shared storage. Each shard job expands only its own shard in runtime scratch. Using
  `chunks` still requires a count pass to determine balanced shard sizes. Scattered stages may
  provide one unique gzip output path per shard; one shared output path is rejected because
  concurrent shard writes would corrupt it.
- When scatter fans out a multi-path artifact, CADDForge writes a `scatter_manifest.csv` for the
  scattered stage. This preserves row-level provenance such as `ligand`, `pose_id`, and `pose_file`
  so later stages can collect per-shard results and join them back to the input pose.
- When a retained artifact contains multiple paths and the downstream config field is typed as
  `list[Path]`, CADDForge passes the path list. This is how `retain_unidock_poses.molecules` is
  routed into Gnina's `ligand_paths`.
- The example above sorts UniDock's `best_scores_csv`, which currently contains `ligand`,
  `pose_file`, and `best_score`. If you want ligand efficiency, add or join a descriptor column such
  as `heavy_atom_count` upstream, then use `derive: {ligand_efficiency: best_score / heavy_atom_count}`.

### Built-in filter stages

Built-in stages use `type:` instead of `tool:`. They have fixed output artifact names, so those
names do not need to be listed in an `outputs:` block. You reference them downstream as
`stage_id.output_name`.

#### `filter.tabular`

Filters, ranks, and rewrites delimited tabular files. CSV and TSV inputs are supported.

Required source (choose exactly one):

- `table`: a tabular artifact from an upstream stage, for example `unidock_screen.scores`.
- `input_path`: a file path in `config`, for a source stage that reads a raw table directly. A
  relative path is resolved against the pipeline specification directory.

Optional inputs:

- `ids`: a tabular artifact containing identifiers to retain before filtering and ranking. By
  default, `filter.tabular` matches the `ligand` column in both tables.

Output artifacts:

- `filtered_table`: the filtered CSV or TSV file. Downstream reference:
  `top_score_filter.filtered_table`.

Config keys:

- `input_path`: optional raw CSV or TSV input. This cannot be used together with the `table` input.
- `input_delimiter`: optional one-character delimiter override. Otherwise, `.csv` uses a comma,
  `.tsv` and `.tab` use a tab, and other extensions are detected from the file contents.
- `derive`: optional mapping of new column names to restricted arithmetic/comparison expressions.
- `filters`: optional list of column filters. Supported operators are `==`, `!=`, `<`, `<=`, `>`,
  `>=`, `in`, and `not in`.
- `where`: optional restricted boolean expression evaluated per row.
- `sort_by`: optional column used for sorting.
- `ascending`: sort direction. Set to `true` for ascending order or `false` for descending order.
- `top_n`: optional number of rows to retain after filtering/sorting.
- `group_by`: optional column used with `top_n_per_group`.
- `top_n_per_group`: optional number of rows to retain per group after filtering/sorting.
- `columns`: optional output column order/subset.
- `id_column`: column in `table` used with the optional `ids` input. Defaults to `ligand`.
- `ids_column`: column in `ids` used with the optional `ids` input. Defaults to `id_column`.
- `output_name`: output filename under the stage results directory; defaults to
  `filtered_scores.csv`. A `.tsv` or `.tab` extension selects tab-separated output; other
  extensions default to comma-separated output.
- `output_delimiter`: optional one-character output delimiter override.

Example using an upstream artifact:

```yaml
- id: top_score_filter
  type: filter.tabular
  inputs:
    table: unidock_screen.scores
  config:
    sort_by: best_score
    ascending: true
    top_n: 1000
```

Example using a raw TSV source next to the pipeline specification:

```yaml
- id: reinvent_prefilter
  type: filter.tabular
  config:
    input_path: reinvent_export.tsv
    output_name: filtered_reinvent.tsv
    filters:
      - column: Score
        op: ">="
        value: 0.75
```

The output is referenced as:

```yaml
top_score_filter.filtered_table
```

#### `poses.extract`

Splits docking pose artifacts into one normalized SDF file per pose and writes a pose manifest.
Use this when a docking tool produces multiple poses per ligand and downstream stages should
receive individual pose files.

Required inputs:
- `poses`: a pose artifact, for example `unidock_screen.poses`.

Optional inputs:
- `table`: a CSV artifact with score/metadata rows, for example `unidock_screen.scores`.

Output artifacts:
- `manifest`: a CSV pose manifest. Downstream reference: `extract_poses.manifest`.
- `poses`: a multi-path artifact containing the extracted single-pose SDF files. Downstream
  reference: `extract_poses.poses`.

Manifest columns:
- `ligand`: ligand identifier.
- `pose_id`: stable pose identifier generated from ligand and rank.
- `pose_rank`: rank/order among poses for that ligand.
- `pose_file`: extracted single-pose SDF path.
- `source_pose_file`: original SDF/SDFGZ file.
- `source_record_index`: record index inside the original file.
- Any matching columns from the optional `table`, plus an optional SDF property selected with
  `score_column`.

Config keys:
- `ligand_column`: ligand column in the optional table. Defaults to `ligand`.
- `path_column`: pose path column in the optional table. If omitted, CADDForge auto-detects common
  path columns such as `pose_file`.
- `score_column`: optional SDF property to copy into the manifest when it is not already present
  in the table.
- `sort_by`: optional manifest column used for sorting.
- `ascending`: sort direction. Set to `true` for ascending order or `false` for descending order.
- `top_n_per_ligand`: optional number of poses to retain per ligand after sorting.
- `output_name`: manifest filename; defaults to `pose_manifest.csv`.

Example: extract the best three poses per ligand, then fan them out one pose per downstream job:
```yaml
- id: extract_unidock_poses
  type: poses.extract
  inputs:
    poses: unidock_screen.poses
    table: unidock_screen.scores
  config:
    ligand_column: ligand
    score_column: dock_score
    sort_by: dock_score
    ascending: true
    top_n_per_ligand: 3

- id: downstream_per_pose
  tool: my-section/my-tool
  config: downstream.yaml
  inputs:
    ligand_path: extract_unidock_poses.poses
  scatter:
    by: ligand_path
    chunk_size: 1
```

#### `molecules.hydrogenate`

Adds missing explicit hydrogens to retained molecules or poses. This is useful after docking tools
that remove non-polar hydrogens and before downstream tools that expect complete ligand structures.
Place this stage after filtering and pose extraction so only retained poses are repaired.

Required inputs:
- `molecules`: molecule/pose artifact. This can be a single SDF/SDFGZ, multi-record SDF/SDFGZ,
  directory, or multi-path artifact such as `extract_gnina_poses.poses`.

Optional inputs:
- `templates`: fully protonated template molecules used to preserve protonation/formal charges and
  bond orders.
- `table`: CSV/manifest used to find template paths or merge metadata.

Output artifacts:
- `molecules`: repaired single-record SDF path collection.
- `manifest`: CSV with input/output paths, hydrogen counts, template status, and messages.

Config keys:
- `ligand_column`: ligand identifier column. Defaults to `ligand`.
- `pose_id_column`: pose identifier column. Defaults to `pose_id`.
- `template_path_column`: template path column. Defaults to `auto`, which detects columns such as
  `template_file`, `original_ligand_file`, `source_molecule_file`, `ligand_file`, or
  `molecule_file`.
- `on_template_failure`: `warn`, `fail`, or `ignore`. Defaults to `warn`.
- `on_failure`: `fail` or `warn`. Defaults to `fail`.
- `add_coords`: generate coordinates for added hydrogens. Defaults to `true`.
- `output_name`: manifest filename; defaults to `hydrogenated_manifest.csv`.

Template behavior:
- If a template path column is available, CADDForge loads only those template files for the retained
  poses.
- If no template path column is available but a `templates` artifact is provided, CADDForge indexes
  templates by SDF title and ligand ID. This is convenient for small retained sets, but explicit
  template paths are preferred for very large libraries.
- If no matching template is found and `on_template_failure: warn`, CADDForge falls back to direct
  RDKit hydrogen addition and records that fallback in the manifest.

Example:
```yaml
- id: repair_gnina_pose_hydrogens
  type: molecules.hydrogenate
  inputs:
    molecules: extract_gnina_poses.poses
    templates: retain_unidock_poses.molecules
  config:
    ligand_column: ligand
    on_template_failure: warn
    on_failure: fail

- id: openbpmd
  tool: md/openbpmd
  config: openbpmd.yaml
  inputs:
    ligand_path: repair_gnina_pose_hydrogens.molecules
  scatter:
    by: ligand_path
    chunk_size: 1
```

#### `results.collect`

Collects JSON result files from a scattered stage into one CSV table and joins each result back to
the scattered input provenance. Use this after per-pose tools such as OpenBPMD when you need to
rank or filter poses by a result metric.

Required inputs:
- `results`: a result artifact from a scattered tool stage, for example `openbpmd.results`.

Optional inputs:
- `table`: provenance CSV. If omitted, CADDForge uses the scattered stage's automatically generated
  `scatter_manifest.csv`.

Output artifacts:
- `table`: collected CSV table. Downstream reference: `collect_openbpmd.table`.

Config keys:
- `metrics`: mapping of output CSV column names to JSON paths inside each result record. For a
  standard CADDForge `Result`, use paths such as `metrics.comp_score`.
- `output_name`: output filename; defaults to `collected_results.csv`.

Behavior:
- Rows are matched to scattered inputs by shard order. For path-collection scatter, the automatic
  provenance includes pose metadata from upstream manifests, commonly `ligand`, `pose_id`,
  `pose_rank`, and `pose_file`.
- If a tool writes both a human-readable `results.json` and a canonical `result_record.json` in the
  same results directory, CADDForge reads the canonical record for metric extraction.

Example: keep the most stable OpenBPMD pose per ligand, where lower `comp_score` is better:
```yaml
- id: openbpmd
  tool: md/openbpmd
  config: openbpmd.yaml
  inputs:
    ligand_path: repair_gnina_pose_hydrogens.molecules
  scatter:
    by: ligand_path
    chunk_size: 1
  outputs:
    results: results_json

- id: collect_openbpmd
  type: results.collect
  inputs:
    results: openbpmd.results
  config:
    metrics:
      comp_score: metrics.comp_score

- id: most_stable_pose_per_ligand
  type: filter.tabular
  inputs:
    table: collect_openbpmd.table
  config:
    sort_by: comp_score
    ascending: true
    group_by: ligand
    top_n_per_group: 1
    output_name: most_stable_openbpmd_poses.csv

- id: retain_stable_openbpmd_poses
  type: filter.molecules
  inputs:
    molecules: repair_gnina_pose_hydrogens.molecules
    ids: most_stable_pose_per_ligand.filtered_table
  config:
    id_column: pose_id
    path_column: output_file
```

#### `filter.molecules`

Retains molecule or pose files whose identifiers occur in a filtered table.

Required inputs:
- `molecules`: a molecule/pose artifact. This can be a file, a directory, or a multi-path artifact.
- `ids`: a CSV artifact containing identifiers to retain, usually from `filter.tabular`.

Output artifacts:
- `molecules`: the retained molecule/pose artifact. Downstream reference:
  `retain_unidock_poses.molecules`.

Config keys:
- `id_column`: column in the `ids` table containing identifiers. Defaults to `ligand_id`.
- `path_column`: optional column containing exact molecule/pose file paths. If omitted,
  CADDForge auto-detects common columns such as `pose_file`, `molecule_file`, `ligand_file`,
  `path`, or `file`.
- `output_name`: output filename for SDF filtering; defaults to `filtered_molecules.sdf`.

Behavior:
- If a path column is present, CADDForge uses those exact files first. For SDF files, it filters
  records inside the files and writes a filtered SDF. This is the preferred mode for sharded
  docking outputs where each shard has its own pose directory.
- If no path column is available and `molecules` points to a directory, files are retained when an
  identifier occurs in the file stem. The output artifact contains the retained file paths.
- If `molecules` points to an SDF-like file, records are retained when an identifier occurs in the
  record text. The output artifact is a filtered SDF file.
- If the downstream config field is typed as `list[Path]`, CADDForge passes retained paths as a
  Python list. Gnina uses this through `ligand_paths`.
- Otherwise, CADDForge passes the artifact's primary path.

Example:
```yaml
- id: retain_unidock_poses
  type: filter.molecules
  inputs:
    molecules: unidock_screen.poses
    ids: top_score_filter.filtered_table
  config:
    id_column: ligand

- id: gnina_rescore
  tool: docking/gnina
  config: gnina.yaml
  inputs:
    ligand_paths: retain_unidock_poses.molecules
```

Here, `retain_unidock_poses.molecules` exists because `filter.molecules` always emits an artifact
named `molecules`.

To add a downstream workflow, append another stage. The input key must be a real config field on
that tool, or an input port declared by the plugin:
```yaml
  - id: downstream_analysis
    tool: my-section/my-downstream-tool
    config: downstream.yaml
    inputs:
      score_table_path: top_score_filter.filtered_table
    outputs:
      report: results_json
```

For Slurm, set the pipeline default backend and normal Slurm options:
```yaml
defaults:
  backend: slurm
  registry_path: runs/job_registry.sqlite
```

Then pass optional CLI overrides as needed:
```bash
caddforge pipeline run --config pipeline.yaml \
  --slurm-partition short \
  --slurm-time 02:00:00 \
  --sbatch-option=--gres=gpu:1
```

Pipeline runs create a parent pipeline job under `runs/YYYY-MM-DD/<pipeline-id>/`. Child stage jobs,
shards, reduced outputs, and `artifact_manifest.json` are stored under that parent run directory.

### Pipeline Python API

The same pipeline engine can be used directly from Python. Build a `PipelineSpec`, then pass it to
`PipelineExecutor`:
```python
from pathlib import Path

from caddforge.pipeline import PipelineExecutor, PipelineSpec

spec = PipelineSpec.model_validate(
    {
        "version": 1,
        "name": "docking-screen",
        "defaults": {
            "backend": "local",
            "registry_path": Path("runs/job_registry.sqlite"),
            "job_name": "unidock-screen-test",
        },
        "stages": [
            {
                "id": "unidock_screen",
                "tool": "docking/unidock",
                "config": "unidock.yaml",
                "scatter": {
                    "by": "ligand_multisdf_path",
                    "chunk_size": 50000,
                },
                "outputs": {
                    "scores": "best_scores_csv",
                    "poses": "poses_dir",
                },
            },
            {
                "id": "top_score_filter",
                "type": "filter.tabular",
                "inputs": {
                    "table": "unidock_screen.scores",
                },
                "config": {
                    "sort_by": "best_score",
                    "ascending": True,
                    "top_n": 1000,
                    "output_name": "filtered_scores.csv",
                },
            },
            {
                "id": "retain_unidock_poses",
                "type": "filter.molecules",
                "inputs": {
                    "molecules": "unidock_screen.poses",
                    "ids": "top_score_filter.filtered_table",
                },
                "config": {
                    "id_column": "ligand",
                },
            },
            {
                "id": "gnina_rescore",
                "tool": "docking/gnina",
                "config": "gnina.yaml",
                "inputs": {
                    "ligand_paths": "retain_unidock_poses.molecules",
                },
                "outputs": {
                    "scores": "best_scores_csv",
                    "poses": "poses_dir",
                },
            },
        ],
    }
)

result = PipelineExecutor(spec).run()

print(result.pipeline_job.id)
print(result.pipeline_job.run_directory)
print(result.artifacts["top_score_filter.filtered_table"].primary_path())
```

If you already have a YAML/JSON pipeline file, use `run_pipeline`:
```python
from caddforge.pipeline import run_pipeline

result = run_pipeline("pipeline.yaml")
print(result.pipeline_job.status.value)
```

---

## Core Concepts

### Dataset & MoleculeSet
- `Dataset` represents a reproducible, labeled collection of data (molecules + labels).
- `MoleculeSet` represents an immutable set of molecules.

### Workflow
A `Workflow` orchestrates a protocol. It is backend-agnostic and delegates execution to a
`Backend`.

### Job
A `Job` is the canonical record of a workflow execution. It captures:
- identity (`job_id`), timestamps, and status
- run directory and metadata
- backend used

### Backend
A `Backend` executes workflows. Core provides:
- `LocalBackend` (in-process execution)
- `SlurmBackend` (cluster submission via `sbatch`)

### Result
A `Result` is a standardized, serializable outcome (status, metrics, paths, extra payloads).

### Scratch synchronization
`LogSync` periodically mirrors live log files from node-local scratch without allowing transient
copy failures to interrupt a workflow. `ArtifactSyncQueue` asynchronously publishes completed,
immutable files through atomic replacement, retries unresolved copies on a fixed interval, and
verifies SHA-256 before publication. Queue data files first, then use `depends_on` destination
paths to publish a manifest only after its referenced data is verified. For changing manifests,
use `enqueue_snapshot(source, destination, snapshot_directory=...)`: the queue owns immutable
local snapshots and removes acknowledged or superseded copies after in-flight transfers finish.
Unresolved snapshots remain available for recovery. Explicit `replace_pending=True` registrations
are also supported; never mutate queued sources. Dependencies are validated for cycles and copies
are identified by registration generation. An optional `on_published(ArtifactCopy)` callback runs
in the sync worker after each verified atomic publication, before removing its source snapshot.
Use idempotent callbacks for tool retention policies, checking the exact published journal and
preserving any newer producer files. Callback failures are logged and do not undo publication.
`report` provides current queue state without stopping retries;
`finalize()` returns any files still pending after its final copy pass. A workflow must check
that report and the final log-sync report before reporting success, retain recoverable scratch
on unresolved failures, and persist a local recovery record. These helpers handle copy errors;
they cannot bound a hung filesystem call or preserve scratch against node loss or site cleanup.
Use the public `filesystem.copy_verified` helper for verified stage-in. On allocated workers,
`RuntimeContext.retain_scratch(reason)` requests preservation and
`request_scratch_cleanup()` declares tool publication complete. The shared worker releases the
retention marker only after its own result/metadata publication succeeds. Both Python and shell
Slurm launchers respect this marker.

---

## Configuration

All tools use Pydantic config models derived from `BaseConfig`. Configs can be loaded from YAML
or JSON and are validated on load.

Example YAML (tool-specific fields omitted):
```yaml
backend: local
run_directory: null
registry_path: runs/job_registry.sqlite
```

Base config also supports Slurm execution:
```yaml
backend: slurm
slurm_partition: short
slurm_time: 01:00:00
slurm_account: my-account
sbatch_options:
  - --gres=gpu:1
slurm_nodes: 1
slurm_ntasks: 1
slurm_cpus_per_task: 1
```

---

## CLI Reference

Open the documentation shipped by the optional `caddforge-docs` package:

```bash
python -m pip install caddforge-docs
caddforge docs
caddforge docs --host 0.0.0.0 --port 8001 --no-browser
```

This command appears only when the docs package is installed. It opens a browser and serves
until Ctrl+C, using `127.0.0.1` and an automatically assigned port by default. `--host` supports
hostnames, IPv4, and IPv6; `--no-browser` suppresses automatic opening. Documentation rendering
tools are needed only to build the docs package.

List tools grouped by section:
```bash
caddforge list-tools
```

Show config template:
```bash
caddforge show-config <section> <tool>
```

Run a workflow:
```bash
caddforge run <section> <tool> --config path/to/config.yaml
```

Backend test:
```bash
caddforge backend-check --backend slurm --slurm-partition short
```

Status, logs, and job listing:
```bash
caddforge status <job-id>
caddforge logs <job-id>
caddforge logs <job-id> --follow
caddforge list-jobs --status running --status pending
```

For an execution graph, the parent job ID is the monitoring entry point: both print and follow
mode combine the parent's and all declared children's stdout/stderr, labelled by stage and stream.
The CLI reads existing graph metadata; no additional Slurm allocation is needed for monitoring.
Follow mode prints newly synchronized content until the parent reaches a terminal state.
Transient log-file or job-registry read failures are reported and retried, which is useful when run
directories reside on an intermittently available shared filesystem. Event IDs are scoped to each
source and execution attempt, and partial lines are retained across snapshot reads.

Workers can use `caddforge.core.job_logs.worker_logging` for UTC timestamps, event identities and
quiet-stage heartbeats. `caddforge.core.progress.StageProgress` supplies rate-limited progress,
measured rates and stage-local ETA estimates, with an optional structured-snapshot callback.
An ETA excludes scheduler wait and later stages; convergence-driven work may not have an ETA.
For an external engine, `StageProgress.update(current, measured_elapsed_seconds=...)`
uses its measured stage time rather than subprocess startup or polling latency. Set
`initial` to its resumed-work baseline. Optional `measurement_timeout_seconds` and
`measurement_age_seconds` suppress an estimate when engine measurements stop arriving;
heartbeats and duplicate counters do not refresh it. Without these options, existing
stage timing is unchanged. `engine_progress.EngineTelemetry` and `EngineProgressReader`
provide bounded, invocation-scoped local sidecars that adapt scientific counters into
the same canonical GUI/CLI records. Partial records, stale invocations and malformed
counters cannot advance progress. `run_streaming(..., on_poll=..., poll_interval_seconds=1)`
can consume these sidecars while preserving process results and timeout cleanup;
observer errors disable monitoring without killing or resubmitting the engine.

Export results manually (copies `results/` back to the submission directory):
```bash
caddforge export <job-id>
```

Current source exports use verified content copies without filesystem metadata.
The first attempt reserves one destination; failures leave an incomplete
`results_export.json` and retries refresh that destination. Execution-graph tools
can set parent metadata `results_export_include_children: true` to export declared,
verified child directories beneath the parent export when it finishes. Such graphs
disable automatic child exports. `export_index.json` maps child identities to copied
results/logs, preserving canonical provenance paths. Family refreshes remove only
obsolete, unmodified files owned by the export inventory, preserving user files.

For continuously updated commit journals, use
`ArtifactSyncQueue.enqueue_snapshot(..., preserve_pending=True)`: one pending/in-flight
generation is protected until verified publication and newer updates coalesce into
one successor. Default snapshot replacement remains unchanged. The queue's optional
`on_maintenance: Callable[[], bool]` runs at its interval even when idle; return false
to request another cleanup attempt. Finalization drains queued generations and tries
incomplete maintenance up to three times with delays capped at one second. Copy
completion remains distinct from optional maintenance success; tools publish cleanup
reports/warnings separately. Worker context is propagated for shared job logging.

---

## Job Layout & Registry

Run directories follow a standardized layout:
```text
runs/
  YYYY-MM-DD/
    <job-id>/
      config.yaml
      metadata.json
      stdout.log
      stderr.log
      results/
        results.json
        tool_specific/...
```

A SQLite registry tracks jobs and powers `status`/`logs`/`list-jobs`:
```
runs/job_registry.sqlite
```

By default, CADDForge leaves workflow outputs in the run directory. To also copy the
`results/` directory back to the submission directory automatically when a job finishes, opt in
from the workflow config:
```yaml
export_results: true
```

Manual export remains available through `caddforge export <job-id>` even when automatic export is
disabled.

Exports commit independently of scientific execution. `results_export.json` records
`pending`, `running`, `retrying`, `needs_attention` or `complete`, destination,
verified/total files, pending components and errors. Five immediate copy passes use
1, 2, 4 and 8 second delays for transient errors. The GUI runs one shared maintenance
worker per workspace, adopts older partial exports and retries with 30-second to
five-minute backoff. Without a running GUI/controller, use the CLI to retry manually:

```bash
caddforge export <job-id> --status  # read-only structured status
caddforge export <job-id>          # repair the existing reserved destination
```

A failed copy does not suppress other replicas. Family completion requires every
expected component; committed result/attempt evidence overrides stale child metadata.
Permission, missing-input, quota and ownership conflicts require attention. Foreign or
user-modified files are preserved. Export retries never restart scientific work.
GUI tools use the common authenticated export API. The manual export card is
currently hidden; automatic exports and background recovery remain available.
Core `plan_retirement`/`retire_artifacts` provide reusable, checksummed replacement
commits and optional cleanup; controller maintenance retries pending retirement.
Allocated workers use durable files without accessing the SQLite registry.

The registry uses short SQLite transactions with bounded retries for transient locking and I/O
errors. For large Slurm fan-out runs, prefer placing `registry_path` on POSIX storage with working
advisory locks. CIFS/SMB/NFS mounts with unreliable locking can leave the registry temporarily
stale under high concurrency; per-job `metadata.json` and `results/results.json` remain the
fallback source of truth. Do not use SQLite WAL mode for a registry shared across network-mounted
hosts.

---

## Backends

### LocalBackend
- Executes workflows in-process.
- Captures stdout/stderr to log files.
- Saves `results.json` and updates metadata.

### SlurmBackend
- Writes a payload and submits an `sbatch` script.
- Tracks status using `sacct` and `squeue`.
- Uses `slurm_runner.py` inside the job to execute the workflow callable.
- Requires the compute node to have access to a compatible Python environment; the login-node
  environment is usually not enough by itself.

Slurm options can be provided in config or via CLI flags:
- `slurm_partition`
- `slurm_time`
- `slurm_account`
- `sbatch_options`
- `slurm_setup_commands`
- `slurm_env_pack_path` / `slurm_wheelhouse_path` / `slurm_requirements_path`
- `slurm_env_cache_enabled` / `slurm_env_cache_dir`
- `slurm_nodes`
- `slurm_ntasks`
- `slurm_cpus_per_task`

#### Sharing the Python environment with Slurm
Slurm jobs execute on compute nodes, not in the interactive shell where you launched
`caddforge`. In most cluster setups the compute node either cannot see the login-node virtualenv or
cannot safely reuse it. For reproducible Slurm runs, provide **one** environment strategy in the
workflow config.

Use `slurm_env_pack_path` when you want one prebuilt, relocatable environment. This is the preferred
strategy for heavy scientific stacks because dependency resolution happens once, before submission.
Use `slurm_wheelhouse_path` plus `slurm_requirements_path` when you want the Slurm job to create a
fresh per-job virtualenv from a shared wheelhouse.

**Option A: conda-pack / micromamba pack (single tarball)**
1. Create an environment that contains:
   - `caddforge-core`
   - the tool plugin(s) you want to run
   - all scientific dependencies needed by those tools
   Install conda-managed scientific packages first, then install CADDForge packages with pip.
2. Use the core `pack-env` command to create the archive and managed SHA-256 sidecar. `conda-pack`
   is installed as a `caddforge-core` dependency:
   ```bash
   # Example environment creation with micromamba
   micromamba create -p /scratch/$USER/envs/caddforge -c conda-forge python=3.10
   micromamba install -p /scratch/$USER/envs/caddforge -c conda-forge openmm rdkit
   micromamba run -p /scratch/$USER/envs/caddforge python -m pip install caddforge-core <tool-packages>

   # Pack an explicit prefix
   caddforge pack-env --prefix /scratch/$USER/envs/caddforge \
     --output /shared/envs/caddforge.tar.gz

   # Or pack the active environment
   caddforge pack-env --output /shared/envs/caddforge-dev.tar.gz

   # Rebuild a fixed-name development pack
   caddforge pack-env --output /shared/envs/caddforge-dev.tar.gz --force

   # Pack an intentionally modified environment with missing Conda-managed files
   caddforge pack-env --output /shared/envs/caddforge-dev.tar.gz \
     --ignore-missing-files
   ```
   A named environment can be selected with `--name`. The command preserves `conda-pack`'s progress
   bar as a single updating terminal line, streams normal output, reports quiet-period heartbeats
   with the growing archive size plus hashing progress, and writes
   `<archive>.sha256` automatically.
3. Point CADDForge to the tarball:
   ```yaml
   backend: slurm
   slurm_env_pack_path: /shared/envs/caddforge.tar.gz
   ```
   By default, CADDForge caches the unpacked environment in node-local scratch and reuses it for
   later jobs on that node. Set `slurm_env_cache_enabled: false` to retain job-private unpacking.

   The default per-user cache root is
   `$SCRATCH_BASE/caddforge_environments/$USER`, where `SCRATCH_BASE` is the same node-local root
   selected for Slurm job scratch. If another user created the shared `caddforge_environments`
   parent without write access, jobs fall back to `$SCRATCH_BASE/$USER/caddforge_environments`
   and, failing that, to a job-private directory; engine packs acquired in workers use the same
   order. Sites with a different layout can provide an absolute compute-node path with
   `slurm_env_cache_dir`.

**Option B: wheelhouse + per-job venv**
1. Build a wheelhouse on a machine with internet access or your internal package index:
   ```bash
   # In a clean venv that has your deps installed:
   python -m pip freeze > requirements.txt
   python -m pip download -r requirements.txt -d /shared/wheelhouse
   ```
2. Provide the wheelhouse and requirements file:
   ```yaml
   backend: slurm
   slurm_wheelhouse_path: /shared/wheelhouse
   slurm_requirements_path: /shared/requirements.txt
   ```
   The Slurm job will create a temporary venv, install from the wheelhouse,
   and execute the workflow with that Python.

**Notes**
- `slurm_env_pack_path` is mutually exclusive with `slurm_wheelhouse_path` /
  `slurm_requirements_path`.
- If you use `slurm_setup_commands`, do not set env-pack or wheelhouse options; those commands are
  then responsible for loading or creating the Python environment.
- CADDForge determines the environment-pack SHA-256 before submission. Cache entries include the
  archive name and digest. When `<archive>.sha256` exists and is valid, submission reads that small
  sidecar instead of hashing the archive. Missing or invalid sidecars fall back to full hashing with
  a warning, preserving compatibility with manually created packs.
- Only the job installing a missing cache entry copies and verifies the archive; cache hits do not
  reread it. With `slurm_env_cache_enabled: false`, CADDForge skips sidecar lookup and submission
  hashing and restores the original job-private unpacking behavior.
- `pack-env --force` prepares and hashes the replacement before acquiring the publication lock, so
  submissions may continue using the previous valid pair while packing runs. Replacing an archive
  after a job was submitted can make an uncached queued job fail checksum verification.
- `pack-env --ignore-missing-files` passes the corresponding option to `conda-pack`. Use it only for
  intentionally modified environments: files recorded in Conda package metadata but missing from
  the source environment are omitted, so the resulting archive may be incomplete.
- `pack-env --threads N` (`-j N`) forwards `--n-threads N` to `conda-pack` for parallel gzip
  compression of large environments. The default of 1 keeps conda-pack's single-threaded output.
- The packaging lock is a separate hidden advisory file next to the archive. It never locks or
  modifies the source archive itself. Direct external archive replacement bypasses sidecar
  coordination and is therefore unsupported for managed packs.
- Cache locks are advisory files under the node-local cache root, never beside or on the source
  archive. Jobs and other compute nodes can continue reading the original pack concurrently.
- Installation uses a temporary directory and an atomic move. Active jobs retain a shared lock so
  opportunistic cleanup cannot remove their environment.
- Cache entries idle for more than 14 days are removed opportunistically. The retention period and
  30-minute lock timeout are internal core policies rather than per-job configuration.
- Node-local caches may disappear during cluster cleanup or node replacement; CADDForge rebuilds a
  missing entry from the source pack.
- Ensure the shared paths are readable from compute nodes.

---

## Plugin Architecture

Installed packages can also register optional top-level CLI commands in the
`caddforge.cli_commands` entry-point group. The entry-point name becomes the command name and
its target is a callable with a Typer-compatible signature and docstring. Core discovers these
after registering built-in commands. Conflicting names, duplicate extensions, and broken imports
or signatures are logged and skipped. This interface is separate from scientific tool discovery;
command providers should keep imports lightweight and load expensive dependencies on invocation.

Tools register themselves as plugins via entry points:
```
[project.entry-points."caddforge.tools"]
ani-psa = "cadd_descriptors.tool:DescriptorsTool"
```

During development you can skip installation by setting:
```bash
export CADD_FORGE_DEV_PLUGINS=cadd_descriptors.tool:DescriptorsTool
```

The CLI will then discover tools on `PYTHONPATH`.

---

## Development & Testing

Run tests:
```bash
pytest
```

Formatting/linting (if configured in your environment):
```bash
black .
ruff .
```

---

## License

This project is intended for open-source use. Add your preferred license text here.

## Continuous integration and releases

`.github/workflows/release.yml` builds a wheel and source archive, validates
metadata, and tests the installed wheel on Linux with Python 3.10 and 3.12.
The lightweight test selection is recorded in `scripts/ci_tests.json`;
external scientific engines are validated separately. Core CI installs the
wheel with its `[test]` extra, including RDKit for molecular hydrogenation
coverage. RDKit remains optional for runtime installations. CLI help tests
check both plain and styled output.

Pushing a matching `v*` release tag publishes the tested artifacts to PyPI.
Branch pushes, pull requests and manual runs never publish. Configure a
PyPI Trusted Publisher for the `idorsia` repository, `release.yml` workflow
and `pypi` environment before pushing release tags. Core is published before the plugins; its runtime dependencies are resolved
from public PyPI.

### Dependent task execution

`caddforge.core.task_graph` provides `Task` and `submit_task_graph` for an internal
DAG of callable jobs. All nodes have independently registered jobs, validated configurations,
input ports and predecessor success/all-done policies. The terminal finalizer must depend on
every child. Local execution uses one serial, optionally detached coordinator. Slurm submits
all nodes before waiting, with dependency flags implemented by `SlurmBackend.submit_dependent`.
Both backends apply the same node policy and the shared `lifecycle.execute_job` worker.
Plain-MD repeats and GaMD use this explicit finalization lifecycle. Legacy repeat-parent jobs
remain readable. Status refresh only reconciles execution evidence; it does not run new reducers.

The common callable-preparation helper is also used by normal workflow/pipeline submission.
Workers return a `Result`; the shared lifecycle atomically publishes canonical and compatibility
records, metadata, and an execution-attempt commit. A failed scientific result retains its full
metrics and paths and produces a nonzero detached-worker exit. Results from a superseded or
partially published attempt cannot authorize reuse. Earlier results, logs, handles and submission records are archived under
`results/attempts/`; interrupted archival preserves restart authority and can be retried.
Scientific checkpoint/chunk recovery remains the tool's responsibility.

`execution_attempt.json` identifies the current attempt and publication state;
`execution_handle.json` preserves the native Slurm ID or local PID/host/process identity across
worker metadata updates. `execution_graph.json` records node IDs, directories and dependency
policies. Submission/resume/cancellation use a nonblocking per-run advisory lock. Completed
nodes are reused and live coordinator submissions are not duplicated. Graph APIs use
`Backend.observe_status` to preserve unavailable scheduler observations as uncertainty.
An uncertain submission acknowledgement blocks automatic resubmission rather than assuming no
job was accepted. Inspect the scheduler, then call
`execution_state.reconcile_submission(job, handle={"slurm_job_id": "VERIFIED_ID"})`, or
`reconcile_submission(job, confirmed_absent=True)` only after independently confirming absence.
A failed scheduler query is not confirmation. Advisory locking and atomic rename must be
supported by the shared filesystem; no distributed exactly-once guarantee is claimed.

`cancel_task_graph(parent, config)` stops the coordinator/reducer and remaining child handles.
Detached local cancellation terminates the owned process group, checking host/process identity;
synchronous local execution has no independently cancellable process handle. A lost local
coordinator is reported as failed. An independent live local child is preserved until it finishes
before a replacement coordinator can be submitted. Scientific preparation, calibration and
reduction policies remain in tools; core has no GaMD-specific scientific dependencies.

### GUI workbench contracts

`caddforge.gui` exposes `GuiToolSpec`, `GuiFieldGroup`, `GuiResultView`,
`GuiResultColumn` and `GuiEditorSpec` for host-owned tool setup and analysis. These
contracts contain no frontend or scientific dependencies. Tools retain their existing
Pydantic configs, workflows and artifact ports. The GUI owns shared compute controls,
validation, idempotent submission and job interaction; plugins own science and
normalized result sources. See the GUI package's tool-authoring guide.

Job preparation uses `default_run_directory` from `caddforge.core.execution`, which
honors the caller's runs root while a workflow prepares its actual job ID. Shared
`job_control`, `job_restart`, `job_deletion`, `job_logs` and manifest/SDF streaming helpers keep GUI,
CLI and pipeline data consistent. Interactive status reconciliation passes
`allow_legacy_finalizer=False`; legacy aggregation is never triggered by GUI polling.
The `poses.extract` built-in and molecular views share source-record enumeration,
including `.sdf.gz` and `.sdfgz` inputs. Path-collection ports resolve their explicitly
declared manifest columns through `iter_manifest_paths`; a CSV manifest is never
substituted for one of its molecular structure files.

`job_deletion.plan_job_deletion` previews removal of a terminal job family.
`delete_workflow_job(job_id, registry_path=..., runs_root=..., delete_files=False)`
removes those records atomically while keeping files by default. Explicit file
removal validates ownership and runs-root boundaries, rejects shared directories,
and quarantines directories before the registry transaction. Record changes or
rename failures roll back staging; unresolved recursive cleanup returns recovery
paths containing `deletion_recovery.json`. Active or uncertain tasks block deletion.
Deleted IDs are retired in a small registry tombstone table so an in-flight status
refresh cannot recreate them. New calculations and retries must use new job IDs.

Cancellation acknowledgement does not prove native execution has stopped.
Terminal refresh and deletion use the same backend verification to resolve stale
monitoring uncertainty; active or unavailable observations remain blocked.
Queued Slurm jobs cancelled before their worker starts may retain `submitting`
or `uncertain` attempt phases. A terminal observation of the current acknowledged
handle resolves these stale phases for deletion. Explicit status refresh closes
cancelled attempts under the submission lock, preserving their old phase/status
in `stop_verification` without creating a scientific result. Lost acknowledgements
without a usable native handle still require explicit submission reconciliation.
`refresh_job_family_status` includes terminal descendants for an explicit workflow
refresh without scientific finalization when `allow_legacy_finalizer=False`.
`child_job_counts(..., include_descendants=True)` aggregates the complete family in
SQLite for GUI actions, independent of task pagination and legacy parent links.

### Worker logging and progress

Restart input retention uses `copy_verified` and `publish_closed_tree`: files and
empty directory structure are copied without requiring source timestamps, modes,
ACLs or extended attributes on shared filesystems. Content/checksum failures still
fail preparation. `submit_workflow` records callback/config-publication failures
before backend submission as failed jobs and raises `JobPreparationError`, retaining
logs and result diagnostics. The GUI can safely retry those acknowledged failures
with the same intent; it never automatically retries uncertain submissions.

`caddforge.core.reporting` owns `JobReporting`, `reported_workflow`,
`current_reporter` and `read_progress`. `StageProgress` supports bounded counters,
resume-local measured ETAs and indeterminate stages. Managed backends establish a
reporter automatically; workflow decorators reuse it and also support direct Python
calls. Use `reporter.stage(...)`, `advance(...)`, `tasks(...)` and `register_log(...)`
to supply scientific facts, keeping backend behavior and log discovery in core.

Activity events append to `worker.log`; version 2 snapshots publish atomically to
`results/progress.json`. Events identify jobs, execution attempts, sessions and stages.
`iter_job_log_sources` exposes typed, scoped sources for both CLI and GUI; the older
`job_log_sources` mapping remains compatible. `run_streaming` writes subprocess output
live and returns bounded invocation-specific diagnostics. `publish_closed_tree` uses
the shared artifact queue for verified final publication.

`caddforge logs JOB_ID --follow` includes declared children and engine output, even
when a submission-only parent is already terminal. Set `--registry-path` when using a
custom GUI registry. Log following reconciles execution evidence without invoking
legacy scientific aggregation. Preserve reporting evidence under failed attempts and
retain allocated scratch when publication cannot be confirmed.


### Reviewed checkpoint resume capability

Tools can opt into `ToolResumeSpec` (`caddforge.core.job_resume`) with scientific
inspection/configuration callbacks. `plan_job_resume` verifies workspace ownership,
current attempts and stopped backend handles; `resume_recorded_job` binds an
idempotency key to that reviewed fingerprint, preserves job identity and attempts,
and retains original compute settings. Execution-graph tools declare
`execution_graph=True` and use `submit_task_graph`, whose lock checks the review
before changing attempts. Flat tools share the same infrastructure. Workers own
scientific integrity/compatibility checks; uncertain observations/acknowledgements
must never cause automatic duplicate submission. Slurm observations are batched.
The GUI exposes the capability through its common Resume workflow review; existing
fresh-job restart APIs remain separate and unchanged.

## Durable registered tool chains

Core 0.25.0 provides `caddforge pipeline run plan.yaml --detach`
and `caddforge.pipeline.submit_pipeline(spec, registry_path=..., runs_root=...)`.
They return a registered `pipeline/run` parent immediately. A small local coordinator
uses the existing pipeline configuration/artifact binder and submits each tool with
its selected backend. All stages are registered, owned children, including tools
that create their own graphs. Use normal status, logs, cancellation and reviewed
resume helpers on the parent. Exports include verified descendants under one parent.

Detached pipelines support built-in stages and legacy file or path scatter
in this version. For example, use `filter.tabular` to select rows, bind its
`filtered_table` output to a tool input and set `scatter: {by: source, chunk_size: 100, strategy: csv}`
when the input maps to the `source` configuration field. The coordinator retains
the split plan and checksums, submits local shards asynchronously before waiting,
and reduces their committed results in shard order. Choose the chunk count with
available local resources in mind. Tool-declared distribution continues to use
its own scheduling policy when a scatter submission mode is set.

Use the parent job for cancellation and recovery. An unacknowledged shard or
changed retained file blocks reuse. Legacy runs without a verified split plan
cannot safely resume scatter. Compute belongs in per-stage configs or pipeline
defaults. A monitoring timeout leaves scientific jobs registered for reattachment.

The stage journal preserves submission acknowledgement and artifact/input checksums.
Explicit recovery can reattach to known live stages, reuse verified completed stages,
retry stopped nonresumable stages, or invoke a native checkpoint resume policy.
Uncertain acknowledgement blocks resubmission. Recovery inspection reads file metadata;
worker verification checks contents. Native graph roots must preserve an enclosing
`parent_job_id`. Custom file-valued scientific dependencies beyond declared input
ports can supply the optional plugin `input_fingerprint(config)` callback returning
absolute-path SHA256 mappings. The explicitly marked local coordinator may access the
registry to register children; scientific/allocated workers remain registry-disabled.

Source-job provenance is independent of execution ownership and input retention.
Use `merge_source_job_ids` from `caddforge.core.job_provenance` when a controller adds
source links to tool-authored metadata. Registry `query_jobs(source_job_ids=[...])`
returns a deduplicated, paginated union with an exact count, useful for a prepared
workflow and its primary calculation. Existing `source_job_id` callers remain valid.
Controller maintenance repairs missing terminal metadata from explicit recorded source
IDs under the shared locks; it never infers provenance from paths, copies trajectories
or changes scientific records. Already recorded links and active attempts are preserved.

Preparation artifact availability: tool results may explain inapplicable outputs in
`Result.extra["unavailable_outputs"]` as a mapping from result path keys to text
reasons. Required pipeline outputs still fail if absent; their errors include the
recorded reason. Optional outputs remain optional unless an explicit stage mapping
requires them. This adds diagnostics without weakening artifact bindings.

## Declared distributed execution

`BaseConfig.distribution` opts into independent work explicitly declared by the
installed plugin's `SplitContract`. Existing input/output ports remain authoritative.
Contracts supply a lazy `prepare(config, directory, options)` iterator of validated
chunk configurations and `collect(parent, config, children) -> Result` scientific
policy. Core owns the durable coordinator, task graph, attempts and backend handles.
File splitting and merging live in `caddforge.core.partitioning`; historical imports
from the pipeline executor remain available.

Distribution is disabled by default. Set exactly one of `chunk_size`/`chunks`,
optionally `by` to select an applicable contract. `submission` is `auto`,
`individual`, or `array`; explicit arrays require Slurm. `max_concurrent` limits
array concurrency, and `array_task_limit` (1000 by default) must respect cluster
policy. Separate groups are chained with all-done dependencies. PhESa is the first
supported adapter. Other tools must explicitly declare eligibility; lists alone
never imply independent work. Ordinary direct workflow calls do not orchestrate
arrays. The shared submission API, CLI and GUI select the same implementation.

Distributed adapters declare `verify(job, config, result)` to validate committed
artifacts in workers before reuse. Declare `retains_inputs=True` only when the
prepared chunks and shared inputs are independent verified copies; recovery may
then proceed after original external sources disappear. Inspection stays bounded
and does not hash scientific files in HTTP requests.

New distribution-only policies can set `legacy_scatter=False` to preserve the
previous uncontracted pipeline reduction behavior. Distributed scatter leaves
`strategy: auto`; the tool owns record parsing and scientific work-unit boundaries.


### Slurm execution independence

Standalone distributed Slurm jobs submit all chunk arrays (or individual jobs)
and an all-done collector before reporting submission success. The collector uses
the original parent identity and writes the canonical pooled result directly;
there is no local pipeline wrapper or completion monitor. Input preparation can
still take time before submission is acknowledged.

Pipelines select a Slurm coordinator when all scientific stages use Slurm. Mixed
scientific backends are rejected. Generic built-ins run on the coordinator. The
coordinator uses atomic execution-family declarations on shared storage, without
accessing the central SQLite registry. CLI/GUI reconciliation imports owned child
declarations; no status query performs science or advances the pipeline.

```yaml
orchestration:
  backend: auto
  compute:
    slurm_partition: coordinator
    slurm_time: '2-00:00:00'
    slurm_cpus_per_task: 1
    sbatch_options: ['--mem=4G']
```

Coordinator defaults are one node/task/CPU, no inherited GPU requests, and the
scheduler's default memory and wall time. Partition, account and environment are
inherited from the first scientific stage; `orchestration.compute` overrides them.
Set a wall time covering the entire pipeline. Stage compute settings remain
independent. A foreground pipeline command waits for the remote coordinator;
`--detach` returns after coordinator acknowledgement. Disconnecting the caller
does not stop remote execution.

Compute nodes must provide Slurm client commands, the required plugin environment,
and access to shared run/input paths. Missing prerequisites fail explicitly without
falling back to the submitting machine. Interrupted or ambiguous submissions retain
their evidence and require reconciliation before retrying. Existing recorded job
hierarchies are not rewritten automatically.

GUI submission preparation runs in a short-lived local operation. A `preparing`
submission phase is not acknowledgement of the complete Slurm graph; the operation
exits after dispatch and never monitors scientific completion. Only acknowledged
submissions have the submitting-machine independence guarantee.

### Portable artifact contracts

Core supplies optional `caddforge.host` metadata. Existing pipeline bindings,
compression, selector syntax and `ArtifactRef` serialization are unchanged.
Absent semantics mean discovery and retention only for portable clients.

```python
from caddforge.core import InputPort, OutputPort
from caddforge.host import Cardinality, InputSemantics, OutputSemantics

candidates = InputPort("candidates", "molecule_collection", "sdf",
    semantics=InputSemantics("candidate", ("sdf",), ordered=True,
                             records_per_item=Cardinality(1, None)))
poses = OutputPort("poses", "pose_collection", "poses_sdf",
    semantics=OutputSemantics("pose", "sdf", "pose", receptor="flexible",
                              records_per_item=Cardinality(0, None)))
```

Here one file contains ordered records. For multiple files use binding
`files` and set `items` separately. For nested values use `selector` with
the existing `runtime_selector`. The producer inspects formats, preparation,
constraints and identities. Pass its ordered `Item` sequences by port name to
`validate_bindings` for structural checks. A shared `alternative_group`
selects exactly one port unless all specify `at_most_one`. Paired inputs
carry matching ordered pair IDs. Required ports outside alternatives must
be present. Check tool-specific conditions in the producer.

Output declarations describe format, purpose, units, ranking, coordinate
frame, topology and reuse. Use `assess_records` on a complete committed
mapping before pagination. Supply trusted source IDs and scoped associations
keyed by topology port or receptor policy (static or flexible). Producers
must verify the precise association for each derived ID, including atom and
frame mappings. Positions start at one. Unknown time omits both time fields.
Retain all rows, including failures. Only rows with empty `blockers` are
eligible for incorporation. Never infer identity from ordering or filenames.
See `tests/test_host_artifacts.py` for producer fixtures.

### Host catalog (protocol 1.0)

`from caddforge.host import catalog` exposes `catalog()` as a JSON-compatible
snapshot of installed tools. The same scan powers CLI discovery. Broken providers
are diagnosed individually. Multiple claims on a section/name quarantine that ID,
including development registrations. Never select a provider by import order.

A trusted plugin can add a class attribute such as

```python
from caddforge.host import Capabilities, HostSpec

host_spec = HostSpec(
    editable=("temperature",),
    setup=Capabilities(optional=("chart",)),
    execution=Capabilities(required=("review",)),
    results=Capabilities(),
)
```

An omitted operation is unsupported. Empty capabilities declare basic support.
Pass the actual available features as `catalog(available=frozenset({"review"}))`.
Inspect each operation's blockers separately. Discovery alone grants no execution
rights. Legacy and incompatible producers stay visible. Execution also requires
successful setup and separate target readiness. Only expose safe method fields
as editable. Host settings and file destinations remain managed. Declare all
input ports and output semantics. Keep defaults serializable, deterministic and
safe for display. Factories requiring validated data block automatic setup.
A missing key in defaults differs from an explicit null, false or zero.

The contract fingerprint covers protocol, producer declarations, schema, field
ownership and ports. The descriptor fingerprint also covers resolved defaults,
tool ID, provider version and issues. Re-evaluate available capabilities independently.
The package version and GUI descriptor version do not select the protocol.

### Readiness and local process preview

In a trusted installation start `python -m caddforge.host` with separate stdin,
stdout and stderr pipes. Use four unsigned big-endian bytes for the UTF-8 JSON
byte count, then the JSON object, at most 4 MiB per frame. Send one request at
a time. Drain stderr for diagnostics. Use a client deadline covering discovery
and the sum of configured probe timeouts. Close the process on timeout or loss
of framing. Truncated or oversized input ends the session. Replies echo the
string ID (1–128 characters) with either `result` or a stable `error` code.
Invalid requests without a usable ID receive null.

```json
{"id":"1","method":"hello","params":{"protocol":[1,0],"required":["readiness"]}}
```

A major mismatch or missing required capability blocks negotiation. The lower
minor wins. Ignore unknown optional fields. Call `catalog` for descriptors or
`readiness` with `{"tool":"section/name","target":"local"}` independently.
Use `shutdown` to exit. Without a private workspace the process advertises only read-only operations.

Producers declare `HostSpec(requirements=Requirements(...))`. Each target
(`planning`, `local`, `allocated`) takes a tuple of `Requirement` objects.
An empty tuple explicitly declares no checks. An omitted target is unknown.
For example, a Python dependency can declare `kind="package"`, its distribution
name, `versions=">=1.0"` and an actionable `remedy`. Executable probes use a
producer-defined argument vector and a single-capture version pattern when
constrained. Package versions use PEP 440. Platform identifiers match Python's
platform.system() and platform.machine(). Trusted adapters supply namespaced
capability identifiers such as `hardware:gpu` or `editor:network`.
Optional observations remain visible without blocking. Installation extras,
managed profiles and administrative actions are advice only. No installation
is performed. Each request probes afresh. A login process cannot attest worker
readiness. Run the Python readiness function on the allocation with
`on_allocated_worker=True` and observed capabilities for that worker.

### Reviewed local jobs

Launch a separate trusted environment per client workspace. Set
`CADDFORGE_HOST_ROOT` to an absolute, owner-only directory (mode 0700).
Keep the directory for job lookup, retained assets, reviews and recovery.
It must be private to that client. A client never selects a registry, filesystem
path or shell command in a request. This local interface trusts installed
Python packages and the launching account. Drain diagnostic logs separately.
Restart the child process after changing installed packages. The client can
stay running. The Python entry point for individual calls is
`caddforge.host.bridge.dispatch(method, params)`.

1. Negotiate with `hello`. Inspect `catalog`, choose a public batch descriptor,
   and check blockers and both planning and local readiness. Only local compute
   is enabled. HostSpec must declare both targets explicitly.
2. Send `upload` with base64 `data`. For further chunks repeat the returned
   `upload` and `offset`. Include `sha256` of the whole file and a suffix such as
   `.csv` in the final request. Keep the resulting handle. Never send a path.
3. For `validate`, `prepare` and `review` send the tool ID as `tool`, its current
   descriptor fingerprint as `descriptor`, editable `settings` and `inputs`
   mapping port names to ordered handle arrays. The built-in binder supports
   file, files, value and values bindings. Inline values are ordered arrays of strings. A producer can expose a separate host_input_ports tuple for inline alternatives and private pipeline manifests. Producers implement `inspect_host_input(name, path,
   index, settings)` returning an inspected `Item`. Keep method settings free of paths,
   executable commands and secrets. Report unsupported inputs explicitly.
4. Show the returned snapshot for review. Send `submit` with precisely the
   returned `review` and `fingerprint` plus a fresh durable `key`. Persist these
   before sending. If the bridge advertises `lookup`, send that method with
   the identical three fields to reconcile a lost reply without launching
   work. It returns the recorded job ID and submission phase, even after a
   producer upgrade. `phase=unobserved` means no intent was observed at
   lookup time. An in-flight request may still arrive. Keep cancellation
   pending and recheck. A conflicting identity returns `key_conflict`.
   A locked or incomplete intent returns `submission_uncertain`.
   Only repeat `submit` when execution is still desired. Replaying a
   request that never reached the host can launch a job.
   A prepared job ID can be queried even if dispatch acknowledgement was lost.
   An uncertain intent without an ID requires operator reconciliation. Never
   create a new key to work around uncertainty. A stale draft needs fresh review.
5. Use the returned `job` in `status`, `cancel`, `logs` and `results`. Log source
   indices start at zero. Logs use byte offsets and limits up to 65536. Results
   use zero-based row offsets and limits up to 100. Only committed metrics and
   declared artifacts are returned. Keep original review snapshots for older
   results. Use `download` with a handle and byte offset in chunks up to 1 MiB.
   Verify the assembled SHA-256 against the original asset manifest.
   EOF and shutdown leave submitted jobs running.

An optional provider registers `workbench.v1` in `caddforge.host_services`.
It receives the private root and tool and implements `SetupService` in
`caddforge.host.services`. The tool declares the capability in its setup,
execution or result requirements. Missing mandatory features block affected
operations. For opted-in tools, `workbench_provider` identifies the distribution
and version when known. Its status is `ready`, `workspace_required`, `absent`,
`ambiguous`, `invalid_metadata`, `discovery_failed`, `load_failed`,
`invalid_provider` or `description_failed`. Optional failures preserve the
basic descriptor. Each encoded Workbench description is limited to 1 MiB. Provider changes invalidate previous review fingerprints.
See `tests/host_v1` and `tests/test_host_jobs.py` for an independent
standard-library consumer, offline fixture wheels and a complete round trip.

### Inspect an environment pack

Run `caddforge inspect-env environment.tar.gz --package caddforge-md --package openmm`
or call `caddforge.core.pack_info.inspect_env_pack(path, ["caddforge-md", "openmm"])`.
For trusted archives this reads the compressed file twice under the existing shared
publication lock, once to hash and once to inspect Conda records and installed Python
distribution metadata. No extraction or environment activation is needed. Save the
schema 1 JSON by SHA-256 and compare that digest with the selected deployment.
An existing checksum must match. Legacy or interrupted packs without a sidecar
report `sidecar_verified: false` and need independent digest confirmation.

Compare platform and architecture from Conda subdirectories and package versions
with the intended target. Python and Core are always included. Request public package
names explicitly to avoid exporting the full environment. Missing evidence is null.
Conflicting records fail inspection. The report omits paths, channels and credentials.
A package version alone cannot verify a runnable engine. Probe the allocated node
for executables, drivers, accelerators, libraries, licences and external services.

### Host v1 conformance for plugin authors

The Core wheel includes the frozen standard-library consumer from
`tests/host_v1/client.py`. Its SHA-256 is pinned in the installed wheel tests.
Use the following helpers in your producer's release tests with a fresh, private
absolute workspace and a trusted installed wheel. Supply a representative example
and expected artifacts independently of the implementation under test.

```python
import os
import sys
from caddforge.host.conformance import Client, check_descriptor, check_review, check_results

def review_example(root, tool_id, bindings, settings):
    client = Client(sys.executable, {**os.environ, "CADDFORGE_HOST_ROOT": str(root)})
    tool = check_descriptor(client, tool_id)
    return client, check_review(client, tool, bindings, settings)
```

Pass lists of upload handles or inline values as declared by the producer. Expect exact
JSON settings or supply independently expected values via `normalized=` for all edits.
Use `None` for an explicitly expected unavailable optional directory. After
submitting the review and waiting for completion, call
`check_results(client, job_id, review["snapshot"], expected)` with every expected
artifact keyed by result path key, including any present optional outputs. Each
fixture must fit in one 1 MiB download. Record the returned protocol, checked
operations and limitations. Add separate assertions for numerical tolerances,
scientific identities and partial results. These helpers test local batch contracts
and never launch an engine automatically. Run with Python assertions enabled.

Core CI exercises the fixtures through `tests/test_host_jobs.py`. To repeat the
upgrade with two installed runtimes, set `CADDFORGE_TEST_PRIOR_PYTHON` to the
absolute interpreter of a prior v1 Core environment with no producer plugins.
Run the suite in the new environment, first without GUI and then with a compatible
Workbench provider. The same client keeps its workspace as the interpreter and
fixture distribution change.

### Scoped Workbench editors

The workspace bridge advertises `editor`. Tools requiring a saved edit declare
`editor.v1` in `HostSpec.setup.required`. A trusted Workbench provider describes
one `workbench.editor` with version 1, an ID and title, the editable setting
names in `fields`, and the SHA-256 of its UTF-8 document in `sha256`.
Providers implement `editor_document()`, `editor_start(config)` returning
portable JSON object state, and `editor_save(config, state)` returning a
validated patch restricted to these settings. Keep all file access with
the producer using already validated config bindings. An editor has no
submission capability. Missing mandatory support blocks setup and execution.

Call `editor` with integer `version=1` and an `action`.

- `start` accepts a valid `draft` containing tool, descriptor fingerprint
  (`descriptor`), settings and bound inputs. Keep the opaque session and
  revision in the host. Only the serialized state goes to the editor.
  Verify the document digest and mount in a dedicated sandboxed iframe
  allowing scripts only. Never import producer code into the parent.
- `resume` accepts a session and restores the latest acknowledged state and
  document. The host owns revision checks, expiry display, save and cancel.
  The following mutations require the session and exact integer revision.
- `update` replaces the complete `state` object, marks it dirty and revokes
  previous reviews. Serialize changes and wait for acknowledgement.
- `save` validates the acknowledged state with the producer and the resulting
  draft with the ordinary Workbench. A failure retains the dirty edits.
  Pass the returned `draft` including its editor receipt to `review`. Only
  explicit `submit` can start a calculation. Later changes invalidate review.
- `cancel` removes the session and revokes its receipt. Retain the last
  saved settings and input handles separately to open a new draft.
  Sessions expire one hour after creation (Unix `expires` in seconds).
  Access rejects and removes expired sessions. Call `cleanup` to sweep
  abandoned sessions, up to 100 deletions per call. Uploaded workspace
  assets and committed jobs have independent lifetimes.

Document, state and draft each have a 1 MiB encoded JSON limit. Treat
`editor_busy` as a reason to reload before retrying an edit. On a stale
descriptor or input, recheck the installed producer and start a new draft.

### Retained producer results

For input files that must come from a trusted earlier calculation, declare
`HostSpec(retained_inputs={"model": (RetainedSource(tool="example/train",
result_path_key="fit"),)}, ...)`. Keys are input port names bound as a file
or ordered files. Each accepted source pairs an exact tool ID with an output
key. On older Core versions without `RetainedSource`, keep this Host
integration unavailable.

The producer declares `OutputSemantics(reusable=True, ...)` and records
the closed file's SHA-256 under `Result.extra["retained_sha256"]["fit"]`
in the worker. On successful completion, the Host checks the committed
result, job, declared output and digest before issuing a retained copy.
Supply that result handle directly as an input. Its `producer` record
includes the tool, job, output key and digest in the review snapshot.
Uploads, legacy copies and failed results lack trusted provenance and are
rejected before inspection of a restricted file. This applies to Host
workspaces with trusted local producers and private storage. CLI callers
remain responsible for trusting local files.

An optional `host_output_ports` tuple selects public outputs independently of
pipeline `output_ports`. The same semantics, ownership checks and result keys
apply. Omitting it preserves the existing output contract. This lets plugins
keep private logs and implicit pipeline aliases out of the public descriptor.

For a Host submission workers receive `job.metadata["host_input_sha256"]`,
mapping each bound file port name to its list of reviewed digests in binding
order. Inline values are omitted. For opaque models, check the exact bytes
against the reviewed digest **before** deserializing. Fail closed on missing
or inconsistent evidence. A checksum cannot make untrusted uploads safe.

For one nested batch file, declare a single input port with
`config_field="exclusion"`, `runtime_selector="exclusion.path"` and
`InputSemantics("exclusion", ("smi",), binding="selector")`. Bind a
one-element list of issued file handles to its port name. The top-level
field belongs to that input. Sibling settings use producer defaults.
Core validates the nested Pydantic models and checks the resulting Path
against the reviewed asset. This process binding excludes collection
selectors, shared top-level fields and arbitrary client-provided paths.

A producer can mark an execution dependency with `required=False` and
`required_without_input="prepared"` where `prepared` names an input port.
The unbound readiness response reports the dependency separately. Review
and submission require it unless the producer validated that binding.
For a coupled set, enforce completeness in the configuration model.
Planning requirements cannot depend on later input binding. When checking
an allocation in Python, pass the verified port names as `bound_inputs`
(including an empty frozenset for no inputs) to assess the selected route.

### Host v1 extensions (unreleased)

Use a private absolute `CADDFORGE_HOST_ROOT` on shared storage. Negotiate
`monitor.v1`, `slurm.v1`, `packs.v1`, `pipeline.v1`, `grouped-files.v1`
and `producer-review.v1` independently. Existing local drafts remain valid.
See the Host integration guide for profiles and the graph grammar. The
installed-wheel test `python -m pytest tests/test_host_scheduler.py` runs
the generated Slurm jobs under a simulated command suite without an allocation.
It requires Linux, Bash, flock, tar and sha256sum. Live-site checks remain pending.
