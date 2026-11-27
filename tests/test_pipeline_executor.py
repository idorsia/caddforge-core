from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from caddforge.config import BaseConfig
from caddforge.core.artifacts import (
    ArtifactKind,
    ArtifactRef,
    InputPort,
    OutputPort,
    SplitContract,
)
from caddforge.core.execution import load_result_for_job
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow
from caddforge.pipeline.executor import PipelineExecutor, _paired_scatter_values
from caddforge.pipeline.filters import _filter_sdf_records, run_builtin_stage
from caddforge.pipeline.spec import PipelineSpec, PipelineStageSpec


class ProducerConfig(BaseConfig):
    output_rows: int = 3


class ProducerWorkflow(Workflow):
    tool_name = "producer"

    def __init__(self, config: ProducerConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        scores_csv = results_dir / "scores.csv"
        poses_dir = results_dir / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        with scores_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["ligand_id", "pose_file", "score", "heavy_atom_count"],
            )
            writer.writeheader()
            for idx in range(self.config.output_rows):
                pose_file = poses_dir / f"mol-{idx}.sdf"
                pose_file.write_text(
                    f"mol-{idx}\n  pose\n$$$$\n",
                    encoding="utf-8",
                )
                writer.writerow(
                    {
                        "ligand_id": f"mol-{idx}",
                        "pose_file": str(pose_file),
                        "score": -10 + idx,
                        "heavy_atom_count": 10 + idx,
                    }
                )
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"scores_csv": scores_csv, "poses_dir": poses_dir},
        )


class ConsumerConfig(BaseConfig):
    scores_path: Path


class ListConsumerConfig(BaseConfig):
    ligand_paths: list[Path]


class OptionalListConsumerConfig(BaseConfig):
    ligand_paths: list[Path] | None = None


class ConsumerWorkflow(Workflow):
    tool_name = "consumer"

    def __init__(self, config: ConsumerConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        rows = list(csv.DictReader(self.config.scores_path.open("r", encoding="utf-8")))
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            metrics={"rows": len(rows)},
            paths={"scores_csv": self.config.scores_path},
        )


class ListConsumerWorkflow(Workflow):
    tool_name = "list-consumer"

    def __init__(self, config: ListConsumerConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        manifest = results_dir / "ligands.txt"
        manifest.write_text(
            "\n".join(str(path) for path in self.config.ligand_paths),
            encoding="utf-8",
        )
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            metrics={"ligands": len(self.config.ligand_paths)},
            paths={"manifest": manifest},
        )


class ExactFileConsumerConfig(BaseConfig):
    ligand_paths: list[Path]


class ExactFileConsumerWorkflow(Workflow):
    tool_name = "exact-file-consumer"

    def __init__(self, config: ExactFileConsumerConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        manifest = results_dir / "ligands.txt"
        manifest.write_text(
            "\n".join(str(path) for path in self.config.ligand_paths),
            encoding="utf-8",
        )
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            metrics={"ligands": len(self.config.ligand_paths)},
            paths={"manifest": manifest},
        )


class ShardConfig(BaseConfig):
    ligand_multisdf_path: Path


class ContractShardConfig(BaseConfig):
    input_files: list[dict[str, Any]]


class MultiPoseProducerConfig(BaseConfig):
    output_rows: int = 3


class PosePathConsumerConfig(BaseConfig):
    ligand_path: Path


class PairedPathConsumerConfig(BaseConfig):
    ligand_sdf: Path
    protein_pdb: Path


class PairedSdfConsumerConfig(BaseConfig):
    ligand_sdf: Path
    reference_sdf: Path


class PairedListPathConsumerConfig(BaseConfig):
    system_pdb_path: Path
    molecule_sdf_paths: list[Path]


class StabilityScoreConfig(BaseConfig):
    ligand_path: Path


class ShardWorkflow(Workflow):
    tool_name = "shard-producer"

    def __init__(self, config: ShardConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        text = self.config.ligand_multisdf_path.read_text(encoding="utf-8")
        records = [block for block in text.split("$$$$") if block.strip()]
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        scores_csv = results_dir / "scores.csv"
        with scores_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["ligand_id", "score"])
            writer.writeheader()
            for idx, _record in enumerate(records):
                writer.writerow(
                    {"ligand_id": f"{self.config.ligand_multisdf_path.stem}-{idx}", "score": idx}
                )
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"scores_csv": scores_csv},
        )


class ContractShardWorkflow(Workflow):
    tool_name = "contract-shard"

    def __init__(self, config: ContractShardConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        rows: list[dict[str, str]] = []
        references: list[str] = []
        for item in self.config.input_files:
            path = Path(item["path"])
            with path.open("r", encoding="utf-8", newline="") as handle:
                rows.extend(dict(row) for row in csv.DictReader(handle, delimiter="\t"))
            references.append(str(item["reference_query_sdf"]))

        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        merged_input = results_dir / "merged_input.tsv"
        with merged_input.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["ID", "Structure"], delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        prepared_output = results_dir / "prepared_output.sdf"
        prepared_output.write_text(
            "".join(f"{row['ID']}\n  test\n\n$$$$\n" for row in rows),
            encoding="utf-8",
        )
        config_json = results_dir / "config.json"
        config_json.write_text(json.dumps({"references": references}), encoding="utf-8")
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={
                "merged_input_tsv": merged_input,
                "prepared_output": prepared_output,
                "config_json": config_json,
            },
        )


class MultiPoseProducerWorkflow(Workflow):
    tool_name = "multipose-producer"

    def __init__(self, config: MultiPoseProducerConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        poses_sdf = results_dir / "poses.sdf"
        scores_csv = results_dir / "scores.csv"
        poses_sdf.write_text(
            _sdf_record("lig-a", -9.0)
            + _sdf_record("lig-a", -7.0)
            + _sdf_record("lig-a", -5.0)
            + _sdf_record("lig-b", -8.0),
            encoding="utf-8",
        )
        with scores_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["ligand", "pose_file", "best_score"])
            writer.writeheader()
            writer.writerow({"ligand": "lig-a", "pose_file": str(poses_sdf), "best_score": -9.0})
            writer.writerow({"ligand": "lig-a", "pose_file": str(poses_sdf), "best_score": -7.0})
            writer.writerow({"ligand": "lig-a", "pose_file": str(poses_sdf), "best_score": -5.0})
            writer.writerow({"ligand": "lig-b", "pose_file": str(poses_sdf), "best_score": -8.0})
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"scores_csv": scores_csv, "poses_sdf": poses_sdf},
        )


class PosePathConsumerWorkflow(Workflow):
    tool_name = "pose-path-consumer"

    def __init__(self, config: PosePathConsumerConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        manifest = results_dir / "ligand.txt"
        manifest.write_text(str(self.config.ligand_path), encoding="utf-8")
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"manifest": manifest},
        )


class PairedPathConsumerWorkflow(Workflow):
    tool_name = "paired-path-consumer"

    def __init__(self, config: PairedPathConsumerConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        manifest = results_dir / "pair.csv"
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["ligand_sdf", "protein_pdb"])
            writer.writeheader()
            writer.writerow(
                {
                    "ligand_sdf": str(self.config.ligand_sdf),
                    "protein_pdb": str(self.config.protein_pdb),
                }
            )
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"manifest": manifest},
        )


class StabilityScoreWorkflow(Workflow):
    tool_name = "stability-score"

    _SCORES = {
        "lig-a__pose_0001": 3.0,
        "lig-a__pose_0002": 1.0,
        "lig-b__pose_0001": 2.0,
    }

    def __init__(self, config: StabilityScoreConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        summary = results_dir / "results.json"
        pose_id = self.config.ligand_path.stem
        comp_score = self._SCORES.get(pose_id, 99.0)
        summary.write_text(
            f'{{"analysis": {{"CompScore": {comp_score}}}}}',
            encoding="utf-8",
        )
        result = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            metrics={"comp_score": comp_score},
            paths={"results_json": summary},
        )
        result.save(results_dir / "result_record.json")
        return result


class ProducerTool:
    section = "dummy"
    name = "producer"
    config_cls = ProducerConfig
    workflow_cls = ProducerWorkflow
    output_ports = (
        OutputPort("scores", ArtifactKind.TABULAR_SCORES, "scores_csv"),
        OutputPort("poses", ArtifactKind.POSE_COLLECTION, "poses_dir"),
    )


class ConsumerTool:
    section = "dummy"
    name = "consumer"
    config_cls = ConsumerConfig
    workflow_cls = ConsumerWorkflow
    input_ports = (InputPort("scores", ArtifactKind.TABULAR_SCORES, "scores_path"),)
    output_ports = (OutputPort("scores", ArtifactKind.TABULAR_SCORES, "scores_csv"),)


class ListConsumerTool:
    section = "dummy"
    name = "list-consumer"
    config_cls = ListConsumerConfig
    workflow_cls = ListConsumerWorkflow
    input_ports = (InputPort("ligands", ArtifactKind.MOLECULE_COLLECTION, "ligand_paths"),)
    output_ports = (OutputPort("manifest", ArtifactKind.FILE, "manifest"),)


class ExactFileConsumerTool:
    section = "dummy"
    name = "exact-file-consumer"
    config_cls = ExactFileConsumerConfig
    workflow_cls = ExactFileConsumerWorkflow
    input_ports = (InputPort("ligands", ArtifactKind.MOLECULE_COLLECTION, "ligand_paths"),)
    output_ports = (OutputPort("manifest", ArtifactKind.FILE, "manifest"),)


class ShardTool:
    section = "dummy"
    name = "shard"
    config_cls = ShardConfig
    workflow_cls = ShardWorkflow
    input_ports = (
        InputPort("ligands", ArtifactKind.MOLECULE_COLLECTION, "ligand_multisdf_path"),
    )
    output_ports = (OutputPort("scores", ArtifactKind.TABULAR_SCORES, "scores_csv"),)


class ContractShardTool:
    section = "dummy"
    name = "contract-shard"
    config_cls = ContractShardConfig
    workflow_cls = ContractShardWorkflow
    output_ports = (
        OutputPort("merged_input", ArtifactKind.FILE, "merged_input_tsv"),
        OutputPort("prepared_output", ArtifactKind.MOLECULE_COLLECTION, "prepared_output"),
        OutputPort("config", ArtifactKind.FILE, "config_json"),
    )
    split_contracts = (
        SplitContract(
            input_field="input_files",
            strategy="tsv",
            item_path_field="path",
            merge_outputs={
                "merged_input_tsv": "tsv",
                "prepared_output": "sdf",
                "config_json": "manifest",
            },
        ),
    )


class MultiPoseProducerTool:
    section = "dummy"
    name = "multipose-producer"
    config_cls = MultiPoseProducerConfig
    workflow_cls = MultiPoseProducerWorkflow
    output_ports = (
        OutputPort("scores", ArtifactKind.TABULAR_SCORES, "scores_csv"),
        OutputPort("poses", ArtifactKind.POSE_COLLECTION, "poses_sdf"),
    )


class PosePathConsumerTool:
    section = "dummy"
    name = "pose-path-consumer"
    config_cls = PosePathConsumerConfig
    workflow_cls = PosePathConsumerWorkflow
    input_ports = (InputPort("ligand", ArtifactKind.POSE_COLLECTION, "ligand_path"),)
    output_ports = (OutputPort("manifest", ArtifactKind.FILE, "manifest"),)


class PairedPathConsumerTool:
    section = "dummy"
    name = "paired-path-consumer"
    config_cls = PairedPathConsumerConfig
    workflow_cls = PairedPathConsumerWorkflow
    output_ports = (OutputPort("manifest", ArtifactKind.FILE, "manifest"),)


class PairedSdfConsumerTool:
    section = "dummy"
    name = "paired-sdf-consumer"
    config_cls = PairedSdfConsumerConfig


class PairedListPathConsumerTool:
    section = "dummy"
    name = "paired-list-path-consumer"
    config_cls = PairedListPathConsumerConfig
    workflow_cls = PairedPathConsumerWorkflow
    output_ports = (OutputPort("manifest", ArtifactKind.FILE, "manifest"),)


class StabilityScoreTool:
    section = "dummy"
    name = "stability-score"
    config_cls = StabilityScoreConfig
    workflow_cls = StabilityScoreWorkflow
    input_ports = (InputPort("ligand", ArtifactKind.POSE_COLLECTION, "ligand_path"),)
    output_ports = (OutputPort("results", ArtifactKind.FILE, "results_json"),)


def _sdf_record(title: str, score: float) -> str:
    return f"""{title}
  test

  1  0  0  0  0  0            999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
M  END
> <dock_score>
{score}

$$$$
"""


def _rdkit_sdf(path: Path, smiles: str, title: str, *, remove_hs: bool) -> Path:
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=11)
    if remove_hs:
        mol = Chem.RemoveHs(mol)
    mol.SetProp("_Name", title)
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(mol)
    finally:
        writer.close()
    return path


def _sdf_atom_counts(path: Path) -> tuple[int, int, int]:
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import rdmolops

    mol = next(mol for mol in Chem.SDMolSupplier(str(path), removeHs=False) if mol is not None)
    hydrogens = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 1)
    return mol.GetNumAtoms(), hydrogens, int(rdmolops.GetFormalCharge(mol))


def test_load_result_for_job_prefers_result_record_json(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "results.json").write_text(
        '{"analysis": {"CompScore": 9.0}}',
        encoding="utf-8",
    )
    Result(
        job_id="job-1",
        tool_name="openbpmd",
        status=JobStatus.COMPLETED,
        metrics={"comp_score": 1.5},
    ).save(results_dir / "result_record.json")
    job = Job(id="job-1", tool_name="openbpmd", run_directory=tmp_path)

    result = load_result_for_job(job)

    assert result is not None
    assert result.metrics["comp_score"] == 1.5


def test_pipeline_output_port_can_expand_optional_manifest_path_collection(tmp_path: Path) -> None:
    complex_a = tmp_path / "pose_0001_complex.pdb"
    complex_b = tmp_path / "pose_0002_complex.pdb"
    complex_a.write_text("END\n", encoding="utf-8")
    complex_b.write_text("END\n", encoding="utf-8")
    manifest = tmp_path / "flexible_complexes_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ligand", "complex_file"])
        writer.writeheader()
        writer.writerow({"ligand": "a", "complex_file": str(complex_a)})
        writer.writerow({"ligand": "a", "complex_file": str(complex_b)})
    result = Result(
        job_id="job-1",
        tool_name="producer",
        status=JobStatus.COMPLETED,
        paths={"flex_manifest": manifest},
    )
    plugin = type(
        "Plugin",
        (),
        {
            "output_ports": (
                OutputPort(
                    "complexes",
                    ArtifactKind.COMPLEX_STRUCTURE,
                    "flex_manifest",
                    path_collection_column="complex_file",
                ),
                OutputPort("missing_optional", ArtifactKind.FILE, "missing", required=False),
            )
        },
    )()
    executor = PipelineExecutor(
        PipelineSpec(stages=[]),
        spec_path=tmp_path / "pipeline.yaml",
    )
    stage = PipelineStageSpec(id="dock", tool="dummy/producer")

    artifacts = executor._artifacts_from_result(stage, result, plugin)

    assert set(artifacts) == {"complexes"}
    assert artifacts["complexes"].path == manifest
    assert artifacts["complexes"].paths == [complex_a, complex_b]
    assert artifacts["complexes"].metadata["path_collection"] is True
    assert artifacts["complexes"].metadata["path_column"] == "complex_file"


def test_pipeline_binds_paired_path_collection_for_scattered_tool(tmp_path: Path) -> None:
    ligand_paths = [tmp_path / "ligand_a.sdf", tmp_path / "ligand_b.sdf"]
    protein_paths = [tmp_path / "protein_a.pdb", tmp_path / "protein_b.pdb"]
    for path in [*ligand_paths, *protein_paths]:
        path.write_text("x\n", encoding="utf-8")
    executor = PipelineExecutor(
        PipelineSpec(stages=[]),
        spec_path=tmp_path / "pipeline.yaml",
    )
    executor.artifacts["select.ligands"] = ArtifactRef(
        id="select.ligands",
        kind=ArtifactKind.POSE_COLLECTION,
        producer_stage_id="select",
        path=tmp_path / "ligands.json",
        paths=ligand_paths,
        metadata={"path_collection": True},
    )
    executor.artifacts["select.proteins"] = ArtifactRef(
        id="select.proteins",
        kind=ArtifactKind.PROTEIN_STRUCTURE,
        producer_stage_id="select",
        path=tmp_path / "proteins.json",
        paths=protein_paths,
        metadata={"path_collection": True},
    )
    stage = PipelineStageSpec.model_validate(
        {
            "id": "abfe",
            "tool": "dummy/paired-path-consumer",
            "inputs": {
                "ligand_sdf": "select.ligands",
                "protein_pdb": "select.proteins",
            },
            "scatter": {"by": "ligand_sdf", "chunk_size": 1},
        }
    )

    raw_config = executor._bind_tool_inputs(
        {},
        stage,
        PairedPathConsumerTool(),
        PairedPathConsumerConfig,
    )
    paired = _paired_scatter_values(
        raw_config,
        scatter_field="ligand_sdf",
        config_cls=PairedPathConsumerConfig,
        shard_count=2,
    )

    assert raw_config["ligand_sdf"] == ligand_paths
    assert raw_config["protein_pdb"] == protein_paths
    assert paired == {"protein_pdb": protein_paths}


def test_pipeline_binds_paired_path_collection_to_list_path_field_for_scattered_tool(tmp_path: Path) -> None:
    complex_paths = [tmp_path / "complex_a.pdb", tmp_path / "complex_b.pdb"]
    ligand_paths = [tmp_path / "ligand_a.sdf", tmp_path / "ligand_b.sdf"]
    for path in [*complex_paths, *ligand_paths]:
        path.write_text("x\n", encoding="utf-8")
    executor = PipelineExecutor(
        PipelineSpec(stages=[]),
        spec_path=tmp_path / "pipeline.yaml",
    )
    executor.artifacts["select.complexes"] = ArtifactRef(
        id="select.complexes",
        kind=ArtifactKind.COMPLEX_STRUCTURE,
        producer_stage_id="select",
        path=tmp_path / "complexes.json",
        paths=complex_paths,
        metadata={"path_collection": True},
    )
    executor.artifacts["select.ligands"] = ArtifactRef(
        id="select.ligands",
        kind=ArtifactKind.POSE_COLLECTION,
        producer_stage_id="select",
        path=tmp_path / "ligands.json",
        paths=ligand_paths,
        metadata={"path_collection": True},
    )
    stage = PipelineStageSpec.model_validate(
        {
            "id": "plain_md",
            "tool": "dummy/paired-list-path-consumer",
            "inputs": {
                "system_pdb_path": "select.complexes",
                "molecule_sdf_paths": "select.ligands",
            },
            "scatter": {"by": "system_pdb_path", "chunk_size": 1},
        }
    )

    raw_config = executor._bind_tool_inputs(
        {},
        stage,
        PairedListPathConsumerTool(),
        PairedListPathConsumerConfig,
    )
    paired = _paired_scatter_values(
        raw_config,
        scatter_field="system_pdb_path",
        config_cls=PairedListPathConsumerConfig,
        shard_count=2,
    )

    assert raw_config["system_pdb_path"] == complex_paths
    assert raw_config["molecule_sdf_paths"] == ligand_paths
    assert paired == {"molecule_sdf_paths": [[ligand_paths[0]], [ligand_paths[1]]]}


@pytest.mark.parametrize(
    ("reducer", "suffix"),
    [("csv", ".csv"), ("tsv", ".tsv"), ("sdf", ".sdf"), ("jsonl", ".jsonl")],
)
@pytest.mark.parametrize("config_cls", [ListConsumerConfig, OptionalListConsumerConfig])
def test_pipeline_binds_merged_file_as_single_list_path(
    tmp_path: Path, reducer: str, suffix: str, config_cls: type[BaseConfig]
) -> None:
    merged_path = tmp_path / f"merged{suffix}"
    chunk_paths = [tmp_path / f"chunk_{index}{suffix}" for index in range(2)]
    for path in [merged_path, *chunk_paths]:
        path.write_text("x\n", encoding="utf-8")
    executor = PipelineExecutor(
        PipelineSpec(stages=[]),
        spec_path=tmp_path / "pipeline.yaml",
    )
    executor.artifacts["prepare.ligands"] = ArtifactRef(
        id="prepare.ligands",
        kind=ArtifactKind.MOLECULE_COLLECTION,
        producer_stage_id="prepare",
        path=merged_path,
        paths=chunk_paths,
        metadata={"reducer": reducer},
    )
    stage = PipelineStageSpec.model_validate(
        {
            "id": "consume",
            "tool": "dummy/list-consumer",
            "inputs": {"ligands": "prepare.ligands"},
        }
    )

    raw_config = executor._bind_tool_inputs(
        {},
        stage,
        ListConsumerTool(),
        config_cls,
    )

    assert raw_config["ligand_paths"] == [merged_path]


@pytest.mark.parametrize("config_cls", [ListConsumerConfig, OptionalListConsumerConfig])
def test_pipeline_binds_path_collection_without_scatter(tmp_path: Path, config_cls: type[BaseConfig]) -> None:
    paths = [tmp_path / "first.sdf", tmp_path / "second.sdf"]
    executor = PipelineExecutor(PipelineSpec(stages=[]))
    executor.artifacts["extract.poses"] = ArtifactRef(
        id="extract.poses", kind=ArtifactKind.POSE_COLLECTION, producer_stage_id="extract",
        path=tmp_path / "manifest.csv", paths=paths, metadata={"path_collection": True})
    stage = PipelineStageSpec(id="consume", tool="dummy/list-consumer", inputs={"ligands": "extract.poses"})
    raw = executor._bind_tool_inputs({}, stage, ListConsumerTool(), config_cls)
    assert config_cls.model_validate(raw).ligand_paths == paths


def test_pipeline_binds_merged_file_to_paired_secondary_path(tmp_path: Path) -> None:
    ligand_paths = [tmp_path / "ligand_a.sdf", tmp_path / "ligand_b.sdf"]
    merged_reference = tmp_path / "merged_reference.sdf"
    reference_chunks = [tmp_path / "reference_a.sdf", tmp_path / "reference_b.sdf"]
    for path in [*ligand_paths, merged_reference, *reference_chunks]:
        path.write_text("x\n", encoding="utf-8")
    executor = PipelineExecutor(
        PipelineSpec(stages=[]),
        spec_path=tmp_path / "pipeline.yaml",
    )
    executor.artifacts["select.ligands"] = ArtifactRef(
        id="select.ligands",
        kind=ArtifactKind.POSE_COLLECTION,
        producer_stage_id="select",
        path=tmp_path / "ligands.json",
        paths=ligand_paths,
        metadata={"path_collection": True},
    )
    executor.artifacts["prepare.reference"] = ArtifactRef(
        id="prepare.reference",
        kind=ArtifactKind.MOLECULE_COLLECTION,
        producer_stage_id="prepare",
        path=merged_reference,
        paths=reference_chunks,
        metadata={"reducer": "sdf"},
    )
    stage = PipelineStageSpec.model_validate(
        {
            "id": "abfe",
            "tool": "dummy/paired-sdf-consumer",
            "inputs": {
                "ligand_sdf": "select.ligands",
                "reference_sdf": "prepare.reference",
            },
            "scatter": {"by": "ligand_sdf", "chunk_size": 1},
        }
    )

    raw_config = executor._bind_tool_inputs(
        {},
        stage,
        PairedSdfConsumerTool(),
        PairedSdfConsumerConfig,
    )
    paired = _paired_scatter_values(
        raw_config,
        scatter_field="ligand_sdf",
        config_cls=PairedSdfConsumerConfig,
        shard_count=2,
    )

    assert raw_config["ligand_sdf"] == ligand_paths
    assert raw_config["reference_sdf"] == merged_reference
    assert paired == {}


def test_pipeline_scatter_reuses_manifest_reduction_paths(tmp_path: Path) -> None:
    chunk_paths = [tmp_path / "chunk_a.sdf", tmp_path / "chunk_b.sdf"]
    for path in chunk_paths:
        path.write_text("x\n$$$$\n", encoding="utf-8")
    manifest_path = tmp_path / "chunks_manifest.json"
    manifest_path.write_text(
        json.dumps({"paths": [str(path) for path in chunk_paths]}),
        encoding="utf-8",
    )
    executor = PipelineExecutor(
        PipelineSpec(stages=[]),
        spec_path=tmp_path / "pipeline.yaml",
    )
    executor.artifacts["prepare.ligands"] = ArtifactRef(
        id="prepare.ligands",
        kind=ArtifactKind.MOLECULE_COLLECTION,
        producer_stage_id="prepare",
        path=manifest_path,
        paths=chunk_paths,
        metadata={"reducer": "manifest"},
    )
    stage = PipelineStageSpec.model_validate(
        {
            "id": "dock",
            "tool": "dummy/shard",
            "inputs": {"ligand_multisdf_path": "prepare.ligands"},
            "scatter": {"by": "ligand_multisdf_path", "chunk_size": 1},
        }
    )

    raw_config = executor._bind_tool_inputs(
        {},
        stage,
        ShardTool(),
        ShardConfig,
    )

    assert raw_config["ligand_multisdf_path"] == chunk_paths


def test_tabular_filter_can_retain_rows_by_ids_table(tmp_path: Path) -> None:
    table_path = tmp_path / "poses.csv"
    ids_path = tmp_path / "ligands.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ligand", "pose_rank", "CNNscore"])
        writer.writeheader()
        writer.writerow({"ligand": "lig-a", "pose_rank": "1", "CNNscore": "0.8"})
        writer.writerow({"ligand": "lig-b", "pose_rank": "1", "CNNscore": "0.9"})
        writer.writerow({"ligand": "lig-a", "pose_rank": "2", "CNNscore": "0.7"})
    with ids_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ligand"])
        writer.writeheader()
        writer.writerow({"ligand": "lig-a"})

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="retain",
        config={
            "id_column": "ligand",
            "group_by": "ligand",
            "sort_by": "CNNscore",
            "ascending": False,
            "top_n_per_group": 1,
        },
        inputs={
            "table": ArtifactRef(
                id="poses",
                kind=ArtifactKind.TABULAR_SCORES,
                producer_stage_id="dock",
                path=table_path,
            ),
            "ids": ArtifactRef(
                id="ids",
                kind=ArtifactKind.TABULAR_SCORES,
                producer_stage_id="score",
                path=ids_path,
            ),
        },
        output_dir=tmp_path / "stage",
    )

    rows = list(csv.DictReader(outputs["filtered_table"].primary_path().open()))
    assert rows == [{"ligand": "lig-a", "pose_rank": "1", "CNNscore": "0.8"}]


def test_pipeline_chains_tool_outputs_and_builtin_filter(monkeypatch, tmp_path: Path) -> None:
    def fake_get_tool(section: str, name: str):
        tools = {
            ("dummy", "producer"): ProducerTool(),
            ("dummy", "consumer"): ConsumerTool(),
        }
        plugin = tools[(section, name)]
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "chain",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/producer",
                    "config": {"output_rows": 4},
                    "outputs": {"scores": "scores_csv"},
                },
                {
                    "id": "filter",
                    "type": "filter.tabular",
                    "inputs": {"table": "dock.scores"},
                    "config": {
                        "derive": {"ligand_efficiency": "score / heavy_atom_count"},
                        "sort_by": "ligand_efficiency",
                        "ascending": True,
                        "top_n": 2,
                    },
                },
                {
                    "id": "consume",
                    "tool": "dummy/consumer",
                    "inputs": {"scores": "filter.filtered_table"},
                    "outputs": {"scores": "scores_csv"},
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    filtered = result.artifacts["filter.filtered_table"].primary_path()
    rows = list(csv.DictReader(filtered.open("r", encoding="utf-8")))
    assert len(rows) == 2
    assert "ligand_efficiency" in rows[0]
    assert result.stage_jobs["consume"][0].status == JobStatus.COMPLETED


def test_pipeline_filter_tabular_raw_tsv_source_feeds_downstream(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_get_tool(section: str, name: str):
        plugin = ConsumerTool()
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)

    # A raw REINVENT-style TSV export placed next to the (implicit) spec dir.
    spec_dir = tmp_path / "spec"
    spec_dir.mkdir()
    raw_export = spec_dir / "reinvent_export.tsv"
    with raw_export.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["Structure [idcode]", "Name", "Score"])
        writer.writerow(["idc_a", "mol-a", "0.90"])
        writer.writerow(["idc_b", "mol-b", "0.40"])
        writer.writerow(["idc_c", "mol-c", "0.80"])

    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "raw-tsv-source",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "score_filter",
                    "type": "filter.tabular",
                    "config": {
                        "input_path": "reinvent_export.tsv",
                        "output_name": "prefiltered.tsv",
                        "filters": [{"column": "Score", "op": ">=", "value": 0.75}],
                    },
                },
                {
                    "id": "ligprep",
                    "tool": "dummy/consumer",
                    "inputs": {"scores": "score_filter.filtered_table"},
                    "outputs": {"scores": "scores_csv"},
                },
            ],
        }
    )

    # spec_path drives base_dir used to resolve the relative input_path.
    result = PipelineExecutor(spec, spec_path=spec_dir / "pipeline.yaml").run()

    filtered = result.artifacts["score_filter.filtered_table"].primary_path()
    assert filtered.suffix == ".tsv"
    raw = filtered.read_text(encoding="utf-8")
    assert "\t" in raw and "," not in raw
    rows = list(csv.DictReader(filtered.open("r", encoding="utf-8"), delimiter="\t"))
    assert [row["Name"] for row in rows] == ["mol-a", "mol-c"]
    assert all("Structure [idcode]" in row for row in rows)
    assert result.stage_jobs["ligprep"][0].status == JobStatus.COMPLETED


def test_pipeline_binds_multi_path_artifact_to_list_config_field(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_get_tool(section: str, name: str):
        tools = {
            ("dummy", "producer"): ProducerTool(),
            ("dummy", "list-consumer"): ListConsumerTool(),
        }
        plugin = tools[(section, name)]
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "list-binding",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/producer",
                    "config": {"output_rows": 3},
                    "outputs": {"scores": "scores_csv", "poses": "poses_dir"},
                },
                {
                    "id": "filter",
                    "type": "filter.tabular",
                    "inputs": {"table": "dock.scores"},
                    "config": {"sort_by": "score", "ascending": True, "top_n": 2},
                },
                {
                    "id": "retain",
                    "type": "filter.molecules",
                    "inputs": {"molecules": "dock.poses", "ids": "filter.filtered_table"},
                    "config": {"id_column": "ligand_id"},
                },
                {
                    "id": "consume",
                    "tool": "dummy/list-consumer",
                    "inputs": {"ligands": "retain.molecules"},
                    "outputs": {"manifest": "manifest"},
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    manifest = result.artifacts["consume.manifest"].primary_path()
    retained_paths = [line for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    assert len(retained_paths) == 2
    assert all(Path(path).suffix == ".sdf" for path in retained_paths)
    assert all(Path(path).read_text(encoding="utf-8").count("$$$$") == 1 for path in retained_paths)


def test_pipeline_filter_molecules_uses_pose_file_paths_when_available(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_get_tool(section: str, name: str):
        tools = {
            ("dummy", "producer"): ProducerTool(),
            ("dummy", "exact-file-consumer"): ExactFileConsumerTool(),
        }
        plugin = tools[(section, name)]
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "path-column-binding",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/producer",
                    "config": {"output_rows": 3},
                    "outputs": {"scores": "scores_csv", "poses": "poses_dir"},
                },
                {
                    "id": "filter",
                    "type": "filter.tabular",
                    "inputs": {"table": "dock.scores"},
                    "config": {"sort_by": "score", "ascending": True, "top_n": 2},
                },
                {
                    "id": "retain",
                    "type": "filter.molecules",
                    "inputs": {"molecules": "dock.poses", "ids": "filter.filtered_table"},
                    "config": {"id_column": "ligand_id", "path_column": "pose_file"},
                },
                {
                    "id": "consume",
                    "tool": "dummy/exact-file-consumer",
                    "inputs": {"ligands": "retain.molecules"},
                    "outputs": {"manifest": "manifest"},
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    manifest = result.artifacts["consume.manifest"].primary_path()
    retained_paths = [Path(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    assert len(retained_paths) == 2
    assert all(path.name in {"mol-0.sdf", "mol-1.sdf"} for path in retained_paths)


def test_molecule_filter_normalizes_short_sdf_headers(tmp_path: Path) -> None:
    source = tmp_path / "poses.sdf"
    output = tmp_path / "filtered.sdf"
    source.write_text(
        """mol-a

  1  0  0  0  0  0            999 V2000
    0.0 0.0 0.0 C 0 0 0 0 0
M  END
> <ligand_id>
mol-a

$$$$
mol-b

  1  0  0  0  0  0            999 V2000
    1.0 0.0 0.0 C 0 0 0 0 0
M  END
> <ligand_id>
mol-b

$$$$
""",
        encoding="utf-8",
    )

    retained = _filter_sdf_records(
        source,
        output,
        {"mol-a"},
        id_column="ligand_id",
    )

    lines = output.read_text(encoding="utf-8").splitlines()
    assert retained == 1
    assert lines[:4] == [
        "mol-a",
        "",
        "",
        "  1  0  0  0  0  0            999 V2000",
    ]


def test_tabular_filter_supports_top_n_per_group(monkeypatch, tmp_path: Path) -> None:
    def fake_get_tool(section: str, name: str):
        plugin = MultiPoseProducerTool()
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "group-filter",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/multipose-producer",
                    "outputs": {"scores": "scores_csv"},
                },
                {
                    "id": "filter",
                    "type": "filter.tabular",
                    "inputs": {"table": "dock.scores"},
                    "config": {
                        "sort_by": "best_score",
                        "ascending": True,
                        "group_by": "ligand",
                        "top_n_per_group": 1,
                    },
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    rows = list(csv.DictReader(result.artifacts["filter.filtered_table"].primary_path().open()))
    assert [row["ligand"] for row in rows] == ["lig-a", "lig-b"]


def test_pose_extractor_emits_manifest_and_single_pose_paths(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_get_tool(section: str, name: str):
        tools = {
            ("dummy", "multipose-producer"): MultiPoseProducerTool(),
            ("dummy", "list-consumer"): ListConsumerTool(),
        }
        plugin = tools[(section, name)]
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "pose-extract",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/multipose-producer",
                    "outputs": {
                        "scores": "scores_csv",
                        "poses": {"path": "poses_sdf", "kind": "pose_collection"},
                    },
                },
                {
                    "id": "extract",
                    "type": "poses.extract",
                    "inputs": {"poses": "dock.poses", "table": "dock.scores"},
                    "config": {
                        "score_column": "dock_score",
                        "sort_by": "dock_score",
                        "ascending": True,
                        "top_n_per_ligand": 2,
                    },
                },
                {
                    "id": "consume",
                    "tool": "dummy/list-consumer",
                    "inputs": {"ligands": "extract.poses"},
                    "outputs": {"manifest": "manifest"},
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    rows = list(csv.DictReader(result.artifacts["extract.manifest"].primary_path().open()))
    assert [row["ligand"] for row in rows] == ["lig-a", "lig-b", "lig-a"]
    assert [row["dock_score"] for row in rows] == ["-9.0", "-8.0", "-7.0"]
    pose_paths = result.artifacts["extract.poses"].paths
    assert len(pose_paths) == 3
    assert all(path.read_text(encoding="utf-8").count("$$$$") == 1 for path in pose_paths)
    manifest = result.artifacts["consume.manifest"].primary_path()
    assert len(manifest.read_text(encoding="utf-8").splitlines()) == 3


def test_pose_extractor_reads_sdfgz_sources(tmp_path: Path) -> None:
    source = tmp_path / "poses.sdfgz"
    with gzip.open(source, "wt", encoding="utf-8") as handle:
        handle.write(_sdf_record("lig-a", -9.0) + _sdf_record("lig-a", -7.0))

    outputs = run_builtin_stage(
        stage_id="extract",
        stage_type="poses.extract",
        config={"score_column": "dock_score", "top_n_per_ligand": 2},
        inputs={
            "poses": ArtifactRef(
                id="dock.poses",
                kind=ArtifactKind.POSE_COLLECTION,
                producer_stage_id="dock",
                path=source,
            )
        },
        output_dir=tmp_path / "results",
    )

    rows = list(csv.DictReader(outputs["manifest"].primary_path().open()))
    assert [row["dock_score"] for row in rows] == ["-9.0", "-7.0"]
    assert len(outputs["poses"].paths) == 2
    assert all(path.suffix == ".sdf" for path in outputs["poses"].paths)


def test_path_collection_scatter_submits_one_job_per_pose_path(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_get_tool(section: str, name: str):
        tools = {
            ("dummy", "multipose-producer"): MultiPoseProducerTool(),
            ("dummy", "pose-path-consumer"): PosePathConsumerTool(),
        }
        plugin = tools[(section, name)]
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "pose-scatter",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/multipose-producer",
                    "outputs": {
                        "scores": "scores_csv",
                        "poses": {"path": "poses_sdf", "kind": "pose_collection"},
                    },
                },
                {
                    "id": "extract",
                    "type": "poses.extract",
                    "inputs": {"poses": "dock.poses"},
                    "config": {"top_n_per_ligand": 2},
                },
                {
                    "id": "consume",
                    "tool": "dummy/pose-path-consumer",
                    "inputs": {"ligand": "extract.poses"},
                    "scatter": {"by": "ligand_path", "chunk_size": 1},
                    "outputs": {"manifest": "manifest"},
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    assert len(result.stage_jobs["consume"]) == 3
    assert all(job.status == JobStatus.COMPLETED for job in result.stage_jobs["consume"])
    reduced_manifest = result.artifacts["consume.manifest"]
    assert reduced_manifest.metadata["reducer"] == "manifest"
    assert len(reduced_manifest.paths) == 3


def test_results_collect_reads_metrics_and_provenance(tmp_path: Path) -> None:
    result_paths: list[Path] = []
    for index, score in enumerate([3.0, 1.0], start=1):
        results_dir = tmp_path / f"job-{index}" / "results"
        results_dir.mkdir(parents=True)
        result_path = results_dir / "results.json"
        Result(
            job_id=f"job-{index}",
            tool_name="stability",
            status=JobStatus.COMPLETED,
            metrics={"comp_score": score},
        ).save(result_path)
        result_paths.append(result_path)
    provenance = tmp_path / "scatter_manifest.csv"
    with provenance.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ligand", "pose_id", "pose_file"])
        writer.writeheader()
        writer.writerow({"ligand": "lig-a", "pose_id": "lig-a__pose_0001", "pose_file": "a.sdf"})
        writer.writerow({"ligand": "lig-a", "pose_id": "lig-a__pose_0002", "pose_file": "b.sdf"})

    outputs = run_builtin_stage(
        stage_id="collect",
        stage_type="results.collect",
        config={"metrics": {"comp_score": "metrics.comp_score"}},
        inputs={
            "results": ArtifactRef(
                id="score.results",
                kind=ArtifactKind.FILE,
                producer_stage_id="score",
                paths=result_paths,
                metadata={"scatter_manifest": str(provenance)},
            )
        },
        output_dir=tmp_path / "collect",
    )

    rows = list(csv.DictReader(outputs["table"].primary_path().open()))
    assert [row["pose_id"] for row in rows] == ["lig-a__pose_0001", "lig-a__pose_0002"]
    assert [row["comp_score"] for row in rows] == ["3", "1"]


def test_results_collect_expands_chunked_shard_provenance(tmp_path: Path) -> None:
    results_dir = tmp_path / "job-1" / "results"
    results_dir.mkdir(parents=True)
    result_path = results_dir / "results.json"
    Result(
        job_id="job-1",
        tool_name="stability",
        status=JobStatus.COMPLETED,
        metrics={"comp_score": 4.0},
    ).save(result_path)
    provenance = tmp_path / "scatter_manifest.csv"
    with provenance.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["shard_index", "ligand", "pose_id"])
        writer.writeheader()
        writer.writerow({"shard_index": "0", "ligand": "lig-a", "pose_id": "pose-a"})
        writer.writerow({"shard_index": "0", "ligand": "lig-b", "pose_id": "pose-b"})

    outputs = run_builtin_stage(
        stage_id="collect",
        stage_type="results.collect",
        config={"metrics": {"comp_score": "metrics.comp_score"}},
        inputs={
            "results": ArtifactRef(
                id="score.results",
                kind=ArtifactKind.FILE,
                producer_stage_id="score",
                paths=[result_path],
                metadata={"scatter_manifest": str(provenance)},
            )
        },
        output_dir=tmp_path / "collect",
    )

    rows = list(csv.DictReader(outputs["table"].primary_path().open()))
    assert [row["pose_id"] for row in rows] == ["pose-a", "pose-b"]
    assert [row["comp_score"] for row in rows] == ["4", "4"]


def test_pipeline_collects_stability_scores_per_pose_and_selects_best_per_ligand(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_get_tool(section: str, name: str):
        tools = {
            ("dummy", "multipose-producer"): MultiPoseProducerTool(),
            ("dummy", "stability-score"): StabilityScoreTool(),
        }
        plugin = tools[(section, name)]
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "stability-select",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/multipose-producer",
                    "outputs": {
                        "scores": "scores_csv",
                        "poses": {"path": "poses_sdf", "kind": "pose_collection"},
                    },
                },
                {
                    "id": "extract",
                    "type": "poses.extract",
                    "inputs": {"poses": "dock.poses"},
                    "config": {"top_n_per_ligand": 2},
                },
                {
                    "id": "score",
                    "tool": "dummy/stability-score",
                    "inputs": {"ligand": "extract.poses"},
                    "scatter": {"by": "ligand_path", "chunk_size": 1},
                    "outputs": {"results": "results_json"},
                },
                {
                    "id": "collect",
                    "type": "results.collect",
                    "inputs": {"results": "score.results"},
                    "config": {"metrics": {"comp_score": "metrics.comp_score"}},
                },
                {
                    "id": "best_per_ligand",
                    "type": "filter.tabular",
                    "inputs": {"table": "collect.table"},
                    "config": {
                        "sort_by": "comp_score",
                        "ascending": True,
                        "group_by": "ligand",
                        "top_n_per_group": 1,
                    },
                },
                {
                    "id": "retain",
                    "type": "filter.molecules",
                    "inputs": {
                        "molecules": "extract.poses",
                        "ids": "best_per_ligand.filtered_table",
                    },
                    "config": {"id_column": "pose_id", "path_column": "pose_file"},
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    collected = list(csv.DictReader(result.artifacts["collect.table"].primary_path().open()))
    assert [row["pose_id"] for row in collected] == [
        "lig-a__pose_0001",
        "lig-a__pose_0002",
        "lig-b__pose_0001",
    ]
    selected = list(
        csv.DictReader(result.artifacts["best_per_ligand.filtered_table"].primary_path().open())
    )
    assert [row["pose_id"] for row in selected] == ["lig-a__pose_0002", "lig-b__pose_0001"]
    assert [row["comp_score"] for row in selected] == ["1", "2"]
    assert len(result.artifacts["retain.molecules"].paths) == 2


def test_molecule_hydrogenate_adds_explicit_hydrogens(tmp_path: Path) -> None:
    source = _rdkit_sdf(tmp_path / "pose.sdf", "CC", "ethane", remove_hs=True)

    outputs = run_builtin_stage(
        stage_id="hydrogenate",
        stage_type="molecules.hydrogenate",
        config={},
        inputs={
            "molecules": ArtifactRef(
                id="extract.poses",
                kind=ArtifactKind.POSE_COLLECTION,
                producer_stage_id="extract",
                path=source,
            )
        },
        output_dir=tmp_path / "results",
    )

    assert len(outputs["molecules"].paths) == 1
    _atoms, hydrogens, charge = _sdf_atom_counts(outputs["molecules"].paths[0])
    assert hydrogens == 6
    assert charge == 0
    rows = list(csv.DictReader(outputs["manifest"].primary_path().open()))
    assert rows[0]["hydrogens_before"] == "0"
    assert rows[0]["hydrogens_after"] == "6"


def test_molecule_hydrogenate_uses_template_to_preserve_protonation(tmp_path: Path) -> None:
    pose = _rdkit_sdf(tmp_path / "pose.sdf", "CN", "lig-a", remove_hs=True)
    template = _rdkit_sdf(tmp_path / "template.sdf", "C[NH3+]", "lig-a", remove_hs=False)

    outputs = run_builtin_stage(
        stage_id="hydrogenate",
        stage_type="molecules.hydrogenate",
        config={"on_template_failure": "fail"},
        inputs={
            "molecules": ArtifactRef(
                id="extract.poses",
                kind=ArtifactKind.POSE_COLLECTION,
                producer_stage_id="extract",
                path=pose,
            ),
            "templates": ArtifactRef(
                id="input.templates",
                kind=ArtifactKind.MOLECULE_COLLECTION,
                producer_stage_id="input",
                path=template,
            ),
        },
        output_dir=tmp_path / "results",
    )

    _atoms, hydrogens, charge = _sdf_atom_counts(outputs["molecules"].paths[0])
    assert hydrogens == 6
    assert charge == 1
    rows = list(csv.DictReader(outputs["manifest"].primary_path().open()))
    assert rows[0]["template_status"] == "used"


def test_molecule_hydrogenate_processes_multirecord_sdf(tmp_path: Path) -> None:
    mol_a = _rdkit_sdf(tmp_path / "a.sdf", "CC", "lig-a", remove_hs=True).read_text(
        encoding="utf-8"
    )
    mol_b = _rdkit_sdf(tmp_path / "b.sdf", "CO", "lig-b", remove_hs=True).read_text(
        encoding="utf-8"
    )
    multi = tmp_path / "multi.sdf"
    multi.write_text(mol_a + mol_b, encoding="utf-8")

    outputs = run_builtin_stage(
        stage_id="hydrogenate",
        stage_type="molecules.hydrogenate",
        config={},
        inputs={
            "molecules": ArtifactRef(
                id="poses",
                kind=ArtifactKind.POSE_COLLECTION,
                producer_stage_id="dock",
                path=multi,
            )
        },
        output_dir=tmp_path / "results",
    )

    assert len(outputs["molecules"].paths) == 2
    assert all(_sdf_atom_counts(path)[1] > 0 for path in outputs["molecules"].paths)


def test_pipeline_hydrogenate_repairs_only_selected_pose_paths(
    monkeypatch, tmp_path: Path
) -> None:
    pytest.importorskip("rdkit")

    def fake_get_tool(section: str, name: str):
        tools = {
            ("dummy", "multipose-producer"): MultiPoseProducerTool(),
            ("dummy", "list-consumer"): ListConsumerTool(),
        }
        plugin = tools[(section, name)]
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "hydrogenate-selected",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/multipose-producer",
                    "outputs": {
                        "scores": "scores_csv",
                        "poses": {"path": "poses_sdf", "kind": "pose_collection"},
                    },
                },
                {
                    "id": "extract",
                    "type": "poses.extract",
                    "inputs": {"poses": "dock.poses"},
                    "config": {"top_n_per_ligand": 1},
                },
                {
                    "id": "hydrogenate",
                    "type": "molecules.hydrogenate",
                    "inputs": {"molecules": "extract.poses"},
                },
                {
                    "id": "consume",
                    "tool": "dummy/list-consumer",
                    "inputs": {"ligands": "hydrogenate.molecules"},
                    "outputs": {"manifest": "manifest"},
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    assert len(result.artifacts["extract.poses"].paths) == 2
    assert len(result.artifacts["hydrogenate.molecules"].paths) == 2
    manifest = result.artifacts["consume.manifest"].primary_path()
    assert len(manifest.read_text(encoding="utf-8").splitlines()) == 2


def test_pipeline_scatter_sdf_and_reduce_csv(monkeypatch, tmp_path: Path) -> None:
    def fake_get_tool(section: str, name: str):
        assert (section, name) == ("dummy", "shard")
        plugin = ShardTool()
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    sdf_path = tmp_path / "ligands.sdf"
    sdf_path.write_text(
        "mol1\n  x\n$$$$\nmol2\n  x\n$$$$\nmol3\n  x\n$$$$\n",
        encoding="utf-8",
    )
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "scatter",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/shard",
                    "config": {"ligand_multisdf_path": sdf_path},
                    "scatter": {"by": "ligand_multisdf_path", "chunk_size": 1},
                    "outputs": {"scores": "scores_csv"},
                }
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    assert len(result.stage_jobs["dock"]) == 3
    merged = result.artifacts["dock.scores"].primary_path()
    rows = list(csv.DictReader(merged.open("r", encoding="utf-8")))
    assert len(rows) == 3


@pytest.mark.parametrize("scatter", [{"chunk_size": 4}, {"chunks": 2}])
def test_pipeline_split_contract_chunks_multiple_tsv_inputs(
    monkeypatch, tmp_path: Path, scatter: dict[str, int]
) -> None:
    def fake_get_tool(section: str, name: str):
        assert (section, name) == ("dummy", "contract-shard")
        plugin = ContractShardTool()
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    input_a = tmp_path / "input_a.tsv"
    input_a.write_text(
        "ID\tStructure\nA1\tCCO\nA2\tCCN\nA3\tCCC\n",
        encoding="utf-8",
    )
    input_b = tmp_path / "input_b.tsv"
    input_b.write_text("ID\tStructure\nB1\tCO\nB2\tCN\n", encoding="utf-8")
    query_a = tmp_path / "query_a.sdf"
    query_a.write_text("query-a\n$$$$\n", encoding="utf-8")
    query_b = tmp_path / "query_b.sdf"
    query_b.write_text("query-b\n$$$$\n", encoding="utf-8")
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "contract-scatter",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "prepare",
                    "tool": "dummy/contract-shard",
                    "config": {
                        "input_files": [
                            {"path": input_a, "reference_query_sdf": query_a},
                            {"path": input_b, "reference_query_sdf": query_b},
                        ]
                    },
                    "scatter": {"by": "input_files", **scatter},
                }
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    assert len(result.stage_jobs["prepare"]) == 2
    merged_input = result.artifacts["prepare.merged_input"]
    with merged_input.primary_path().open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["ID"] for row in rows] == ["A1", "A2", "A3", "B1", "B2"]
    assert merged_input.metadata["reducer"] == "tsv"
    assert len(merged_input.paths) == 2

    prepared = result.artifacts["prepare.prepared_output"]
    assert prepared.primary_path().read_text(encoding="utf-8").count("$$$$") == 5
    assert prepared.metadata["reducer"] == "sdf"

    config_manifest = result.artifacts["prepare.config"]
    assert config_manifest.metadata["reducer"] == "manifest"
    shard_configs = [json.loads(path.read_text(encoding="utf-8")) for path in config_manifest.paths]
    expected_first_references = (
        [str(query_a), str(query_b)] if "chunk_size" in scatter else [str(query_a)]
    )
    assert shard_configs[0]["references"] == expected_first_references
    assert shard_configs[1]["references"] == [str(query_b)]


def test_downstream_scatter_consumes_merged_sdf_not_upstream_chunks(
    monkeypatch, tmp_path: Path
) -> None:
    """A scattered stage merges its shards; the next scattered stage must re-split
    the merged SDF rather than re-using the upstream chunk shards."""

    def fake_get_tool(section: str, name: str):
        tools = {
            ("dummy", "contract-shard"): ContractShardTool(),
            ("dummy", "shard"): ShardTool(),
        }
        plugin = tools[(section, name)]
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    input_a = tmp_path / "input_a.tsv"
    input_a.write_text("ID\tStructure\nA1\tCCO\nA2\tCCN\nA3\tCCC\n", encoding="utf-8")
    input_b = tmp_path / "input_b.tsv"
    input_b.write_text("ID\tStructure\nB1\tCO\nB2\tCN\n", encoding="utf-8")
    query_a = tmp_path / "query_a.sdf"
    query_a.write_text("query-a\n$$$$\n", encoding="utf-8")
    query_b = tmp_path / "query_b.sdf"
    query_b.write_text("query-b\n$$$$\n", encoding="utf-8")
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "merged-downstream-scatter",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "prepare",
                    "tool": "dummy/contract-shard",
                    "config": {
                        "input_files": [
                            {"path": input_a, "reference_query_sdf": query_a},
                            {"path": input_b, "reference_query_sdf": query_b},
                        ]
                    },
                    # 5 rows -> 2 upstream chunks (3 + 2).
                    "scatter": {"by": "input_files", "chunk_size": 3},
                },
                {
                    "id": "dock",
                    "tool": "dummy/shard",
                    "inputs": {"ligand_multisdf_path": "prepare.prepared_output"},
                    # Re-split the merged 5-record SDF into 2-record shards -> 3 jobs.
                    "scatter": {"by": "ligand_multisdf_path", "chunk_size": 2},
                    "outputs": {"scores": "scores_csv"},
                },
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    prepared = result.artifacts["prepare.prepared_output"]
    assert prepared.metadata["reducer"] == "sdf"
    assert prepared.primary_path().read_text(encoding="utf-8").count("$$$$") == 5

    # Downstream re-split the merged SDF (5 records / 2 per shard = 3 jobs),
    # NOT the two upstream chunk shards (which would have produced 2 jobs).
    assert len(result.stage_jobs["dock"]) == 3
    merged_scores = result.artifacts["dock.scores"].primary_path()
    rows = list(csv.DictReader(merged_scores.open("r", encoding="utf-8")))
    assert len(rows) == 5


def test_pipeline_scatter_submits_all_shards_before_waiting(monkeypatch, tmp_path: Path) -> None:
    def fake_get_tool(section: str, name: str):
        assert (section, name) == ("dummy", "shard")
        plugin = ShardTool()
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": plugin.workflow_cls,
                "plugin": plugin,
            },
        )()

    events: list[str] = []

    def fake_submit_workflow(
        workflow,
        cfg,
        *,
        prepared_job_callback=None,
        **_kwargs,
    ):
        del workflow
        assert _kwargs["backend_name"] == "slurm"
        assert _kwargs["input_ports"] == ShardTool.input_ports
        index = len([event for event in events if event.startswith("submit:")])
        job = Job(
            id=f"shard-{index}",
            tool_name="shard-producer",
            backend="slurm",
            run_directory=Path(cfg.run_directory),
        )
        if prepared_job_callback is not None:
            prepared_job_callback(job)
        events.append(f"submit:{job.id}")
        return job

    def fake_wait(self, job: Job) -> None:
        events.append(f"wait:{job.id}")
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        scores_csv = results_dir / "scores.csv"
        with scores_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["ligand_id", "score"])
            writer.writeheader()
            writer.writerow({"ligand_id": job.id, "score": 0})
        Result(
            job_id=job.id,
            tool_name=job.tool_name,
            status=JobStatus.COMPLETED,
            paths={"scores_csv": scores_csv},
        ).save(results_dir / "results.json")

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    monkeypatch.setattr("caddforge.pipeline.executor.submit_workflow", fake_submit_workflow)
    monkeypatch.setattr("caddforge.pipeline.executor.PipelineExecutor._wait_for_job", fake_wait)

    sdf_path = tmp_path / "ligands.sdf"
    sdf_path.write_text(
        "mol1\n  x\n$$$$\nmol2\n  x\n$$$$\nmol3\n  x\n$$$$\n",
        encoding="utf-8",
    )
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "scatter",
            "defaults": {
                "backend": "slurm",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "dock",
                    "tool": "dummy/shard",
                    "config": {"ligand_multisdf_path": sdf_path},
                    "scatter": {"by": "ligand_multisdf_path", "chunk_size": 1},
                    "outputs": {"scores": "scores_csv"},
                }
            ],
        }
    )

    PipelineExecutor(spec).run()

    assert events[:3] == ["submit:shard-0", "submit:shard-1", "submit:shard-2"]
    assert events[3:] == ["wait:shard-0", "wait:shard-1", "wait:shard-2"]


def test_pipeline_parent_job_uses_configured_job_name(tmp_path: Path) -> None:
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "named",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
                "job_name": "my-pipeline",
            },
            "stages": [],
        }
    )

    executor = PipelineExecutor(spec)

    assert executor.pipeline_job.metadata["job_name"] == "my-pipeline"


def test_pipeline_parent_job_generates_job_name(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "caddforge.pipeline.executor.generate_default_job_name",
        lambda: "random-pet-name",
    )
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "generated",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [],
        }
    )

    executor = PipelineExecutor(spec)

    assert executor.pipeline_job.metadata["job_name"] == "random-pet-name"
    assert executor.spec.defaults.job_name == "random-pet-name"
