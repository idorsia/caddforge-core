"""Offline scheduler acceptance and allocated-controller regression tests."""
import json
from pathlib import Path
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core import Job, Result, JobStatus
from caddforge.core.tool import ToolSpec
from caddforge.core.artifacts import SplitContract
from caddforge.core.backends.slurm import SlurmBackend


class Config(BaseConfig):
    items: list[int] = [1, 2, 3]


class Workflow:
    section = 'synthetic'
    tool_name = 'chunks'
    def __init__(self, config): self.config = config
    def prepare_job(self): return Job(uuid4().hex, self.tool_name, run_directory=self.config.run_directory)
    def run(self, job, context=None): return Result(job.id, job.tool_name, JobStatus.COMPLETED, {'count': len(self.config.items)})


def prepare(cfg, directory, options):
    for item in cfg.items:
        yield cfg.model_copy(update={'items': [item]})


def collect(parent, cfg, children):
    from caddforge.core.execution import load_result_for_job
    out = Path(parent.run_directory) / 'results/count.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    count = sum(load_result_for_job(child).metrics['count'] for child in children)
    out.write_text(json.dumps({'count': count}))
    return Result(parent.id, parent.tool_name, JobStatus.COMPLETED, {'count': count}, {'count': out})


class Plugin:
    input_ports = ()
    output_ports = ()
    split_contracts = (SplitContract('items', prepare=prepare, collect=collect),)


def test_cli_returns_after_graph_ack_and_workers_finish_without_submitter(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    import caddforge.cli.main as cli
    import caddforge.plugins as plugins
    from caddforge.core.backends.slurm_runner import run_payload
    from caddforge.core.execution import load_result_for_job
    from caddforge.core.job_registry import list_jobs
    spec = ToolSpec('synthetic', 'chunks', Config, Workflow, Plugin())
    monkeypatch.setattr(cli, 'get_tool', lambda *a: spec)
    monkeypatch.setattr(plugins, 'get_tool', lambda *a: spec)
    monkeypatch.setattr(SlurmBackend, '_assert_slurm_available', lambda *a: None)
    monkeypatch.setattr('caddforge.core.backends.slurm.shutil.which', lambda *a: None)
    scripts = []
    def submit(backend, script, root):
        scripts.append(script)
        return str(100 + len(scripts))
    monkeypatch.setattr(SlurmBackend, '_submit_script', submit)
    cfg = Config(backend='slurm', registry_path=tmp_path/'registry.sqlite', run_directory=tmp_path/'parent',
        distribution={'enabled': True, 'chunk_size': 1})
    path = tmp_path/'config.json'; path.write_text(cfg.model_dump_json())
    result = CliRunner().invoke(cli.app, ['run', 'synthetic', 'chunks', '--config', str(path)])
    assert result.exit_code == 0, result.output
    parent = next(job for job in list_jobs(registry_path=cfg.registry_path) if job.tool_name == 'chunks' and not job.metadata.get('parent_job_id'))
    assert parent.backend == 'slurm' and parent.tool_name == 'chunks'
    assert len(scripts) == 2  # one array, then the all-done parent collector
    assert '--dependency=afterany:' not in scripts[0].read_text()
    assert load_result_for_job(parent) is None
    import os, subprocess, sys
    payloads = [*sorted((Path(parent.run_directory)/'tasks').glob('*/slurm_payload.pkl')),
                Path(parent.run_directory)/'slurm_payload.pkl']
    for index, payload in enumerate(payloads):
        environment = {**os.environ, 'SLURM_JOB_ID': str(999 + index),
            'CADD_FORGE_SCRATCH_DIR': str(tmp_path/f'worker-{index}'),
            'PYTHONPATH': str(Path(__file__).parent) + os.pathsep + os.environ.get('PYTHONPATH', '')}
        subprocess.run([sys.executable, '-m', 'caddforge.core.backends.slurm_runner',
                        '--payload', str(payload)], env=environment, check=True,
                       capture_output=True, text=True, timeout=30)
    assert load_result_for_job(parent).metrics['count'] == 3


def test_allocated_family_never_opens_sqlite_and_reconciles_later(tmp_path, monkeypatch):
    from caddforge.core.execution_family import execution_family, reconcile_family
    from caddforge.core.job_registry import record_job, get_job, get_job_tree
    parent = Job('root', 'run', run_directory=tmp_path)
    parent.save_metadata(tmp_path/'metadata.json')
    record_job(parent, registry_path=tmp_path/'registry.sqlite')
    child = Job('child', 'tool', run_directory=tmp_path/'child', metadata={'parent_job_id': 'root'})
    Path(child.run_directory).mkdir(); child.save_metadata(Path(child.run_directory)/'metadata.json')
    with monkeypatch.context() as isolated:
        isolated.setenv('CADD_FORGE_REGISTRY_DISABLED', '1')
        isolated.setattr('caddforge.core.job_registry._connect', lambda *a: (_ for _ in ()).throw(AssertionError('SQLite in worker')))
        with execution_family(tmp_path):
            record_job(parent); record_job(child)
            assert get_job('child').id == 'child'
            assert len(get_job_tree('root')) == 2
    reconcile_family(parent, tmp_path/'registry.sqlite')
    assert get_job('child', registry_path=tmp_path/'registry.sqlite').metadata['parent_job_id'] == 'root'


def test_cluster_pipeline_survives_without_central_registry(tmp_path, monkeypatch):
    from test_pipeline_workflow import fixture
    from caddforge.core.execution_family import CURRENT, reconcile_family
    from caddforge.core.runtime_context import context_from_job, local_runtime_context
    from caddforge.core.lifecycle import execute_job
    from caddforge.core.backends.slurm import SlurmJobHandle
    from caddforge.core.job_registry import get_job_tree
    import caddforge.pipeline.workflow as pipeline
    cfg, workflow = fixture(tmp_path, monkeypatch)
    from caddforge.pipeline.spec import PipelineStageSpec
    (tmp_path / 'input.txt').write_text('score\n3\n1\n')
    for stage in cfg.pipeline.stages:
        stage.config = {**(stage.config or {}), 'backend': 'slurm'}
    cfg.pipeline.stages[1].inputs['source'] = 'select.filtered_table'
    cfg.pipeline.stages.insert(1, PipelineStageSpec(id='select', type='filter.tabular',
        inputs={'table': 'prepare.copy'}, config={'sort_by': 'score', 'top_n': 1}))
    workflow.normalize_submission(submission_cwd=tmp_path)
    assert cfg.backend == 'slurm'
    parent = workflow.prepare_job()
    (tmp_path / 'input.txt').unlink()  # submission inputs are independently retained
    requests = []
    def submit(science, config, **kw):
        requests.append(config.backend)
        child = science.prepare_job(); child.backend = 'slurm'
        kw['prepared_job_callback'](child)
        token = CURRENT.set(None)  # scientific workers get no coordinator authority
        try:
            execute_job(child, science.run, local_runtime_context(child))
        finally:
            CURRENT.reset(token)
        return child
    monkeypatch.setattr(pipeline, 'submit_workflow', submit)
    monkeypatch.setattr('caddforge.core.runtime_helpers.slurm_cli_availability', lambda: (True, []))
    context = context_from_job(parent, allocated_runtime=True, scratch_dir=tmp_path/'scratch')
    with monkeypatch.context() as worker:
        worker.setenv('CADD_FORGE_REGISTRY_DISABLED', '1')
        worker.setattr('caddforge.core.job_registry._connect', lambda *a: (_ for _ in ()).throw(AssertionError('worker opened SQLite')))
        result = workflow.run(parent, context)
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    assert requests == ['slurm', 'slurm']
    reconcile_family(parent, cfg.registry_path)
    assert len(get_job_tree(parent.id, registry_path=cfg.registry_path)) == 4
    manifest = json.loads(result.paths['artifact_manifest'].read_text())
    filtered = Path(manifest['artifacts']['select.filtered_table']['path'])
    assert filtered.is_relative_to(parent.run_directory) and filtered.is_file()


def test_pipeline_rejects_mixed_science_and_preserves_coordinator_resources(tmp_path, monkeypatch):
    import pytest
    from test_pipeline_workflow import fixture
    cfg, workflow = fixture(tmp_path, monkeypatch)
    cfg.pipeline.stages[0].config.update(backend='slurm', slurm_partition='compute', sbatch_options=['--gres=gpu:1'], slurm_cpus_per_task=16)
    with pytest.raises(ValueError, match='uniform'):
        workflow.normalize_submission(submission_cwd=tmp_path)
    cfg.pipeline.stages[1].config['backend'] = 'slurm'
    workflow.normalize_submission(submission_cwd=tmp_path)
    assert cfg.backend == 'slurm' and cfg.slurm_partition == 'compute'
    assert cfg.slurm_cpus_per_task == 1 and cfg.sbatch_options == []


def test_nested_submission_does_not_inherit_coordinator_resources(tmp_path, monkeypatch):
    import subprocess
    from caddforge.core.execution_family import execution_family
    captured = []
    monkeypatch.setenv('SBATCH_ACCOUNT', 'ordinary-user-default')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '999999')
    monkeypatch.setenv('SLURM_CONF', '/site/slurm.conf')
    def run(command, **kwargs):
        captured.append(kwargs['env'])
        return subprocess.CompletedProcess(command, 0, '123', '')
    monkeypatch.setattr(subprocess, 'run', run)
    backend = SlurmBackend(registry_path=tmp_path/'registry.sqlite')
    backend._submit_script(tmp_path/'script.sh', tmp_path)
    with execution_family(tmp_path):
        backend._submit_script(tmp_path/'script.sh', tmp_path)
    assert captured[0]['SBATCH_ACCOUNT'] == 'ordinary-user-default'
    assert 'SBATCH_ACCOUNT' not in captured[1] and 'SLURM_MEM_PER_NODE' not in captured[1]
    assert captured[1]['SLURM_CONF'] == '/site/slurm.conf'
