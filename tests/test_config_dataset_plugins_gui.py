from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from caddforge.config import BaseConfig
from caddforge.config import base as base_module
from caddforge.core.dataset import Dataset
from caddforge.core.tool import ToolSpec
from caddforge.gui.extensions import discover_gui_extensions
from caddforge.plugins import discover_tools, get_tool


class DummyConfig(BaseConfig):
    """Config class for plugin and CLI helper tests."""

    value: int = 1


class DummyWorkflow:
    """Minimal workflow class placeholder."""


class DummyPlugin:
    """Plugin stub that satisfies ToolPlugin protocol."""

    section = "demo"
    name = "dummy"
    config_cls = DummyConfig
    workflow_cls = DummyWorkflow


class DummyGuiExtension:
    """GUI extension stub for discovery tests."""

    plugin_id = "demo-ext"
    display_name = "Demo Extension"
    api_version = "1"
    ui_compat_version = "1"
    nav_items = []
    remote_modules = []
    router = None
    frontend_dir = None
    remote_entry = None


def test_dataset_from_molecules() -> None:
    """Build a Dataset from a molecule iterable."""
    ds = Dataset.from_molecules(["C", "CC"], source="memory")
    assert ds.entries == ["C", "CC"]
    assert ds.labels is None
    assert ds.source == "memory"


def test_base_config_from_yaml_and_json(tmp_path: Path) -> None:
    """Load config from YAML and JSON files."""
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text("value: 5\nbackend: local\n", encoding="utf-8")
    cfg_yaml = DummyConfig.from_yaml(yaml_path)
    assert cfg_yaml.value == 5

    json_path = tmp_path / "cfg.json"
    json_path.write_text(json.dumps({"value": 7, "backend": "local"}), encoding="utf-8")
    cfg_json = DummyConfig.from_json(json_path)
    assert cfg_json.value == 7


def test_base_config_slurm_env_validation() -> None:
    """Ensure mutually exclusive Slurm env options are validated."""
    with pytest.raises(ValueError):
        DummyConfig(slurm_env_pack_path=Path("/env.tar.gz"), slurm_wheelhouse_path=Path("/w"))
    with pytest.raises(ValueError):
        DummyConfig(slurm_wheelhouse_path=Path("/w"))
    with pytest.raises(ValueError, match="slurm_env_cache_dir must be an absolute"):
        DummyConfig(slurm_env_cache_dir=Path("relative/cache"))


def test_base_config_enables_slurm_env_cache_by_default() -> None:
    cfg = DummyConfig()
    assert cfg.slurm_env_cache_enabled is True
    assert cfg.slurm_env_cache_dir is None


def test_base_config_disables_results_export_by_default() -> None:
    """Do not copy results back to the submission directory unless requested."""
    cfg = DummyConfig()
    assert cfg.export_results is False


def test_base_config_generates_default_job_name(monkeypatch) -> None:
    """Generate a petname-based default job_name when not explicitly configured."""
    monkeypatch.setattr(base_module, "_generate_default_job_name", lambda: "alpha-bravo-charlie")
    cfg = DummyConfig()
    assert cfg.job_name == "alpha-bravo-charlie"


def test_base_config_generates_default_job_name_for_blank_string(monkeypatch) -> None:
    """Treat blank job_name as missing and generate a default name."""
    monkeypatch.setattr(base_module, "_generate_default_job_name", lambda: "alpha-bravo-charlie")
    cfg = DummyConfig(job_name="   ")
    assert cfg.job_name == "alpha-bravo-charlie"


def test_base_config_preserves_explicit_job_name(monkeypatch) -> None:
    """Keep explicit job_name values and normalize surrounding whitespace."""
    monkeypatch.setattr(base_module, "_generate_default_job_name", lambda: "alpha-bravo-charlie")
    cfg = DummyConfig(job_name="  my-job  ")
    assert cfg.job_name == "my-job"


def test_base_config_leaves_job_name_unset_when_default_generator_returns_none(monkeypatch) -> None:
    """If no readable generator is available, keep job_name unset."""
    monkeypatch.setattr(base_module, "_generate_default_job_name", lambda: None)
    cfg = DummyConfig()
    assert cfg.job_name is None


def test_generate_default_job_name_uses_petname_when_available(monkeypatch) -> None:
    """Use petname.Generate(3) when petname is importable."""
    class _FakePetname:
        @staticmethod
        def Generate(words: int = 3) -> str:
            assert words == 3
            return "alpha-bravo-charlie"

    monkeypatch.setattr(base_module, "_petname", _FakePetname())
    assert base_module._generate_default_job_name() == "alpha-bravo-charlie"


def test_plugin_discovery_via_dev_env(monkeypatch) -> None:
    """Discover tool plugins via environment override."""
    module = types.ModuleType("dummy_plugin_module")
    module.DummyPlugin = DummyPlugin
    sys.modules[module.__name__] = module

    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "dummy_plugin_module:DummyPlugin")
    monkeypatch.setattr("caddforge.plugins._iter_tool_entry_points", lambda: [])

    tools = discover_tools()
    assert "demo" in tools
    assert "dummy" in tools["demo"]
    spec = tools["demo"]["dummy"]
    assert isinstance(spec, ToolSpec)
    assert spec.workflow_cls is DummyWorkflow


def test_get_tool_errors(monkeypatch) -> None:
    """Return helpful errors for unknown tool/section."""
    monkeypatch.setattr("caddforge.plugins.discover_tools", lambda: {"demo": {}})
    with pytest.raises(KeyError):
        get_tool("missing", "tool")
    with pytest.raises(KeyError):
        get_tool("demo", "missing")


def test_gui_extension_discovery_via_dev_env(monkeypatch) -> None:
    """Discover GUI extensions via environment override."""
    module = types.ModuleType("dummy_gui_module")
    module.DummyGuiExtension = DummyGuiExtension
    sys.modules[module.__name__] = module

    monkeypatch.setenv("CADD_FORGE_DEV_GUI_EXTENSIONS", "dummy_gui_module:DummyGuiExtension")
    monkeypatch.setattr("caddforge.gui.extensions._iter_gui_entry_points", lambda: [])

    specs = discover_gui_extensions()
    assert len(specs) == 1
    assert specs[0].plugin_id == "demo-ext"


def test_gui_optional_capabilities_preserve_contract_and_validate_actions():
    from caddforge.gui import GuiFieldGroup, GuiResultActionSpec, GuiResultView, GuiToolSpec
    action = GuiResultActionSpec("analyze", "Analyze", "demo/analysis", lambda *args: {})
    spec = GuiToolSpec("demo/source", "Source", "Example", result_actions=(action,),
                       groups=(GuiFieldGroup("Mode", ("mode",), show_when={"mode": "prepared"}),),
                       results=(GuiResultView("trajectory"), GuiResultView("timeseries")))
    assert spec.contract_version == 2
    assert spec.groups[0].show_when == {"mode":"prepared"}
    with pytest.raises(ValueError, match="unique"):
        GuiToolSpec("demo/source", "Source", "Example", result_actions=(action,action))
    with pytest.raises(ValueError, match="identifier"):
        GuiResultActionSpec("../analyze", "Analyze", "demo/analysis", lambda *args: {})


def test_settings_capability_is_optional_and_rejects_duplicate_ownership():
    from caddforge.gui import GuiSettingsSpec, GuiToolSpec
    settings=GuiSettingsSpec('overrides','Protocol',lambda config: {})
    assert GuiToolSpec('demo/test','Test','Test').settings==()
    assert GuiToolSpec('demo/test','Test','Test',settings=(settings,)).settings[0] is settings
    with pytest.raises(ValueError,match='unique'):
        GuiToolSpec('demo/test','Test','Test',settings=(settings,settings))
    first=GuiSettingsSpec('one','One',lambda config:{},('shared',))
    second=GuiSettingsSpec('two','Two',lambda config:{},('shared',))
    with pytest.raises(ValueError,match='ownership'):
        GuiToolSpec('demo/test','Test','Test',settings=(first,second))


def test_optional_provider_isolates_broken_gui_extension(monkeypatch) -> None:
    """A broken extension must not disable another producer's portable validation."""
    module = types.ModuleType("healthy_extension")
    module.Extension = DummyGuiExtension
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("CADD_FORGE_DEV_GUI_EXTENSIONS", "absent_extension:Missing,healthy_extension:Extension")
    monkeypatch.setattr("caddforge.gui.extensions._iter_gui_entry_points", lambda: [])
    with pytest.raises(ImportError):
        discover_gui_extensions()
    healthy, = discover_gui_extensions(isolate_failures=True)
    assert healthy.plugin_id == "demo-ext"
