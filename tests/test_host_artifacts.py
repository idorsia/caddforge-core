"""Wire and safety examples for producer-declared artifacts."""

from dataclasses import asdict, replace

import pytest
from pydantic import TypeAdapter

from caddforge.core import InputPort, OutputPort
from caddforge.host import (
    Association,
    Cardinality,
    Column,
    InputSemantics,
    Item,
    OutputSemantics,
    Record,
    assess_records,
    validate_bindings,
)


def test_role_alternatives_and_record_counts() -> None:
    ref = InputSemantics("reference", ("sdf",), alternative_group="ref")
    candidates = InputSemantics(
        "candidate", ("sdf",), ordered=True, records_per_item=Cardinality(1, None)
    )
    ports = [
        InputPort("ref", "file", "ref", semantics=ref),
        InputPort(
            "text", "file", "text", semantics=replace(ref, formats=("smiles",), binding="value")
        ),
        InputPort("batch", "file", "batch", semantics=candidates),
    ]
    sample = Item(format="sdf", records=("a",))
    batch = Item(format="sdf", records=("b", "c"))
    valid = {"ref": [sample], "batch": [batch]}
    validate_bindings(ports, valid)
    assert asdict(ports[2])["semantics"]["records_per_item"]["maximum"] is None
    for invalid in (
        {"batch": [batch]},
        dict(valid, ref=[batch]),
        dict(valid, batch=[sample, sample]),
        dict(valid, text=[Item(format="smiles", records=("a",))]),
    ):
        with pytest.raises(ValueError):
            validate_bindings(ports, invalid)
    with pytest.raises(ValueError):
        Cardinality(2, 1)
    with pytest.raises(ValueError):
        replace(ref, items=Cardinality(1, None))


def test_paired_nested_files() -> None:
    spec = InputSemantics(
        "segment",
        ("dcd", "xtc"),
        binding="selector",
        items=Cardinality(1, None),
        ordered=True,
        paired_group="system",
    )
    ports = [
        InputPort("xyz", "file", "segments", runtime_selector="segments[].path", semantics=spec),
        InputPort(
            "top",
            "file",
            "top",
            semantics=replace(spec, role="topology", binding="files", formats=("pdb",)),
        ),
    ]
    xyz = [Item(format="dcd", records=(key,), pair_id=key) for key in ("x", "y")]
    top = [item.model_copy(update={"format": "pdb"}) for item in xyz]
    validate_bindings(ports, {"xyz": xyz, "top": top})
    with pytest.raises(ValueError, match="pairs"):
        validate_bindings(ports, {"xyz": xyz, "top": top[::-1]})


def test_pose_manifest_round_trip_and_retention() -> None:
    spec = OutputSemantics(
        "docked",
        "sdf",
        "pose",
        records_per_item=Cardinality(0, None),
        receptor="flexible",
        ordering="rank",
        coordinate_frame="original",
        columns=(Column("energy", "score", "kcal/mol", "ascending"),),
    )
    adapter = TypeAdapter(OutputSemantics)
    assert adapter.validate_json(adapter.dump_json(spec)) == spec
    rows = tuple(
        Record(
            artifact="poses",
            position=i,
            source_ids=("ligand",),
            derived_id=f"p{i}",
            identity="verified",
            coordinate_frame="original",
            receptor_state=f"r{i}",
        )
        for i in (1, 2)
    )

    def check(*records: Record) -> tuple[Association, ...]:
        return assess_records(
            spec,
            records,
            sources=frozenset({"ligand"}),
            associations={"flexible": frozenset({"r1", "r2"})},
        )

    for association in check(*rows):
        assert association.incorporable
        assert Association.model_validate_json(association.model_dump_json()) == association
    for field, value in (
        ("status", "partial"),
        ("identity", "unknown"),
        ("source_ids", ("foreign",)),
        ("position", 1),
        ("derived_id", "p1"),
        ("coordinate_frame", "native"),
        ("receptor_state", "static"),
    ):
        changed = rows[1].model_copy(update={field: value})
        outcome = check(rows[0], changed)[1]
        assert outcome.record == changed and not outcome.incorporable
    with pytest.raises(ValueError):
        Record(artifact="a", position=0)


def test_trajectory_and_legacy() -> None:
    port = OutputPort(
        "movie",
        "file",
        "movie",
        semantics=OutputSemantics(
            "coordinates", "xtc", "trajectory", topology_port="top", unit="nm", ordering="time"
        ),
    )
    assert InputPort("a", "file", "b").semantics is None
    assert OutputPort("a", "file", "b").semantics is None
    frame = Record(
        artifact="segment",
        position=1,
        source_ids=("s",),
        derived_id="f",
        identity="verified",
        topology="t",
        atom_mapping="a",
        frame_mapping="f",
        time=0,
        time_unit="ps",
    )
    assert Record.model_validate_json(frame.model_dump_json()) == frame
    for spec, top, allowed in (
        (port.semantics, "t", True),
        (port.semantics, "other", False),
        (None, "t", False),
    ):
        (result,) = assess_records(
            spec, (frame,), sources=frozenset({"s"}), associations={"top": frozenset({top})}
        )
        assert result.incorporable is allowed


@pytest.mark.parametrize("field", ["source_ids", "receptor_state", "topology", "artifact"])
def test_opaque_ids_are_never_trimmed(field: str) -> None:
    data = {"artifact": "a", "position": 1, field: (" s ",) if field == "source_ids" else " s "}
    with pytest.raises(ValueError):
        Record.model_validate(data)
    with pytest.raises(ValueError):
        Item(format="dcd", records=("s",), pair_id="p ")


def test_optional_pair_is_all_or_none() -> None:
    spec = InputSemantics("segment", ("xtc",), paired_group="system")
    ports = [InputPort(name, "file", name, required=False, semantics=spec) for name in ("a", "b")]
    validate_bindings(ports, {})
    for name in ("a", "b"):
        with pytest.raises(ValueError, match="pairs"):
            validate_bindings(ports, {name: [Item(format="xtc", records=("s",), pair_id="p")]})


def test_limits_retain_conflicting_records() -> None:
    rows = tuple(
        Record(
            artifact="sdf", position=i, identity="verified", source_ids=("s",), derived_id=str(i)
        )
        for i in (1, 2)
    )
    spec = OutputSemantics("products", "sdf", "structure")
    for limits in (Cardinality(), Cardinality(3, 4)):
        results = assess_records(
            replace(spec, records_per_item=limits), rows, sources=frozenset({"s"})
        )
        assert tuple(a.record for a in results) == rows
        assert all("record_count" in a.blockers for a in results)
    for count in (1, 3):
        results = assess_records(
            replace(spec, items=Cardinality(count, count)),
            (rows[0], rows[1].model_copy(update={"artifact": "other", "position": 1})),
            sources=frozenset({"s"}),
        )
        assert all("item_count" in a.blockers for a in results)


def test_frozen_trajectory_fixture() -> None:
    import json
    from pathlib import Path

    from host_v1.client import interpret

    payload = json.loads((Path(__file__).parent / "host_v1/trajectories.json").read_text())
    semantics = TypeAdapter(OutputSemantics).validate_python(payload["semantics"])
    rows = TypeAdapter(tuple[Record, ...]).validate_python(payload["records"])
    results = assess_records(
        semantics,
        rows,
        sources=frozenset({"s1", "s2"}),
        associations={"top": frozenset({"t1", "t2"})},
    )
    retained, eligible = interpret(TypeAdapter(tuple[Association, ...]).dump_json(results).decode())
    assert retained == [row.model_dump(mode="json") for row in rows]
    assert [(r["artifact"], r["topology"], r["time"]) for r in eligible] == [
        ("a", "t1", 0),
        ("b", "t2", None),
    ]
