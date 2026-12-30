"""Scoped, revisioned editor drafts. Only the ordinary job API can submit."""

from __future__ import annotations

import json
import time
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from caddforge.core.execution_state import ExecutionUncertainError, submission_lock
from caddforge.core.filesystem import atomic_write_json

from .assets import ProtocolError, token
from .catalog import fingerprint
from .drafts import Draft, prepare

LIFETIME = 3600
LIMIT = 1024 * 1024


def _bounded(value: Any, root: Path) -> None:
    data = json.dumps(value, allow_nan=False, separators=(",", ":"))
    if len(data) > LIMIT or json.dumps(str(root))[1:-1] in data:
        raise ProtocolError("invalid_editor_payload")


@contextmanager
def _locked(root: Path, key: str) -> Iterator[Path]:
    """Use a fixed number of persistent locks, independent of session count."""
    directory = root / "editors"
    with ExitStack() as stack:
        try:
            stack.enter_context(submission_lock(directory, lock_name=f".{key[:2]}.lock"))
        except ExecutionUncertainError as error:
            raise ProtocolError("editor_busy") from error
        yield directory / f"{key}.json"


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ProtocolError("unknown_editor")
    record = json.loads(path.read_text())
    if time.time() >= record["expires"]:
        path.unlink()
        raise ProtocolError("expired_editor")
    return record


def _scope(draft: Draft) -> str:
    return fingerprint(
        {
            key: draft.snapshot[key]
            for key in (
                "environment",
                "descriptor",
                "inputs",
                "settings",
                "config_fingerprint",
                "workbench",
            )
        }
    )


@contextmanager
def reviewed(root: Path, params: dict[str, Any], features: frozenset[str]) -> Iterator[Draft]:
    """Keep the accepted revision stable through review or submission acknowledgement."""
    if "graph" in params:
        from .graphs import compile_graph

        if set(params) != {"graph"}:
            raise ProtocolError("invalid_graph")
        yield compile_graph(root, params["graph"], features)
        return
    draft = prepare(root, params, features, execute=True)
    descriptor = draft.snapshot["descriptor"]
    proof = params.get("editor")
    if "editor.v1" not in descriptor["spec"]["setup"]["required"]:
        if "editor" in params:
            raise ProtocolError("unexpected_editor")
        yield draft
        return
    if not isinstance(proof, dict):
        raise ProtocolError("editor_required")
    key = token(proof.get("session"))
    with _locked(root, key) as path:
        record = _read(path)
        if (
            not record["saved"]
            or record["dirty"]
            or fingerprint(proof) != fingerprint(record["receipt"])
            or _scope(draft) != record["scope"]
        ):
            raise ProtocolError("stale_editor")
        _document(draft, root)
        _read(path)
        draft.snapshot["editor"] = proof
        yield draft


def _document(draft: Draft, root: Path) -> str:
    desc = draft.snapshot["descriptor"]
    if "editor.v1" not in desc["spec"]["setup"]["required"]:
        raise ProtocolError("unsupported_editor")
    try:
        source = draft.provider.editor_document()
    except (Exception, SystemExit) as exc:
        raise ProtocolError("editor_unavailable") from exc
    if (
        not isinstance(source, str)
        or sha256(source.encode()).hexdigest() != desc["workbench"]["editor"]["sha256"]
    ):
        raise ProtocolError("stale_editor")
    _bounded(source, root)
    return source


def _view(record: dict[str, Any]) -> dict[str, Any]:
    return {k: record[k] for k in ("session", "revision", "expires", "state", "dirty", "saved")}


def editor(root: Path, params: dict[str, Any], features: frozenset[str]) -> dict[str, Any]:
    """Handle one explicit editor action, never a command selected by a module."""
    if type(params.get("version")) is not int or params["version"] != 1:
        raise ProtocolError("unsupported_editor_version")
    action = params.get("action")
    if action == "cleanup":
        removed = 0
        for path in (root / "editors").glob("*.json"):
            try:
                with _locked(root, token(path.stem)):
                    _read(path)
            except ProtocolError as exc:
                if str(exc) == "expired_editor":
                    removed += 1
                elif str(exc) not in {"editor_busy", "unknown_editor"}:
                    raise
            if removed >= 100:
                break
        return {"removed": removed}
    if action == "start":
        request = params.get("draft")
        if not isinstance(request, dict) or request.keys() - {
            "tool",
            "descriptor",
            "inputs",
            "settings",
        }:
            raise ProtocolError("invalid_editor_draft")
        draft = prepare(root, request, features, execute=False)
        document = _document(draft, root)
        state = draft.provider.editor_start(draft.config)
        if not isinstance(state, dict):
            raise ProtocolError("invalid_editor_payload")
        _bounded(state, root)
        _bounded(request, root)
        key = uuid4().hex
        record = dict(
            session=key,
            revision=0,
            expires=int(time.time()) + LIFETIME,
            dirty=False,
            saved=False,
            state=state,
            draft=request,
            scope=_scope(draft),
        )
        with _locked(root, key) as path:
            atomic_write_json(path, record)
        return {**_view(record), "document": document}
    key = token(params.get("session"))
    with _locked(root, key) as path:
        record = _read(path)
        if action != "resume" and (
            type(params.get("revision")) is not int or params["revision"] != record["revision"]
        ):
            raise ProtocolError("stale_editor")
        if action == "cancel":
            path.unlink()
            return {"cancelled": True}
        draft = prepare(root, record["draft"], features, execute=False)
        if _scope(draft) != record["scope"]:
            raise ProtocolError("stale_editor")
        document = _document(draft, root)
        if action == "resume":
            return {**_view(record), "document": document, **_saved(record)}
        record["revision"] += 1
        if action == "update":
            state = params.get("state")
            if not isinstance(state, dict):
                raise ProtocolError("invalid_editor_payload")
            _bounded(state, root)
            record.update(state=state, dirty=True, saved=False)
        elif action == "save":
            patch = draft.provider.editor_save(draft.config, deepcopy(record["state"]))
            fields = draft.snapshot["descriptor"]["workbench"]["editor"]["fields"]
            if not isinstance(patch, dict) or patch.keys() - set(fields):
                raise ProtocolError("invalid_editor_patch")
            _bounded(patch, root)
            request = record["draft"]
            request["settings"] = {**request.get("settings", {}), **patch}
            _bounded(request, root)
            validated = prepare(root, request, features, execute=False)
            scope = _scope(validated)
            receipt = {
                "session": key,
                "revision": record["revision"],
                "digest": fingerprint([scope, record["state"]]),
            }
            record.update(dirty=False, saved=True, scope=scope, receipt=receipt)
        else:
            raise ProtocolError("unknown_editor_action")
        if time.time() >= record["expires"]:
            path.unlink()
            raise ProtocolError("expired_editor")
        atomic_write_json(path, record)
        return {**_view(record), **_saved(record)}


def _saved(record: dict[str, Any]) -> dict[str, Any]:
    if not record["saved"]:
        return {}
    return {"draft": {**record["draft"], "editor": record["receipt"]}}
