"""Portable Host API contracts owned by caddforge-core."""

from caddforge.core.port_semantics import Cardinality, Column, InputSemantics, OutputSemantics

from .bindings import Item, validate_bindings
from .catalog import Capabilities, HostSpec, catalog
from .records import Association, Record, assess_records

__all__ = [
    "Association",
    "Capabilities",
    "Cardinality",
    "Column",
    "HostSpec",
    "InputSemantics",
    "Item",
    "OutputSemantics",
    "Record",
    "assess_records",
    "catalog",
    "validate_bindings",
]
