"""Portable Host API contracts owned by caddforge-core."""

from caddforge.core.port_semantics import Cardinality, Column, InputSemantics, OutputSemantics

from .bindings import Item, validate_bindings
from .catalog import Capabilities, HostSpec, RetainedSource, catalog
from .readiness import Readiness, Requirement, Requirements, readiness
from .records import Association, Record, assess_records

PRODUCER_REVIEW_VERSION = 1

__all__ = [
    "Association",
    "Capabilities",
    "Cardinality",
    "Column",
    "HostSpec",
    "InputSemantics",
    "Item",
    "OutputSemantics",
    "Readiness",
    "Record",
    "RetainedSource",
    "Requirement",
    "Requirements",
    "assess_records",
    "catalog",
    "readiness",
    "validate_bindings",
]
