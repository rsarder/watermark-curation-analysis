"""Configuration compatibility and informational package-code provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOCOL_VERSION = "tokenized-v2"


def canonical_hash(value) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def protocol_hash(config) -> str:
    # Paths are locations, not methodological choices. Classifier settings ARE choices.
    return canonical_hash(
        {
            "protocol_version": config.protocol_version,
            "data": config.to_dict()["data"],
            "plan": config.plan,
        }
    )


def require_protocol(manifest: dict, config) -> None:
    if manifest.get("protocol_version") != config.protocol_version or manifest.get(
        "protocol_sha256"
    ) != protocol_hash(config):
        raise ValueError("Protocol mismatch: regenerate artifacts with the current configuration")


def source_revision() -> str:
    """Record package code provenance without requiring a repository lock file.

    README edits, optional development files, and installation paths do not
    affect this fingerprint. Checkpoints still require the same code to resume.
    """
    package = Path(__file__).resolve().parent
    files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))
    }
    return canonical_hash(files)
