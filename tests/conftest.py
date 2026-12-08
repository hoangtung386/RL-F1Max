"""Shared fixtures: a small GO-like OBO file with two namespaces."""

from __future__ import annotations

from pathlib import Path

import pytest

SMALL_OBO = """format-version: 1.2

[Term]
id: GO:0000001
name: root
namespace: biological_process

[Term]
id: GO:0000002
name: b
namespace: biological_process
is_a: GO:0000001 ! root

[Term]
id: GO:0000003
name: c
namespace: biological_process
is_a: GO:0000001 ! root
relationship: part_of GO:0000002 ! b

[Term]
id: GO:0000004
name: d
namespace: biological_process
is_a: GO:0000002 ! b

[Term]
id: GO:0000005
name: cc root
namespace: cellular_component

[Term]
id: GO:0000006
name: cc child
namespace: cellular_component
is_a: GO:0000001 ! cross-namespace parent, must be dropped
is_a: GO:0000005 ! cc root

[Term]
id: GO:0000007
name: obsolete
namespace: biological_process
is_obsolete: true

[Typedef]
id: part_of
name: part of
"""


@pytest.fixture
def small_obo(tmp_path: Path) -> Path:
    """Write :data:`SMALL_OBO` to a temporary file and return its path."""
    path = tmp_path / "small.obo"
    path.write_text(SMALL_OBO, encoding="utf-8")
    return path
