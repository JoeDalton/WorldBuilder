"""Shader-input arrays are made filled (world_builder.utils.filled): Panda's
``empty_array`` leaves its elements uninitialised, and an element a shader
read before it was written was garbage (uRingCount without a ring, uSplit,
uDepthMode, the clouds' motion before it was set...)."""

import re
from pathlib import Path

from panda3d.core import (
    LMatrix4f,
    PTA_float,
    PTA_int,
    PTA_LMatrix3f,
    PTA_LMatrix4f,
    PTA_LVecBase2f,
    PTA_LVecBase2i,
    PTA_LVecBase3f,
    PTA_LVecBase4f,
)

from world_builder.utils import filled

SRC = Path(__file__).parents[1] / "src" / "world_builder"


def test_every_kind_is_filled_with_zeros_or_identities():
    for kind, size in ((PTA_int, 5), (PTA_float, 7)):
        assert list(filled(kind, size)) == [0] * size
    for kind, width in ((PTA_LVecBase2f, 2), (PTA_LVecBase2i, 2), (PTA_LVecBase3f, 3),
                        (PTA_LVecBase4f, 4)):  # fmt: skip
        array = filled(kind, 33)
        assert all(list(array[k]) == [0] * width for k in range(33))
    matrices = filled(PTA_LMatrix4f, 3)
    assert all(LMatrix4f(matrices[k]) == LMatrix4f.ident_mat() for k in range(3))
    assert len(filled(PTA_LMatrix3f, 2)) == 2
    assert len(filled(PTA_float, 0)) == 0


def test_the_library_makes_no_unfilled_array():
    """Only utils.filled calls empty_array."""
    offenders = [
        f"{path.relative_to(SRC)}:{number}"
        for path in SRC.rglob("*.py")
        if path.name != "utils.py" or path.parent != SRC
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if re.search(r"\bempty_array\(", line)
    ]
    assert not offenders, offenders
