"""REQUEST_DEFAULTS and categories.request_flag, which replaced the inline stage-flag defaults."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autodft import categories
from autodft.api.submission import SubmitRequest

# The 15 inline defaults REQUEST_DEFAULTS replaced: (file, key, default), as they read on 5231722.
INLINE_DEFAULTS = [
    ("analysis/nbo.py:38", "request_singlepoint", True),
    ("categories.py:215", "request_optimization", True),
    ("categories.py:250", "request_optimization", True),
    ("categories.py:275", "request_singlepoint", True),
    ("categories.py:392", "request_singlepoint", True),
    ("categories.py:425", "request_singlepoint", True),
    ("categories.py:445", "request_singlepoint", True),
    ("engine/state_machine.py:572", "request_optimization", True),
    ("engine/state_machine.py:580", "request_singlepoint", True),
    ("engine/state_machine.py:593", "request_optimization", True),
    ("engine/state_machine.py:663", "request_singlepoint", True),
    ("engine/state_machine.py:674", "request_singlepoint_vertical_excitations", True),
    ("engine/entrypoint_processor.py:795", "request_optimization", True),
    ("engine/entrypoint_processor.py:972", "request_confsearch", True),
    ("api/routes/submit.py:198", "request_singlepoint_vertical_excitations", True),
]
STORED = [{}, {"other": 1}, *({"KEY": v} for v in (True, False, None, 0, 1, "", "yes"))]


@pytest.mark.parametrize("site,key,old", INLINE_DEFAULTS)
@pytest.mark.parametrize("stored", STORED)
def test_the_accessor_gives_what_the_inline_default_gave(site, key, old, stored):
    metadata = {key if k == "KEY" else k: v for k, v in stored.items()}
    assert categories.request_flag(metadata, key) == metadata.get(key, old)
    assert type(categories.request_flag(metadata, key)) is type(metadata.get(key, old))


def test_every_default_is_covered_and_matches_submit_request():
    assert {key for _, key, _ in INLINE_DEFAULTS} == set(categories.REQUEST_DEFAULTS)
    fields = SubmitRequest.model_fields
    for key, default in categories.REQUEST_DEFAULTS.items():
        if key == "request_confsearch":
            assert fields["skip_confsearch"].default is (not default)
        else:
            assert fields[key].default is default


def test_no_inline_stage_default_is_left():
    package = Path(categories.__file__).parent
    pattern = re.compile(r'\.get\("(?:%s)",' % "|".join(categories.REQUEST_DEFAULTS))
    found = [str(p) for p in package.rglob("*.py") if pattern.search(p.read_text())]
    assert found == []
