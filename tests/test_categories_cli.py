"""Category flags through the CLI submit path."""

from __future__ import annotations

import json
from typing import Optional

import pytest

from autodft import categories
from autodft.config import set_active_settings
from autodft.api.submission import SubmissionRefused, check_nbo, new_entrypoint, reject_reason
from autodft.cli import submit as cli
from autodft.config import Settings
from tests.fixtures.advanced.generate import LEGACY_HEADERS

HEADERS = (None, LEGACY_HEADERS["optimization"], LEGACY_HEADERS["singlepoint"])


@pytest.fixture(autouse=True)
def _settings():
    set_active_settings(Settings())
    yield
    set_active_settings(None)


def _meta(**opts) -> dict:
    body = cli.submit_request(cli.default_options(**opts), "p")
    return json.loads(new_entrypoint(body, "CCO", "nho/p", "nho", headers=HEADERS).request_metadata)


def _refusal(smiles: str, headers=HEADERS, **opts) -> Optional[str]:
    body = cli.submit_request(cli.default_options(**opts), "p")
    detail, _ = reject_reason(body, smiles, headers)
    if detail is None:
        try:
            check_nbo(body)
        except SubmissionRefused as exc:
            detail = exc.detail
    return detail


def test_metadata_carries_only_set_categories():
    # request_singlepoint_nbo is always present (False by default), unrelated to category snapshots.
    assert not set(_meta()) & (set(categories.CATEGORIES) - {categories.NBO})
    assert _meta()[categories.NBO] is False
    meta = _meta(uvvis=True)
    assert meta[categories.UVVIS] is True
    assert categories.IR not in meta


def test_ir_without_freq_is_refused():
    assert _refusal("c1ccccc1", (None, "!B3LYP Opt\n", LEGACY_HEADERS["singlepoint"]), ir=True)


def test_defaults_pass():
    assert _refusal("c1ccccc1", uvvis=True, ir=True) is None


def test_uvvis_options_ride_with_the_category():
    meta = _meta(uvvis=True, uvvis_nroots=25, uvvis_tda=True)
    assert (meta["uvvis_nroots"], meta["uvvis_tda"]) == (25, True)


def test_uvvis_options_alone_are_dropped():
    assert "uvvis_nroots" not in _meta(uvvis_nroots=25)


def test_an_invalid_smiles_is_refused_without_any_category():
    assert _refusal("not-a-smiles")


def test_densities_options_ride_with_the_category():
    meta = _meta(densities=True, density_grid=50, eldens_file="e.cube", spindens_file="s.cube")
    assert meta[categories.DENSITIES] is True
    assert (meta["density_grid"], meta["density_eldens_file"], meta["density_spindens_file"]) \
        == (50, "e.cube", "s.cube")


def test_densities_options_alone_are_dropped():
    assert "density_grid" not in _meta(density_grid=50)


def test_nbo_keywords_ride_with_the_category():
    meta = _meta(nbo=True, nbo_keywords="BNDIDX")
    assert meta[categories.NBO] is True
    assert meta["nbo_keywords"] == "BNDIDX"


def test_nbo_without_an_executable_is_refused():
    assert "nbo_exe" in _refusal("c1ccccc1", nbo=True)


def test_nbo_with_a_configured_executable_passes():
    settings = Settings()
    settings.orca.nbo_exe = "/path/to/nbo7.i8.exe"
    set_active_settings(settings)
    assert _refusal("c1ccccc1", nbo=True) is None


def test_the_cli_and_the_api_share_their_defaults():
    from autodft.api.submission import SubmitRequest

    body = cli.submit_request(cli.default_options(), "p")
    assert body.model_dump(exclude={"smiles", "project", "advanced", "smiles_list", "extend", "reactions"}) == \
        SubmitRequest(smiles="", project="p").model_dump(exclude={"smiles", "project", "advanced"})
