"""NMR as a category: availability, closed-shell rule, nuclei option."""

from __future__ import annotations

import json

import pytest

from autodft import categories
from autodft.cli import submit as cli
from tests.test_categories import OPT_FREQ, SP
from tests.test_categories_api import _metadata, api  # noqa: F401 - fixture

SINGLET = {"multiplicity": 1}


class TestRejection:
    def test_nmr_is_available(self):
        assert categories.NMR in categories.AVAILABLE
        assert categories.rejection(SINGLET, {categories.NMR: True}, OPT_FREQ, SP) is None

    @pytest.mark.parametrize("multiplicity", [2, 3])
    def test_open_shell_references_are_refused(self, multiplicity):
        reason = categories.rejection({"multiplicity": multiplicity}, {categories.NMR: True}, OPT_FREQ, SP)
        assert "closed-shell" in reason and str(multiplicity) in reason

    def test_uvvis_and_ir_stay_open_to_radicals(self):
        meta = {categories.UVVIS: True, categories.IR: True}
        assert categories.rejection({"multiplicity": 2}, meta, OPT_FREQ, SP) is None

    @pytest.mark.parametrize("nuclei", [[], ["H", "X"], "H,C", ["h"]])
    def test_bad_nuclei_are_refused(self, nuclei):
        meta = {categories.NMR: True, "nmr_nuclei": nuclei}
        assert "nmr_nuclei" in categories.rejection(SINGLET, meta, OPT_FREQ, SP)


class TestOptions:
    def test_nuclei_default_to_all_three(self):
        assert categories.options({categories.NMR: True}) == {
            "nmr_nuclei": ["H", "C", "F"], "nmr_method": "singlepoint", "nmr_reference": "chcl3",
        }

    def test_the_default_list_is_never_shared(self):
        first = categories.options({categories.NMR: True})["nmr_nuclei"]
        first.append("X")
        assert categories.options({categories.NMR: True})["nmr_nuclei"] == ["H", "C", "F"]


class TestApi:
    def test_nuclei_are_recorded(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_spec_nmr": True, "nmr_nuclei": ["H", "C"],
        })
        assert r.status_code == 200, r.text
        assert _metadata(r.json()["id"])["nmr_nuclei"] == ["H", "C"]
        assert _metadata(r.json()["id"])["nmr_method"] == "singlepoint"

    def test_the_dh_method_is_recorded(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_spec_nmr": True, "nmr_method": "dh",
        })
        assert r.status_code == 200, r.text
        assert _metadata(r.json()["id"])["nmr_method"] == "dh"

    def test_dh_past_krypton_is_a_400(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "Ic1ccccc1", "project": "p", "request_spec_nmr": True, "nmr_method": "dh",
        })
        assert r.status_code == 400 and "pcSseg-3" in r.json()["detail"]

    def test_an_unknown_method_is_a_400(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_spec_nmr": True, "nmr_method": "mp2",
        })
        assert r.status_code == 400 and "nmr_method" in r.json()["detail"]

    def test_a_radical_is_a_400(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "C[CH2]", "project": "p", "request_spec_nmr": True})
        assert r.status_code == 400
        assert "closed-shell" in r.json()["detail"]


class TestCli:
    def test_nuclei_option(self):
        from autodft.api.submission import new_entrypoint

        body = cli.submit_request(cli.default_options(nmr=True, nmr_nuclei="F", nmr_method="dh"), "p")
        meta = json.loads(new_entrypoint(None, body, "CCO", "nho/p", "nho", headers=(None, OPT_FREQ, SP)).request_metadata)
        assert (meta["nmr_nuclei"], meta["nmr_method"]) == (["F"], "dh")

    def test_a_radical_is_refused(self):
        from autodft.api.submission import reject_reason

        body = cli.submit_request(cli.default_options(nmr=True), "p")
        assert reject_reason(body, "C[CH2]", (None, OPT_FREQ, SP))[0]
