"""The dashboard template itself.

95 KB of inline JavaScript that nothing else in the suite executes: a
stray brace ships a blank page, and every server-side test still passes.
These two checks are cheap and catch exactly that.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

import pytest

from tests.conftest import api_client

TEMPLATE = Path(__file__).resolve().parents[1] / "autodft" / "api" / "templates"
STATIC = TEMPLATE.parent / "static"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _node(script: str):
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _node_out(script: str) -> str:
    return subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout


def static_files() -> list[str]:
    """The /static/ files dashboard.html loads, in load order."""
    return re.findall(r'(?:src|href)="/static/([^"?]+)', (TEMPLATE / "dashboard.html").read_text())


def dashboard_source() -> str:
    """dashboard.html followed by its static CSS and JS, in load order."""
    return "\n".join([(TEMPLATE / "dashboard.html").read_text()] + [(STATIC / f).read_text() for f in static_files()])


def template_source(name: str) -> str:
    return dashboard_source() if name == "dashboard.html" else (TEMPLATE / name).read_text()


def _script_blocks(name: str) -> list[str]:
    """Inline scripts from a template, with Jinja placeholders neutralised."""
    html = (TEMPLATE / name).read_text()
    blocks = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
    cleaned = []
    for block in blocks:
        block = re.sub(r"\{\{.*?\}\}", '"x"', block, flags=re.S)
        block = re.sub(r"\{%.*?%\}", "", block, flags=re.S)
        cleaned.append(block)
    return cleaned


@needs_node
@pytest.mark.parametrize("template", ["dashboard.html", "login.html"])
def test_the_inline_javascript_parses(template):
    for index, block in enumerate(_script_blocks(template)):
        if not block.strip():
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(block)
            path = fh.name
        try:
            result = subprocess.run(
                ["node", "--check", path], capture_output=True, text=True,
            )
            assert result.returncode == 0, (
                f"{template} script block {index} does not parse:\n{result.stderr}"
            )
        finally:
            os.unlink(path)


@needs_node
@pytest.mark.parametrize("name", [f for f in static_files() if f.endswith(".js")])
def test_the_static_javascript_parses(name):
    result = subprocess.run(["node", "--check", str(STATIC / name)], capture_output=True, text=True)
    assert result.returncode == 0, f"{name} does not parse:\n{result.stderr}"


def test_every_static_file_is_referenced_and_exists():
    referenced = static_files()
    assert referenced and all((STATIC / f).is_file() for f in referenced), referenced
    assert sorted(referenced) == sorted(p.name for p in STATIC.iterdir()), "an unreferenced file in static/"


@pytest.fixture()
def client(tmp_path):
    with api_client(tmp_path) as (c, headers, _):
        yield c, headers


def _served_dashboard(c, headers) -> str:
    """The rendered dashboard followed by the static files it loads, as served."""
    html = c.get("/", headers=headers).text
    return "\n".join([html] + [c.get(f"/static/{f}").text for f in static_files()])


def test_static_files_are_served_without_a_session(client):
    c, _ = client
    for name in static_files():
        response = c.get(f"/static/{name}")
        assert response.status_code == 200, name
        assert response.text == (STATIC / name).read_text()


def test_every_dashboard_fetch_sends_the_csrf_header():
    js = "\n".join((STATIC / f).read_text() for f in static_files() if f.endswith(".js"))
    assert len(re.findall(r"(?<![\w.])fetch\(", js)) == 1
    assert "headers.set('X-Requested-With', 'autodft')" in js


def test_the_dashboard_renders(client):
    c, headers = client
    response = c.get("/", headers=headers)
    assert response.status_code == 200
    # The pieces the account work depends on.
    assert 'id="identityName"' in response.text
    assert 'id="author"' in response.text
    assert '<script src="/static/core.js' in response.text
    assert "/api/whoami" in dashboard_source()


def test_the_login_page_asks_for_a_username(client):
    c, _ = client
    response = c.get("/login")
    assert response.status_code == 200
    assert 'name="username"' in response.text
    assert "API key" in response.text


def test_the_admin_page_never_measures_the_disk_to_render(client):
    """The admin page's own fetches must not walk the data directory.

    ``/api/admin/reset-preview`` is fetched on every render. When it sized
    comp_data, that was minutes of stat calls across the network mount --
    per render, holding a pooled database connection, and not cancelled
    when the operator navigated away. Disk usage is now a button.
    """
    c, headers = client
    response = c.get("/api/admin/reset-preview", headers=headers)
    assert response.status_code == 200
    assert "files" not in response.json()

    # And nothing has been measured until somebody asks.
    assert c.get("/api/admin/disk-usage", headers=headers).json()["usage"] is None


def test_disk_usage_is_measured_on_request(client):
    from autodft.api import admin_ops

    c, headers = client
    started = c.post("/api/admin/disk-usage", headers=headers)
    assert started.status_code == 200
    assert started.json()["usage"]["state"] in {"running", "ready"}

    admin_ops._disk_usage.join(timeout=10)
    usage = c.get("/api/admin/disk-usage", headers=headers).json()["usage"]
    assert usage["state"] == "ready"
    assert usage["total_bytes"] >= 0
    assert usage["measured_at"] is not None
    admin_ops._reset_disk_usage()


def test_the_dashboard_offers_the_spectra_categories(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    for needle in ('id="requestUvvis"', 'id="requestIr"',
                   'data-page="projects.photophysics"', 'id="projectSelectPP"',
                   "request_spec_uvvis", "request_spec_ir"):
        assert needle in html, needle


def test_each_category_has_a_settings_panel_shown_only_when_ticked(client):
    import re

    c, headers = client
    html = _served_dashboard(c, headers)
    panels = re.findall(r'<div class="cat-detail" data-requires="(\w+)" style="display:none;">', html)
    assert panels == [
        "requestUvvis", "requestIr", "requestNmr", "requestEsd",
        "requestDensities", "requestNbo", "requestReactivity",
    ]
    for needle in ('id="uvvisNroots"', 'id="uvvisTda"',
                   'id="uvvisHeaderNote"', "commonBody.uvvis_nroots", "commonBody.uvvis_tda"):
        assert needle in html, needle


def test_the_dashboard_offers_reactivity(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    for needle in ('id="requestReactivity"', 'id="reactivityHeaderNote"',
                   "request_sp_reactivity", "REACTIVITY_CONFLICT_RE"):
        assert needle in html, needle


def test_the_dashboard_offers_densities_and_nbo(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    for needle in ('id="requestDensities"', 'id="requestNbo"',
                   'id="densityEldens"', 'id="densitySpindens"',
                   'id="densityEldensFile"', 'id="densitySpindensFile"', 'id="densityGrid"',
                   'id="densitiesHeaderNote"', 'id="nboKeywords"', 'id="nboHeaderNote"',
                   "request_densities", "request_singlepoint_nbo",
                   "commonBody.density_grid", "commonBody.nbo_keywords",
                   "var PLOTS_RE", "var NBO_CONFLICT_RE"):
        assert needle in html, needle


def test_the_dashboard_offers_nmr(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    for needle in ('id="requestNmr"', 'id="nmrNucH"', 'id="nmrNucC"', 'id="nmrNucF"',
                   'id="nmrHeaderNote"', "request_spec_nmr:", "commonBody.nmr_nuclei =",
                   "'requestNmr'", "function ppNmr", 'id="nmrMethod"', '<option value="singlepoint" selected>',
                   '<option value="dh">', "commonBody.nmr_method ="):
        assert needle in html, needle


def test_the_dashboard_offers_esd(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    for needle in ('id="requestEsd"', 'id="esdHtMode"', "commonBody.esd_ht_scope =", 'id="esdTnWindow"', 'id="esdTemperature"',
                   'id="esdHeaderNote"', "request_esd:", "commonBody.request_esd_ht =",
                   "'requestEsd'", "var B88_RE", "function ppEsdSummary(", "function ppEsd(",
                   "<th>ESD</th>", 'id="esdIc"', "commonBody.esd_ic =", "r.status !== 'not requested'"):
        assert needle in html, needle


def test_the_dashboard_shows_nbo_charges(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    for needle in ("function ppNbo(", "function ppNboSummary(", "NBO · ",
                   "most negative ", "most positive ", "class=\"pp-nmr\""):
        assert needle in html, needle


def test_the_dashboard_says_why_there_are_no_nbo_charges_yet(client):
    # M9: distinguish "still running" from "every conformer failed/unavailable".
    c, headers = client
    html = _served_dashboard(c, headers)
    assert "no charges yet (' + s.pending + ' pending)'" in html
    assert "no charges (' + bits.join(', ') + ')'" in html


def test_uvvis_options_are_sent_only_when_ticked():
    html = dashboard_source()
    assert "uvvis_nroots:       intOrDefault" not in html
    assert "if (commonBody.request_spec_uvvis) {" in html


def test_spectra_load_per_molecule():
    html = dashboard_source()
    assert "'/photophysics?molecule_id=' + molId" in html
    assert "function ppToggle(molId)" in html


def test_photophysics_empty_states_and_energy_counts():
    html = dashboard_source()
    assert "ens.unweighted + ' without energy'" in html
    assert "ens.duplicates + ' duplicate'" in html
    assert "if (m.stage) {" in html
    assert "if (ppState.project !== name) ppState.details = {};" not in html


def test_the_photophysics_page_has_an_export_button():
    html = dashboard_source()
    assert 'id="ppExportBtn"' in html
    assert "format=photophysics" in html


def test_ir_plot_scales_unscaled_frequencies_by_095_by_default():
    html = dashboard_source()
    assert re.search(r'id="ppIrScale" value="0\.950"', html)
    assert "unscaled harmonic × " in html


def test_the_submit_form_is_never_clipped():
    # Nothing collapses these panels; a fixed height hid the Submit button once every category was ticked.
    css = dashboard_source().split(".collapsible-body {", 1)[1].split("}", 1)[0]
    assert "max-height: none" in css


def test_category_panels_share_a_row_height():
    html = dashboard_source()
    row = html.split('id="categoryDetailsRow"', 1)[1].split(">", 1)[0]
    assert "align-items: stretch" in row


def test_header_select_preselects_the_stored_package_default():
    # When nothing was selected before, populateHeaderSelect picks the
    # stored header whose text matches the package default for that kind,
    # comparing with whitespace normalised on both sides (M8) so CRLF or
    # indentation differences in a hand-entered production row still match.
    html = dashboard_source()
    assert "function populateHeaderSelect(selectEl, kind, defaults, custom) {" in html
    assert "var def = defaults.filter(function (d) { return d.kind === kind; })[0];" in html
    assert "function normalizeHeaderText(s) {" in html
    assert "replace(/\\s+/g, ' ')" in html
    assert "normalizeHeaderText(c.text) === defText" in html


def test_broken_geometries_are_badged():
    html = dashboard_source()
    assert "brokenBadge(c.connectivity)" in html
    assert "p.connectivity && !p.connectivity.ok" in html
    assert "(m.broken_bonds || []).forEach" in html


def test_a_project_can_be_extended_from_its_page(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    for needle in ('id="projectExtendSection"', 'id="extendBtn"', 'id="extendBanner"', 'id="extendExitBtn"',
                   "async function enterExtendMode(", "function exitExtendMode(", "async function submitExtend(",
                   "/extend-info", "'/extend'", "await submitExtend(commonBody, btn, feedback);"):
        assert needle in html, needle


def test_the_submit_form_offers_the_imaginary_frequency_tolerance(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    assert "imag_freq_tolerance: parseFloat(document.getElementById('imagFreqTolerance').value) || 0" in html
    assert 'id="submitOptions"' not in html


ADVANCED_KEYS = {
    "confsearch": ("nprocs", "maxcore"),
    "optimization": ("grid", "scf_convergence", "geom_convergence", "ri", "aux_basis",
                     "solvation", "solvent", "nprocs", "maxcore"),
    "singlepoint": ("grid", "scf_convergence", "ri", "aux_basis", "solvation", "solvent",
                    "nprocs", "maxcore"),
}


def test_the_submit_form_has_an_advanced_section(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    section = html.split('<details id="submitAdvanced"', 1)[1].split("</details>", 1)[0]
    ids = set(re.findall(r'id="(adv-[\w-]+)"', section))
    assert ids == {f"adv-{stage}-{key}" for stage, keys in ADVANCED_KEYS.items() for key in keys}
    served = c.get("/api/advanced-defaults", headers=headers).json()
    assert ids == {f"adv-{stage}-{key}" for stage, keys in served["advanced"].items() for key in keys}
    selects = {i.split("-")[2] for i in re.findall(r'<select id="(adv-[\w-]+)"', section)}
    assert selects == set(served["choices"])
    assert 'id="imagFreqTolerance"' in section
    assert html.index('id="headerSinglepoint"') < html.index('<details id="submitAdvanced"')
    assert 'list="advSolvents"' in section and 'id="advSolvents"' in html
    assert "/api/advanced-defaults" in html


def test_the_payload_names_only_changed_controls_except_on_extend():
    html = dashboard_source()
    # Extend inherits the S0's settings and ORCA version server-side.
    assert "    if (!extendMode) Object.assign(commonBody, methodFields());\n" in html
    assert "commonBody.advanced" not in html and "commonBody.orca_version" not in html
    assert "header_optimization_id:" not in html


_FAMILY_DOM = """
var window = {};
function refreshAdvanced() {}
function control(id, value, type, options) {
    return { id: id, value: value, type: type || 'select-one',
             options: (options || []).map(function (v) { return { value: v }; }),
             appendChild: function (o) { o.parentNode = this; this.options.push(o); },
             removeChild: function (o) { this.options.splice(this.options.indexOf(o), 1); } };
}
var els = {
    headerConfsearch: control('headerConfsearch', 'id:2', null, ['id:1', 'id:2']),
    headerOptimization: control('headerOptimization', 'id:4', null, ['id:4', 'id:7']),
    headerSinglepoint: control('headerSinglepoint', 'id:6', null, ['id:3', 'id:6']),
    orcaVersion: control('orcaVersion', '7.0', null, ['6.1', '7.0']),
    project: control('project', 'p', 'text'),
};
var adv = [control('adv-optimization-geom_convergence', 'Normal'), control('adv-optimization-nprocs', '12', 'number')];
adv.forEach(function (el) { els[el.id] = el; });
els.submitDefaultsNote = { textContent: '', style: {}, classList: { toggle: function (c, on) { this.warn = on; } } };
var document = {
    getElementById: function (id) { return els[id]; },
    querySelectorAll: function (sel) {
        var prefix = (/\\[id\\^="([^"]+)"\\]/.exec(sel) || [])[1] || 'adv-';
        return adv.filter(function (el) { return el.id.indexOf(prefix) === 0; });
    },
    createElement: function () { return { parentNode: null }; },
};
var extendMode = null;
var advancedDefaults = { confsearch: {nprocs: 32}, optimization: {geom_convergence: 'Normal', nprocs: 12},
                         singlepoint: {} };
var headerCache = { custom: [{id: 4, text: 'wb'}, {id: 7, text: 'r2'}, {id: 2, text: 'c'}, {id: 6, text: 's'}] };
"""

_FAMILY_FUNCTIONS = ("isMethodControl", "noteSubmitChange", "shownHeaderText", "stageAdvanced", "showStageAdvanced",
                     "methodFields", "applySubmitDefaults", "setSubmitDefaultsNote")


@needs_node
def test_only_the_users_own_changes_are_sent():
    # A quick Submit before the project's lookup returns names nothing: the server applies the project's family.
    script = (_FAMILY_DOM + _method_vars() + _functions(*_FAMILY_FUNCTIONS)
              + "\nvar out = {quick: methodFields()};\n"
              + "noteSubmitChange({isTrusted: true, target: els.headerOptimization});\n"
              + "noteSubmitChange({isTrusted: true, target: adv[0]});\n"
              + "noteSubmitChange({isTrusted: false, target: els.orcaVersion});\n"
              + "noteSubmitChange({isTrusted: true, target: els.project});\n"
              + "out.changed = methodFields(); out.dirty = Object.keys(submitDirty).sort();\n"
              + "process.stdout.write(JSON.stringify(out));\n")
    assert _node(script) == {
        "quick": {},
        "changed": {"header_optimization_id": 4, "advanced": {"optimization": {"geom_convergence": "Normal"}}},
        "dirty": ["adv-optimization-geom_convergence", "headerOptimization"],
    }


@needs_node
def test_the_defaults_fill_only_untouched_controls():
    reply = {"headers": {"confsearch": {"id": 1, "text": "c"}, "optimization": {"id": 9, "text": "o"},
                         "singlepoint": {"id": 3, "text": "s"}},
             "advanced": {"optimization": {"geom_convergence": "Tight", "nprocs": 16}}, "orca_version": "6.1",
             "inherited": {"headers": ["optimization"], "advanced": ["optimization"], "orca_version": True}}
    script = (_FAMILY_DOM + _method_vars() + _functions(*_FAMILY_FUNCTIONS)
              + "\nsubmitDirty = {headerSinglepoint: true, 'adv-optimization-nprocs': true};\n"
              + f"submitDefaults = {json.dumps(reply)};\napplySubmitDefaults(submitDefaults);\n"
              + "process.stdout.write(JSON.stringify(['headerConfsearch', 'headerOptimization', 'headerSinglepoint',"
              + " 'orcaVersion', 'adv-optimization-geom_convergence', 'adv-optimization-nprocs']"
              + ".map(function (id) { return els[id].value; }).concat([els.headerOptimization.options.length])));\n")
    # #9 is not offered (untagged): shown as the project's; the user's singlepoint and cores stay.
    assert _node(script) == ["id:1", "id:9", "id:6", "6.1", "Tight", "12", 3]


@needs_node
def test_a_stale_defaults_reply_is_dropped():
    script = (_FAMILY_DOM + _method_vars()
              + "var pending = {};\n"
              + "function apiJSON(label, url) { return new Promise(function (r) { pending[url] = r; }); }\n"
              + "var applied = [];\nfunction applySubmitDefaults(d) { applied.push(d.orca_version); }\n"
              + _functions("fetchSubmitDefaults", "setSubmitDefaultsNote")
              + "\n(async function () {\n"
              + "  els.project.value = 'a'; var first = fetchSubmitDefaults();\n"
              + "  els.project.value = 'b'; var second = fetchSubmitDefaults();\n"
              + "  pending['/api/submit-defaults?project=b']({project: 'u/b', orca_version: 'B'});\n"
              + "  pending['/api/submit-defaults?project=a']({project: 'u/a', orca_version: 'A'});\n"
              + "  await Promise.all([first, second]);\n"
              + "  process.stdout.write(JSON.stringify({applied: applied, kept: submitDefaults.orca_version}));\n"
              + "})();\n")
    assert _node(script) == {"applied": ["B"], "kept": "B"}


_FAMILY_REPLY = {"project": "u/p", "headers": {"confsearch": {"id": 2, "text": "c"},
                                                "optimization": {"id": 4, "text": "wb"},
                                                "singlepoint": {"id": 6, "text": "s"}},
                 "advanced": {"confsearch": {"nprocs": 32}, "optimization": {"geom_convergence": "Tight", "nprocs": 12},
                              "singlepoint": {}},
                 "orca_version": "6.1", "warnings": [],
                 "inherited": {"headers": ["confsearch", "optimization", "singlepoint"],
                               "advanced": ["confsearch", "optimization", "singlepoint"], "orca_version": True}}


@needs_node
def test_a_header_change_shows_the_settings_the_server_will_run():
    script = (_FAMILY_DOM + _method_vars() + _functions(*_FAMILY_FUNCTIONS)
              + f"\nsubmitDefaults = {json.dumps(_FAMILY_REPLY)};\napplySubmitDefaults(submitDefaults);\n"
              + "var geom = els['adv-optimization-geom_convergence'], out = [geom.value];\n"
              + "els.headerOptimization.value = 'id:7';\n"
              + "noteSubmitChange({isTrusted: true, target: els.headerOptimization}); out.push(geom.value);\n"
              + "els.headerOptimization.value = 'id:4';\n"
              + "noteSubmitChange({isTrusted: true, target: els.headerOptimization}); out.push(geom.value);\n"
              + "geom.value = 'VeryTight'; noteSubmitChange({isTrusted: true, target: geom});\n"
              + "els.headerOptimization.value = 'id:7';\n"
              + "noteSubmitChange({isTrusted: true, target: els.headerOptimization}); out.push(geom.value);\n"
              + "process.stdout.write(JSON.stringify(out));\n")
    # The project's Tight with its own header, the config's Normal with another; a user's own value stays.
    assert _node(script) == ["Tight", "Normal", "Tight", "VeryTight"]


@needs_node
@pytest.mark.parametrize("dirty", [True, False])
def test_another_project_drops_the_changes_and_the_added_options(dirty):
    other = {**_FAMILY_REPLY, "project": "u/q", "headers": {**_FAMILY_REPLY["headers"],
                                                           "singlepoint": {"id": 77, "text": "x"}}}
    script = (_FAMILY_DOM + _method_vars() + _functions(*_FAMILY_FUNCTIONS, "fetchSubmitDefaults")
              + "\nvar replies = " + json.dumps({"p": {**_FAMILY_REPLY, "headers": {
                  **_FAMILY_REPLY["headers"], "optimization": {"id": 99, "text": "untagged"}}}, "q": other}) + ";\n"
              + "function apiJSON(label, url) { return Promise.resolve(replies[url.split('=')[1]]); }\n"
              + "(async function () {\n"
              + "  await fetchSubmitDefaults();\n"
              + "  var added = els.headerOptimization.options.length;\n"
              + ("  els.orcaVersion.value = '7.0'; noteSubmitChange({isTrusted: true, target: els.orcaVersion});\n"
                 if dirty else "")
              + "  els.project.value = 'q'; await fetchSubmitDefaults();\n"
              + "  await fetchSubmitDefaults();  // a second reply for the same project keeps the note\n"
              + "  process.stdout.write(JSON.stringify({added: added, after: els.headerOptimization.options.length,\n"
              + "    dirty: Object.keys(submitDirty), orca: els.orcaVersion.value, sent: methodFields(),\n"
              + "    note: els.submitDefaultsNote.textContent}));\n"
              + "})();\n")
    out = _node(script)
    assert (out["added"], out["after"], out["dirty"], out["orca"], out["sent"]) == (3, 2, [], "6.1", {})
    assert ("Your method changes for u/p were reset: the form shows what u/q runs at." in out["note"]) is dirty


@needs_node
def test_a_defaults_error_and_warnings_are_shown():
    script = (_FAMILY_DOM + _method_vars() + _functions(*_FAMILY_FUNCTIONS, "fetchSubmitDefaults")
              + "\nvar fail = true;\n"
              + "function apiJSON() { return fail ? Promise.reject(new Error('orca_version: no')) : Promise.resolve("
              + json.dumps({**_FAMILY_REPLY, "warnings": ["ORCA 5.0 is gone."]}) + "); }\n"
              + "(async function () { await fetchSubmitDefaults(); var first = els.submitDefaultsNote.textContent;\n"
              + "  fail = false; await fetchSubmitDefaults();\n"
              + "  process.stdout.write(JSON.stringify([first, els.submitDefaultsNote.textContent,"
              + " els.submitDefaultsNote.classList.warn])); })();\n")
    assert _node(script) == ["Cannot show what p runs at: orca_version: no", "ORCA 5.0 is gone.", True]


def test_the_project_field_asks_for_its_defaults_and_header_saves_do_not():
    html = dashboard_source()
    assert "document.getElementById('project').addEventListener('change', fetchSubmitDefaults);" in html
    assert "submitDefaultsTimer = setTimeout(fetchSubmitDefaults, 300);" in html
    # A Header-manager save re-fills the selects from the last reply, keeping what the user picked.
    assert "else if (submitDefaults) applySubmitDefaults(submitDefaults);" in html
    assert "fetchProjectHeaders" not in html


@needs_node
def test_advanced_settings_reads_every_control_with_numbers_as_ints():
    controls = [
        {"id": "adv-confsearch-nprocs", "type": "number", "value": "32"},
        {"id": "adv-optimization-grid", "type": "select-one", "value": "DEFGRID3"},
        {"id": "adv-optimization-solvent", "type": "text", "value": "MeCN"},
        {"id": "adv-singlepoint-maxcore", "type": "number", "value": "1500"},
    ]
    script = ("var document = {querySelectorAll: function () { return %s; }};\n" % json.dumps(controls)
              + _functions("advancedSettings")
              + "\nprocess.stdout.write(JSON.stringify(advancedSettings()));\n")
    assert _node(script) == {
        "confsearch": {"nprocs": 32},
        "optimization": {"grid": "DEFGRID3", "solvent": "MeCN"},
        "singlepoint": {"maxcore": 1500},
    }


@needs_node
def test_advanced_summary_names_grid_scf_solvation_and_resources():
    adv = {
        "confsearch": {"nprocs": 32, "maxcore": 500},
        "optimization": {"grid": "DEFGRID3", "scf_convergence": "Tight", "geom_convergence": "Normal",
                         "ri": "RIJCOSX", "aux_basis": "def2/J", "solvation": "CPCM", "solvent": "MeCN",
                         "nprocs": 12, "maxcore": 2000},
        "singlepoint": {"grid": "DEFGRID3", "scf_convergence": "Tight", "ri": "RIJCOSX",
                        "aux_basis": "def2/J", "solvation": "CPCM", "solvent": "MeCN",
                        "nprocs": 8, "maxcore": 1500},
    }
    differs = json.loads(json.dumps(adv))
    differs["singlepoint"]["solvation"] = "omit"
    script = (_functions("advancedSummary")
              + f"\nprocess.stdout.write(advancedSummary({json.dumps(adv)}) + '\\n'"
              + f" + advancedSummary({json.dumps(differs)}));\n")
    out = _node_out(script)
    same, other = out.split("\n")
    assert same == "Advanced: DEFGRID3 · Tight SCF · CPCM(MeCN) · 12×2000 / 8×1500 MB"
    assert other == "Advanced: DEFGRID3 · Tight SCF · CPCM(MeCN) · 12×2000 / 8×1500 MB · singlepoint differs"


@needs_node
def test_submit_header_selects_skip_legacy_headers():
    custom = [
        {"id": 6, "kind": "optimization", "description": "full old", "text": "!x Opt Freq", "legacy": True},
        {"id": 7, "kind": "optimization", "description": "method", "text": "!x", "legacy": False},
        {"id": 8, "kind": "singlepoint", "description": "sp", "text": "!y", "legacy": False},
    ]
    script = ("var document = {createElement: function () { return {}; }};\n"
              + "var sel = {value: '', options: [], set innerHTML(v) { this.options = []; },"
              + " appendChild: function (o) { this.options.push(o); }};\n"
              + _functions("normalizeHeaderText", "populateHeaderSelect")
              + f"\npopulateHeaderSelect(sel, 'optimization', [], {json.dumps(custom)});\n"
              + "process.stdout.write(JSON.stringify(sel.options.map(function (o) { return o.value; })));\n")
    assert _node(script) == ["id:7"]


def test_the_headers_page_badges_legacy_headers():
    html = dashboard_source()
    assert "(c.legacy ? '<span class=\"badge badge-pending\"" in html
    assert ">legacy</span>" in html


def test_freq_is_no_longer_asked_of_the_optimisation_header(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    for gone in ('id="irHeaderNote"', "needs Freq in the optimisation header", "FREQ_RE",
                 "has no Freq"):
        assert gone not in html, gone


def _functions(*names: str) -> str:
    html = dashboard_source()
    return "\n".join(
        re.search(rf"\n( *)(?:async )?function {n}\(.*?\n\1\}}\n", html, re.S).group(0) for n in names
    )


@needs_node
@pytest.mark.parametrize("versions, value, label", [
    (["7.0"], "7.0", None),
    (["6.1", "7.0"], "", "each molecule's own (6.1, 7.0)"),
    (["5.2"], "5.2", "5.2"),
])
def test_extend_shows_the_molecules_orca_version_not_the_default(versions, value, label):
    # The select starts on the submit default 7.0; a mixed project must not show it.
    script = ("var sel = {value: '7.0', options: [{value: '6.1'}, {value: '7.0'}],"
              + " appendChild: function (o) { o.parentNode = this; this.options.push(o); },"
              + " removeChild: function (o) { this.options.splice(this.options.indexOf(o), 1); }};\n"
              + "var document = {getElementById: function () { return sel; },"
              + " createElement: function () { return {}; }};\n"
              + "var extendVersionOption = null;\n"
              + _functions("selectExtendVersion", "dropExtendVersionOption")
              + f"\nselectExtendVersion({json.dumps(versions)});\n"
              + "var shown = sel.value, added = extendVersionOption && extendVersionOption.textContent;\n"
              + "dropExtendVersionOption();\n"
              + "process.stdout.write(JSON.stringify([shown, added || null, sel.options.length]));\n")
    assert _node(script) == [value, label, 2]


@needs_node
@pytest.mark.parametrize("with_exports", [False, True])
def test_the_project_wipe_preview_lists_exports_only_when_ticked(with_exports):
    preview = {"rows": {"molecules": 2}, "files": {
        "measured_completely": True, "comp_data_human": "1 GB", "comp_data_dirs": 2,
        "export_human": "5 MB", "total_human": "1.005 GB"}}
    script = (_functions("adminEscape", "adminRowsLine", "atLeast", "projectWipeSummary")
              + f"\nprocess.stdout.write(projectWipeSummary('nho/p', {json.dumps(preview)}, "
              + f"{'true' if with_exports else 'false'}));\n")
    out = _node_out(script)
    assert ("exports    5 MB" in out) is with_exports
    assert ("total      1.005 GB" if with_exports else "total      1 GB") in out


@needs_node
@pytest.mark.parametrize("typed, sent", [("", False), ("p", False), ("nho/p", True)])
def test_export_and_delete_waits_for_the_project_name(typed, sent):
    script = ("var els = {};\n"
              "var document = {getElementById: function (id) {\n"
              "    return els[id] || (els[id] = {id: id, value: id === 'exportConfirmName' ? "
              + json.dumps(typed) + " : '', checked: false, textContent: '', style: {}});\n"
              "}};\n"
              "var currentProject = 'nho/p', exportDeletes = true, bodies = [];\n"
              "function projectPath(n) { return n; }\n"
              "async function startProjectJob(url, body) {\n"
              "    bodies.push(body); return {ok: false, detail: 'stop'};\n"
              "}\n"
              + _functions("runExport")
              + "\nrunExport().then(function () { process.stdout.write(JSON.stringify({\n"
              "    bodies: bodies, text: els.exportModalFeedback.textContent,\n"
              "    disabled: !!els.exportConfirmBtn.disabled})); });\n")
    out = _node(script)
    if sent:
        assert out["bodies"] == [{"confirm": "nho/p", "all_conformers": False, "keep_gbw": False}]
    else:
        assert out["bodies"] == []
        assert out["text"] == "Type the project name exactly to confirm."
        assert not out["disabled"]


@needs_node
@pytest.mark.parametrize("molecules, archived, text", [
    (3, 3, "3 molecules archived, 7 files"),
    (2, 10, "10 molecules archived (2 this run), 7 files"),
])
def test_a_resumed_archive_reports_every_archived_molecule(molecules, archived, text):
    result = {"molecules": molecules, "archived": archived, "files_copied": 7, "root": "/x"}
    script = ("var els = {};\n"
              "var document = {getElementById: function (id) {\n"
              "    return els[id] || (els[id] = {id: id, value: id === 'exportConfirmName' ? 'nho/p' : '',"
              " checked: false, textContent: '', innerHTML: '', style: {}});\n"
              "}};\n"
              "var currentProject = 'nho/p', exportDeletes = true;\n"
              "function projectPath(n) { return n; }\n"
              "function setTimeout() {}\n"
              "function invalidateProjects() {}\n"
              "async function startProjectJob() { return {ok: true, project: 'nho/p', job: {id: 1}}; }\n"
              "async function pollProjectJob(p, id, h) { h.onSuccess({result: " + json.dumps(result) + "}); }\n"
              + _functions("escHtml", "runExport")
              + "\nrunExport().then(function () { process.stdout.write(els.exportModalFeedback.innerHTML); });\n")
    out = _node_out(script)
    assert out == f"Exported and deleted <strong>nho/p</strong>: {text} → <code>/x</code>."


# ── Loading overlay ─────────────────────────────────────────────────────

_DOM_STUB = """
function El(id) {
    var cls = {};
    this.id = id; this.style = {}; this.textContent = ''; this.inert = false; this.attrs = {}; this.on = {};
    this.classList = {
        add: function (c) { cls[c] = true; }, remove: function (c) { delete cls[c]; },
        toggle: function (c, on) { if (on) cls[c] = true; else delete cls[c]; },
        contains: function (c) { return !!cls[c]; },
    };
}
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.removeAttribute = function (k) { delete this.attrs[k]; };
El.prototype.remove = function () {};
El.prototype.addEventListener = function (t, f) { this.on[t] = f; };
El.prototype.insertAdjacentHTML = function (where, html) { this.inserted = html; };
var els = {};
var slots = [];
var document = {
    activeElement: null, body: {},
    getElementById: function (id) { return els[id] || (els[id] = new El(id)); },
    querySelector: function (sel) {
        if (sel.indexOf('cancelled-note') !== -1) return null;
        return els[sel] || (els[sel] = new El(sel));
    },
    querySelectorAll: function () { return slots; },
    addEventListener: function () {},
    createElement: function () { return { getContext: function () { return {}; } }; },
};
function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
// Past the grace that ends a session.
function idle() { return sleep(LOADING_GRACE_MS + 20); }
// As in Chrome, a body is parsed only after a timer tick.
['text', 'json', 'arrayBuffer'].forEach(function (k) {
    var read = Response.prototype[k];
    Response.prototype[k] = function () {
        var self = this;
        return sleep(0).then(function () { return read.call(self); });
    };
});
// Each call parks until the test settles it; an abort rejects it as fetch does.
var calls = [];
globalThis.fetch = function (url, opts) {
    return new Promise(function (resolve, reject) {
        var call = { url: url, opts: opts || {}, reject: reject,
                     resolve: function (body, headers, status) {
                         resolve(new Response(body, { headers: headers || {}, status: status || 200 }));
                     } };
        if (call.opts.signal) call.opts.signal.addEventListener('abort', function () {
            reject(new DOMException('The user aborted a request.', 'AbortError'));
        });
        calls.push(call);
    });
};
function seen() {
    var $ = function (id) { return document.getElementById(id); }, o = $('loadingOverlay');
    return { blocked: o.style.display === 'flex', visible: o.classList.contains('visible'),
             inert: document.querySelector('.app').inert && document.querySelector('.top-fabs').inert,
             label: $('loadingLabel').textContent, hang: $('loadingHang').style.display === 'flex',
             hangText: $('loadingHangText').textContent,
             indeterminate: $('loadingBar').classList.contains('indeterminate'), width: $('loadingFill').style.width };
}
var out = {};
"""


IDENTITY_KNOWN = "var identityKnown = true, submitInvalid = false, extendArchived = false;"


def _loading_block() -> str:
    html = dashboard_source()
    start = html.index("// ── Loading overlay")
    return html[start:html.index("// ── Sidebar hash routing", start)]


def _run_overlay(body: str, *extra: str) -> dict:
    script = (_DOM_STUB + _loading_block() + "\n".join(extra)
              + "\nLOADING_DELAY_MS = 30; LOADING_HANG_MS = 200; LOADING_GRACE_MS = 20;\n"
              + "(async function () {\n" + body + "\n})().then(function () {"
              + " process.stdout.write(JSON.stringify(out)); }, function (e) { console.error(e); process.exit(1); });\n")
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@needs_node
def test_a_user_load_blocks_at_once_and_shows_after_the_delay():
    out = _run_overlay("""
        var p = loadingFetch('Loading molecules…', '/api/x');
        out.start = seen();
        await sleep(60);
        out.later = seen();
        calls[0].resolve('{"a": 1}');
        out.body = await (await p).json();
        await idle();
        out.done = seen();
        out.signal = calls[0].opts.signal instanceof AbortSignal;
    """)
    assert out["start"]["blocked"] and out["start"]["inert"] and not out["start"]["visible"]
    assert out["later"]["visible"] and out["later"]["label"] == "Loading molecules…"
    assert out["later"]["indeterminate"]
    assert out["body"] == {"a": 1} and out["signal"]
    assert not out["done"]["blocked"] and not out["done"]["inert"]


@needs_node
def test_each_overlay_picks_one_of_the_animals_at_random():
    out = _run_overlay("""
        var draws = [0.99, 0, 0.5];
        Math.random = function () { return draws.shift(); };
        out.picked = [];
        for (var i = 0; i < 3; i++) {
            var p = loadingFetch('Loading…', '/api/x');
            out.picked.push(document.getElementById('loadingCard').attrs['data-animal']);
            calls[i].resolve('{}');
            await p;
            await idle();
        }
    """)
    assert out["picked"] == ["orca", "rabbit", "hedgehog"]


def test_every_animal_has_a_drawing():
    html = dashboard_source()
    for animal in ("rabbit", "hedgehog", "orca"):
        assert f'<svg class="loading-animal la-{animal}"' in html
        assert f'.loading-card[data-animal="{animal}"] .la-{animal}' in html

@needs_node
def test_polling_and_timers_never_show_the_overlay():
    out = _run_overlay("""
        var polled = fetchFailed();
        var admin = sendJSON('GET', '/api/wipe-status');
        await sleep(60);
        out.polling = seen();
        calls.forEach(function (c) { c.resolve('[]'); });
        await polled; await admin;
        out.signals = calls.map(function (c) { return !!c.opts.signal; });
        var nav = fetchFailed(true);
        await sleep(60);
        out.nav = seen();
        calls[2].resolve('[]');
        await nav;
    """, _functions("escHtml", "fmtTime", "markStale", "pollRead", "fetchFailed", "sendJSON"))
    assert not out["polling"]["blocked"] and not out["polling"]["inert"]
    assert out["signals"] == [False, False]
    assert out["nav"]["visible"] and out["nav"]["label"] == "Loading failed entrypoints…"


def test_the_polling_paths_call_plain_fetch():
    html = dashboard_source()
    assert "setInterval(pollTick, POLL_INTERVAL);" in html
    assert "await Promise.allSettled([fetchOverview(), fetchQueue(), fetchJobs(), fetchFailed()])" in html
    for name in ("fetchOverview", "fetchQueue", "fetchJobs", "fetchJobTable", "pollProjectJob", "adminPollUsage",
                 "refreshRemovalBanner", "pollOnce", "refreshAll", "pollTick"):
        body = _functions(name)
        assert "loadingFetch" not in body and "withLoading" not in body, name
        assert not re.search(r"sendJSON\([^)]*,[^)]*,[^)]*,", body), name
    # The timers that reload after a wipe or an archive pass no ui flag.
    assert "if (onDone) { onDone(); } else { loadAdminPage(); fetchProjects(); }" in html
    assert "setTimeout(function () { closeExportModal(); fetchProjects(); }, 1800);" in html


# ── Fetch errors and polling ───────────────────────────────────────────

_REPLIES_STUB = r"""
var location = { pathname: '/', hash: '#status', assigned: [],
                 assign: function (u) { this.assigned.push(u); } };
var store = {};
var sessionStorage = { getItem: function (k) { return k in store ? store[k] : null; },
                       setItem: function (k, v) { store[k] = String(v); }, removeItem: function (k) { delete store[k]; } };
El.prototype.dispatchEvent = function (e) { (this.fired = this.fired || []).push(e.type); if (this.on[e.type]) this.on[e.type](e); };
// The submit form's fields, as form.elements.
function field(id, type, value, more) {
    var el = document.getElementById(id);
    el.type = type; el.value = value; el.checked = false; el.disabled = false; el.readOnly = false;
    return Object.assign(el, more || {});
}
document.getElementById('submitForm').elements = [];
var extendMode = null;
// url -> {status, body, headers}; a string body is sent as is; hang: never answers until released.
var replies = {}, hits = [], hung = [];
globalThis.fetch = function (url, opts) {
    hits.push(url);
    var r = replies[url] || { status: 200, body: [] };
    var resp = function () { return new Response(typeof r.body === 'string' ? r.body : JSON.stringify(r.body),
                                                 { status: r.status, headers: r.headers }); };
    if (r.hang) return new Promise(function (resolve) { hung.push(function () { resolve(resp()); }); });
    return Promise.resolve(resp());
};
"""


def _polling_code() -> str:
    html = dashboard_source()
    start = html.index("// ── Data fetching")
    fetching = html[start:html.index("// ── Project Overview ──", start)]
    start = html.index("// ── Refresh orchestration")
    refresh = html[start:html.index("// Manual refresh", start)]
    return (_REPLIES_STUB + "var POLL_INTERVAL = 5000;\n"
            + "var submitDirty = {};\nasync function fetchSubmitDefaults() {}\n"
            + _functions("escHtml", "fmtTime", "setConnected", "saveSubmitForm", "restoreSubmitForm")
            + _submit_form_key() + fetching + refresh)


def _method_vars() -> str:
    """The submit form's method-family state (submit.js), without its listeners."""
    html = dashboard_source()
    start = html.index("var SUBMIT_HEADER_SELECTS")
    return html[start:html.index("\nfunction isMethodControl", start)] + "\n"


def _submit_form_key() -> str:
    html = dashboard_source()
    return re.search(r"\n *var SUBMIT_FORM_KEY = [^\n]*\n", html).group(0)


def _good_poll():
    return {
        "/api/overview": {"status": 200, "body": {"molecules": 9, "job_groups": {"running": 3, "pending": 2},
                                                   "tasks": {"failed": 1}, "queue_length": 4}},
        "/api/queue": {"status": 200, "body": [{"id": 11, "smiles": "CCO", "priority": 1}]},
        _RUNNING: {"status": 200, "body": [], "headers": {"X-Total-Count": "0"}},
        _PENDING: {"status": 200, "body": [], "headers": {"X-Total-Count": "0"}},
    }


_RUNNING = "/api/jobs?status=running&limit=200"
_PENDING = "/api/jobs?status=pending&limit=200"
_POLLED = ["/api/overview", "/api/queue", _PENDING, _RUNNING, "/api/entrypoints/failed"]


@needs_node
def test_a_polled_401_stays_on_the_page_offers_sign_in_and_stops_polling():
    out = _run_overlay("""
        var smiles = field('smiles', 'textarea', 'CCO\\nc1ccccc1');
        %s.forEach(function (u) { replies[u] = { status: 401, body: { detail: 'Authentication required.' } }; });
        await refreshAll();
        var seen = hits.length;
        await refreshAll();
        pollTick();
        await sleep(20);
        out.more = hits.length - seen;
        out.assigned = location.assigned;
        out.smiles = smiles.value;
        out.status = document.getElementById('statusText').innerHTML;
        out.dot = document.getElementById('statusDot').className;
        out.running = String(document.getElementById('cardRunning').textContent);
    """ % json.dumps(_POLLED), _polling_code())
    assert out["assigned"] == [] and out["more"] == 0
    assert out["smiles"] == "CCO\nc1ccccc1"
    assert "disconnected" in out["dot"]
    assert 'href="/login?next=%2F%23status"' in out["status"] and "Session expired" in out["status"]
    assert out["running"] == ""


@needs_node
def test_after_a_polled_401_a_good_user_load_reconnects_and_polling_resumes():
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        %s.forEach(function (u) { replies[u] = { status: 401, body: { detail: 'Authentication required.' } }; });
        await refreshAll();
        out.expired = $('statusText').innerHTML;
        // Signed in again in another tab: the next load the user starts succeeds.
        replies = GOOD;
        await loadingFetch('Loading…', '/api/x');
        await idle();
        var seen = hits.length;
        pollTick();
        await sleep(20);
        out.polled = hits.slice(seen).sort();
        out.text = $('statusText').textContent;
        out.dot = $('statusDot').className;
        out.running = String($('cardRunning').textContent);
        out.assigned = location.assigned;
    """ % json.dumps(_POLLED), _polling_code(), "var GOOD = %s;" % json.dumps(_good_poll()))
    assert "Session expired" in out["expired"]
    assert out["polled"] == sorted(_POLLED)
    assert out["text"] == "Connected" and "disconnected" not in out["dot"]
    assert out["running"] == "3" and out["assigned"] == []


@needs_node
def test_a_user_started_401_saves_the_form_and_restores_it_once():
    out = _run_overlay("""
        var form = document.getElementById('submitForm');
        form.elements = [field('smiles', 'textarea', 'CCO'), field('project', 'text', 'nho/p'),
                         field('requestT1', 'checkbox', 'on', { checked: true }),
                         field('adv-optimization-grid', 'select-one', 'DEFGRID3'),
                         field('priority', 'number', ''), field('author', 'text', 'nho', { readOnly: true })];
        replies['/api/x'] = { status: 401, body: { detail: 'Authentication required.' } };
        try { await loadingFetch('Loading…', '/api/x'); } catch (_) {}
        try { await loadingFetch('Loading…', '/api/x'); } catch (_) {}
        await idle();
        out.assigned = location.assigned;
        out.saved = Object.keys(store).length;
        // The reloaded page: a fresh form.
        form.elements.forEach(function (el) { el.value = ''; el.checked = false; el.fired = []; });
        await restoreSubmitForm();
        out.values = form.elements.map(function (el) { return el.type === 'checkbox' ? el.checked : el.value; });
        out.fired = document.getElementById('smiles').fired;
        out.left = Object.keys(store).length;
        document.getElementById('smiles').value = '';
        await restoreSubmitForm();
        out.again = document.getElementById('smiles').value;
        // Extend mode comes back through enterExtendMode.
        var extended = [];
        globalThis.enterExtendMode = async function (p) { extended.push(p); };
        extendMode = { project: 'nho/q' };
        saveSubmitForm();
        extendMode = null;
        await restoreSubmitForm();
        out.extended = extended;
        // What the user changed stays theirs across the sign-in; the defaults are asked for afterwards.
        submitDirty = { 'adv-optimization-grid': true };
        saveSubmitForm();
        submitDirty = {};
        await restoreSubmitForm();
        out.dirty = Object.keys(submitDirty);
        out.defaultsAsked = defaultsAsked;
    """, _REPLIES_STUB, "var submitDirty = {}, defaultsAsked = 0;\n"
         "async function fetchSubmitDefaults() { defaultsAsked++; }\n",
        _functions("saveSubmitForm", "restoreSubmitForm"), _submit_form_key())
    assert out["assigned"] == ["/login?next=%2F%23status"]
    assert out["saved"] == 1
    assert out["values"] == ["CCO", "nho/p", True, "DEFGRID3", "", ""]
    assert "input" in out["fired"]
    assert out["left"] == 0 and out["again"] == ""
    assert out["extended"] == ["nho/q"]
    assert out["dirty"] == ["adv-optimization-grid"] and out["defaultsAsked"] == 4


@needs_node
def test_a_failed_poll_shows_disconnected_and_keeps_the_last_values():
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        function snap() {
            return { text: $('statusText').textContent, dot: $('statusDot').className,
                     running: String($('cardRunning').textContent), queue: $('queueBody').innerHTML,
                     stale: ['cardRunning', 'cardMolecules', 'queueBody'].map(function (id) {
                         return $(id).classList.contains('stale'); }),
                     last: $('lastUpdated').textContent };
        }
        replies = GOOD;
        await refreshAll();
        out.good = snap();
        $('lastUpdated').textContent = 'good';
        replies = { '/api/overview': { status: 500, body: { detail: 'database is locked' } },
                    '/api/queue': { status: 502, body: '<html>Bad gateway</html>' } };
        await refreshAll();
        out.bad = snap();
        out.reason = $('statusText').title;
        replies = GOOD;
        await refreshAll();
        out.back = snap();
    """, _polling_code(), "var GOOD = %s;" % json.dumps(_good_poll()))
    good, bad, back = out["good"], out["bad"], out["back"]
    assert good["text"] == "Connected" and good["running"] == "3" and "CCO" in good["queue"]
    assert good["stale"] == [False, False, False] and good["last"]
    assert bad["text"] == "Disconnected" and "disconnected" in bad["dot"]
    assert bad["running"] == "3" and bad["queue"] == good["queue"]
    assert bad["stale"] == [True, True, True] and bad["last"] == "good"
    assert out["reason"] == "database is locked"
    assert back["text"] == "Connected" and "disconnected" not in back["dot"]
    assert back["stale"] == [False, False, False] and back["last"] != "good"


@needs_node
def test_a_hanging_poll_shows_disconnected_after_three_missed_ticks():
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        replies = Object.assign({}, GOOD, { '/api/overview': Object.assign({ hang: true }, GOOD['/api/overview']) });
        out.dots = [];
        for (var i = 0; i < 4; i++) {
            pollTick();
            await sleep(10);
            out.dots.push(String($('statusDot').className).indexOf('disconnected') !== -1);
        }
        out.requests = hits.length;
        hung.forEach(function (f) { f(); });
        await sleep(20);
        out.after = $('statusText').textContent;
    """, _polling_code(), "var GOOD = %s;" % json.dumps(_good_poll()))
    # The first tick starts the poll; the next three miss it.
    assert out["dots"] == [False, False, False, True]
    assert out["requests"] == len(_POLLED)
    assert out["after"] == "Connected"


@needs_node
def test_the_job_tables_ask_for_their_status_and_say_how_many_more():
    """150 running jobs among 300: the tables once filtered the newest 100 jobs and missed most."""
    def jobs(status, ids):
        return [{"id": i, "task_id": i, "attempt": 1, "slurm_jobid": str(9000 + i), "slurm_status": status}
                for i in ids]
    replies = _good_poll()
    replies["/api/overview"]["body"]["job_groups"] = {"running": 150, "pending": 260}
    replies[_RUNNING] = {"status": 200, "body": jobs("COMPLETING", range(150, 0, -1)), "headers": {"X-Total-Count": "150"}}
    replies[_PENDING] = {"status": 200, "body": jobs("SUBMITTING", range(500, 300, -1)), "headers": {"X-Total-Count": "260"}}
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        replies = GOOD;
        await refreshAll();
        out.text = $('statusText').textContent;
        out.card = [String($('cardRunning').textContent), String($('cardPending').textContent)];
        out.running = $('runningJobsBody').innerHTML;
        out.pending = $('pendingJobsBody').innerHTML;
        replies = Object.assign({}, GOOD);
        replies[RUNNING] = { status: 200, body: [], headers: { 'X-Total-Count': '0' } };
        await refreshAll();
        out.none = $('runningJobsBody').innerHTML;
    """, _polling_code(), "var GOOD = %s, RUNNING = %s;" % (json.dumps(replies), json.dumps(_RUNNING)))
    assert out["text"] == "Connected" and out["card"] == ["150", "260"]
    assert out["running"].count("<tr>") == 150 and "more" not in out["running"]
    assert "<td>9001</td>" in out["running"] and "<td>9150</td>" in out["running"]
    assert out["pending"].count("<tr>") == 201 and out["pending"].endswith("+60 more</td></tr>")
    assert "No running jobs" in out["none"]


@needs_node
@pytest.mark.parametrize("reply", [{"status": 500, "body": {"detail": "database is locked"}},
                                   {"status": 401, "body": {"detail": "Authentication required."}}])
def test_a_smiles_check_that_errored_is_neutral_retried_and_a_real_answer_is_cached(reply):
    html = dashboard_source()
    start = html.index("// ── Live SMILES validation")
    block = html[start:html.index("// ── Headers: fetch", start)]
    out = _run_overlay("""
        var input = document.getElementById('smiles'), hint = document.getElementById('smilesHint');
        var submit = document.getElementById('submitBtn');
        async function check(value) {
            input.value = value;
            input.on.input();
            await sleep(400);
            return hint.textContent;
        }
        replies['/api/validate-smiles-batch'] = REPLY;
        out.first = await check('CCO');
        out.firstState = hint.className;
        out.firstDisabled = !!submit.disabled;
        out.gate = window.lastSmilesResults.map(function (x) { return !!(x.result.valid || x.result.unchecked); });
        replies['/api/validate-smiles-batch'] = { status: 200, body: [{ valid: true, atoms: 9, heavy_atoms: 3,
                                                                         charge: 0, multiplicity: 1, canonical: 'CCO' }] };
        out.second = await check('CCO ');
        out.third = await check('CCO');
        out.hits = hits.length;
        out.assigned = location.assigned;
        out.refreshed = refreshed;
    """, _REPLIES_STUB, "var window = globalThis; var refreshed = 0; function refreshAll() { refreshed++; }",
        IDENTITY_KNOWN,
        "var REPLY = %s;" % json.dumps(reply), _functions("escHtml", "setConnected"), block)
    assert out["first"].startswith("Could not check") and reply["body"]["detail"] in out["first"]
    assert "unchecked" in out["firstState"] and "invalid" not in out["firstState"]
    assert not out["firstDisabled"] and out["gate"] == [True]
    assert out["second"].startswith("OK — 9 atoms") and out["third"] == out["second"]
    assert out["hits"] == 2 and out["assigned"] == []
    # A good reply after a 401 reconnects and polls once.
    assert out["refreshed"] == (1 if reply["status"] == 401 else 0)


@needs_node
def test_a_pasted_list_is_checked_100_lines_a_request_and_each_line_once():
    html = dashboard_source()
    start = html.index("// ── Live SMILES validation")
    block = html[start:html.index("// ── Headers: fetch", start)]
    out = _run_overlay("""
        var input = document.getElementById('smiles'), hint = document.getElementById('smilesHint');
        var sent = [];
        globalThis.fetch = function (url, opts) {
            var lines = JSON.parse(opts.body).smiles_list;
            sent.push([url, lines.length]);
            return Promise.resolve(new Response(JSON.stringify(lines.map(function (s) {
                return { valid: s !== 'bad', error: s === 'bad' ? 'RDKit could not parse' : null };
            }))));
        };
        async function paste(lines) {
            input.value = lines.join('\\n');
            input.on.input();
            await sleep(400);
        }
        var lines = [];
        for (var i = 0; i < 230; i++) lines.push('C'.repeat(i + 1));
        await paste(lines.concat(lines.slice(0, 20), ['bad']));
        out.sent = sent.slice();
        out.gate = window.lastSmilesResults.length;
        out.hint = hint.textContent;
        await paste(lines.concat(['CCO']));
        out.again = sent.slice(out.sent.length);
    """, _REPLIES_STUB, "var window = globalThis;", IDENTITY_KNOWN, _functions("escHtml", "setConnected"), block)
    assert out["sent"] == [["/api/validate-smiles-batch", 100]] * 2 + [["/api/validate-smiles-batch", 31]]
    assert out["gate"] == 251 and out["hint"].startswith("1/251 invalid")
    assert out["again"] == [["/api/validate-smiles-batch", 1]]


@needs_node
def test_overlapping_loads_keep_one_overlay_until_the_last_ends():
    out = _run_overlay("""
        var a = loadingFetch('First…', '/a');
        var b = loadingFetch('Second…', '/b');
        await sleep(60);
        out.both = seen();
        calls[0].resolve('a');
        await a;
        await sleep(5);
        out.one = seen();
        calls[1].resolve('b');
        await b;
        await idle();
        out.none = seen();
        // Back to back, as in a multi-step load: no gap while the body is parsed.
        var app = document.querySelector('.app'), inert = [];
        Object.defineProperty(app, 'inert', { get: function () { return inert[inert.length - 1]; },
                                              set: function (v) { inert.push(v); } });
        var c = loadingFetch('Third…', '/c');
        calls[2].resolve('c');
        await (await c).text();
        var d = loadingFetch('Fourth…', '/d');
        out.chained = seen();
        calls[3].resolve('d');
        await d;
        await idle();
        out.end = seen();
        out.inert = inert;
    """)
    assert out["both"]["visible"] and out["both"]["label"] == "Second…"
    assert out["one"]["visible"] and out["one"]["label"] == "Second…"
    assert not out["none"]["blocked"]
    assert out["chained"]["blocked"] and out["chained"]["label"] == "Fourth…"
    assert not out["end"]["blocked"] and out["inert"] == [True, False]


@needs_node
def test_an_error_clears_the_overlay():
    out = _run_overlay("""
        var p = loadingFetch('Loading…', '/x');
        var w = withLoading('Working…', function () { throw new Error('boom'); })
            .catch(function (e) { return e.message; });
        await sleep(60);
        calls[0].reject(new TypeError('Failed to fetch'));
        try { await p; } catch (e) { out.error = e.name + ': ' + e.message; }
        out.thrown = await w;
        await idle();
        out.after = seen();
    """)
    assert out["error"] == "TypeError: Failed to fetch" and out["thrown"] == "boom"
    assert not out["after"]["blocked"] and not out["after"]["visible"] and not out["after"]["inert"]


@needs_node
def test_cancel_after_the_hang_delay_aborts_and_the_page_recovers():
    out = _run_overlay("""
        var steps = [];
        var flow = withLoading('Loading molecules…', async function (live) {
            try { await loadingFetch('Loading projects…', '/a'); } catch (e) { steps.push(e.name); }
            if (live()) steps.push('went on');
        });
        var post = loadingFetch('Submitting…', '/b', { method: 'POST' });
        slots = [{ tagName: 'TD', textContent: 'Loading...', innerHTML: 'Loading...' },
                 { tagName: 'OPTION', textContent: 'Loading...' },
                 { tagName: 'DIV', textContent: 'No molecules yet.', innerHTML: 'No molecules yet.' }];
        await sleep(100);
        out.early = seen();
        await sleep(150);
        out.hung = seen();
        els.loadingCancel.on.click();
        out.cancelled = seen();
        try { await post; } catch (e) { out.post = e.name + ': ' + e.message; }
        await flow;
        out.steps = steps;
        await sleep(5);
        out.slots = [slots[0].innerHTML, slots[1].textContent, slots[2].innerHTML];
        out.note = document.querySelector('.page.active .page-header').inserted;
        out.aborted = calls.map(function (c) { return c.opts.signal.aborted; });
        // Next load starts clean.
        var next = loadingFetch('Again…', '/c');
        await sleep(60);
        out.next = seen();
        calls[2].resolve('ok');
        out.text = await (await next).text();
        await idle();
        out.end = seen();
    """)
    assert not out["early"]["hang"]
    assert out["hung"]["hang"] and "server may still finish" in out["hung"]["hangText"]
    assert not out["cancelled"]["blocked"] and not out["cancelled"]["inert"]
    assert out["post"] == "AbortError: Cancelled."
    assert out["steps"] == ["AbortError"] and out["aborted"] == [True, True]
    assert "data-retry" in out["slots"][0] and "Cancelled" in out["slots"][0]
    assert out["slots"][1:] == ["Cancelled", "No molecules yet."]
    assert "cancelled-note" in out["note"] and "data-retry" in out["note"]
    assert out["next"]["visible"] and not out["next"]["hang"] and out["next"]["label"] == "Again…"
    assert out["text"] == "ok" and not out["end"]["blocked"]


@needs_node
def test_the_bar_follows_the_streamed_bytes_across_requests():
    out = _run_overlay("""
        function stream() {
            var s = {};
            s.body = new ReadableStream({ start: function (c) { s.c = c; } });
            return s;
        }
        var a = stream(), b = stream();
        var pa = loadingFetch('A…', '/a');
        var pb = loadingFetch('B…', '/b');
        calls[0].resolve(a.body, { 'Content-Length': '10' });
        await sleep(5);
        a.c.enqueue(new Uint8Array(5));
        await sleep(5);
        out.waiting = seen();
        calls[1].resolve(b.body, { 'Content-Length': '30' });
        await sleep(5);
        out.both = seen();
        b.c.enqueue(new Uint8Array(30)); b.c.close();
        await sleep(5);
        out.later = seen();
        a.c.enqueue(new Uint8Array(5)); a.c.close();
        out.sizes = [(await (await pa).arrayBuffer()).byteLength, (await (await pb).arrayBuffer()).byteLength];
    """)
    assert out["waiting"]["indeterminate"]
    assert not out["both"]["indeterminate"] and out["both"]["width"] == "12.5%"
    assert out["later"]["width"] == "87.5%"
    assert out["sizes"] == [10, 30]


@needs_node
def test_molecule_rows_go_in_by_chunks_and_structures_wait_for_the_observer():
    out = _run_molecules("""
        var tbody = new Body();
        molsRender.token = 1;
        molsRender.observer = { observe: function () { observed++; } };
        appendMolChunks(tbody, groups(120), 1, 0);
        out.first = tbody.children.length;
        out.queued = timers.length;
        flush();
        out.all = tbody.children.length;
        out.observed = observed; out.drawn = drawn;
        // A newer load stops the old one after its current chunk.
        var stale = new Body();
        molsRender.observer = null;
        appendMolChunks(stale, groups(120), 1, 0);
        molsRender.token = 2;
        flush();
        out.stale = stale.children.length;
        out.drawnWithoutObserver = drawn;
    """)
    assert out["first"] == 50 and out["queued"] == 1 and out["all"] == 120
    assert out["observed"] == 120 and out["drawn"] == 0
    assert out["stale"] == 50 and out["drawnWithoutObserver"] == 50


@needs_node
def test_a_project_load_unticks_the_boxes_and_a_newer_load_wins():
    out = _run_molecules("""
        els.showEnergies.checked = true; els.showDensities.checked = true; els.showDownloads.checked = true;
        var a = loadMoleculesPage();
        out.unticked = [els.showEnergies.checked, els.showDensities.checked, els.showDownloads.checked];
        fetches[0].resolve(molecules(2, 'A'));
        await a;
        out.observers = observers.length;
        // B is overtaken by C while its fetch is in flight.
        var b = loadMoleculesPage();
        out.disconnected = observers[0].disconnected;
        var c = loadMoleculesPage();
        fetches[2].resolve(molecules(3, 'C'));
        await c;
        fetches[1].resolve(molecules(3, 'B'));
        await b;
        flush();
        out.urls = fetches.map(function (f) { return f.url; });
        out.rows = els.moleculesTableBody.children.map(function (r) { return r.smiles; });
        out.observed = observers.map(function (o) { return o.observed; });
    """)
    assert out["unticked"] == [False, False, False]
    assert out["urls"] == ["/api/projects/p/molecules-detail"] * 3
    assert out["observers"] == 1 and out["disconnected"] is True
    assert out["rows"] == ["C0", "C1", "C2"] and out["observed"] == [2, 3]


@needs_node
def test_energies_that_land_mid_chunking_reach_the_later_chunks():
    out = _run_molecules("""
        var page = loadMoleculesPage();
        fetches[0].resolve(molecules(120, 'M'));
        await page;
        out.first = els.moleculesTableBody.children.length;
        els.showEnergies.checked = true;
        var ticked = applySpExtras();
        for (var n = 0; fetches.length < 2 && n < 100; n++) await null;
        fetches[1].resolve({ tasks: { 7: { energy: -1.5, gibbs: null } } });
        await ticked;
        flush();
        var rows = els.moleculesTableBody.children;
        out.all = rows.length;
        out.withE = rows.filter(function (r) { return r.extra.indexOf('E -1.500000 Eh') !== -1; }).length;
        out.urls = fetches.map(function (f) { return f.url; });
    """)
    assert out["first"] == 50 and out["all"] == 120
    assert out["withE"] == 120
    assert out["urls"][1] == "/api/projects/p/sp-energies"


@needs_node
def test_an_unsuccessful_optimisation_has_no_conformer_number():
    out = _run_molecules("""
        var page = loadMoleculesPage();
        fetches[0].resolve({ molecules: [{ id: 1, smiles: 'C', states: [{ description: 'S0', charge: 0, multiplicity: 1,
            conformers: [{ index: null, optimization: 'failed', tasks: {} },
                         { index: 1, optimization: 'successful', tasks: {} }] }] }] });
        await page;
        flush();
        out.conf = els.moleculesTableBody.children.map(function (r) { return /class="mol-conf"[^>]*>(.*?)<\\/td>/.exec(r.html)[1]; });
    """)
    assert "—" in out["conf"][0] and "null" not in out["conf"][0]
    assert out["conf"][1] == "1"


_MOLECULES_STUB = r"""
// Rows as objects; enough of tbody for loadMoleculesPage and appendMolChunks.
function Body() { this.children = []; }
Object.defineProperty(Body.prototype, 'innerHTML', { set: function (v) {
    var self = this;
    this.children = v.split('</tr>').filter(Boolean).map(function (r) {
        var m = /data-smiles="([^"]*)"/.exec(r), t = /class="sp-extra" data-tid="(\d+)"/.exec(r);
        return { html: r, parent: self, smiles: m ? m[1] : null, tid: t ? t[1] : null, extra: '' };
    });
} });
Object.defineProperty(Body.prototype, 'firstChild', { get: function () { return this.children[0] || null; } });
Body.prototype.appendChild = function (n) {
    if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1);
    n.parent = this;
    this.children.push(n);
};
Body.prototype.querySelectorAll = function (sel) {
    return this.children.filter(function (c) { return sel === 'div.struct' ? c.smiles !== null : c.tid !== null; })
        .map(function (c) {
            var el = { row: c, dataset: { tid: c.tid, type: 'singlepoint', smiles: c.smiles } };
            Object.defineProperty(el, 'innerHTML', { set: function (v) { c.extra = v; } });
            return el;
        });
};
var els = {
    moleculesTableBody: new Body(), projectSelectMols: { value: 'p' }, showEnergies: { checked: false },
    showDensities: { checked: false }, showDownloads: { checked: false }, spExtrasStatus: { textContent: '' },
    moleculesEmptyState: { style: {} }, moleculesTableWrapper: { style: {} },
};
var document = {
    createElement: function () { return new Body(); },
    getElementById: function (id) { return els[id]; },
    querySelectorAll: function () { return els.moleculesTableBody.querySelectorAll('.sp-extra'); },
};
var observers = [];
var window = { IntersectionObserver: function () {
    this.observed = 0; this.disconnected = false;
    this.observe = function () { this.observed++; };
    this.disconnect = function () { this.disconnected = true; };
    observers.push(this);
} };
var IntersectionObserver = window.IntersectionObserver;
var drawn = 0, observed = 0;
function drawStructureInto() { drawn++; }
function projectPath(n) { return n; }
function withLoading(label, fn) { return Promise.resolve().then(function () { return fn(function () { return true; }); }); }
var fetches = [];
function loadingFetch(label, url) {
    return new Promise(function (resolve) {
        fetches.push({ url: url, resolve: function (body, status) {
            resolve(new Response(JSON.stringify(body), { status: status || 200 })); } });
    });
}
function molecules(n, prefix) {
    var out = [];
    for (var i = 0; i < n; i++) out.push({ id: i, smiles: prefix + i, states: [{ description: 'S0', charge: 0, multiplicity: 1,
        conformers: [{ index: 1, optimization: 'successful', singlepoint: 'successful', tasks: { singlepoint: 7 } }] }] });
    return { molecules: out };
}
function groups(n) {
    var out = [];
    for (var i = 0; i < n; i++) out.push('<tr><td><div class="struct" data-smiles="s' + i + '"></div><div class="sp-extra" data-tid="7"></div></td></tr>');
    return out;
}
// Chunks are queued, then flushed by hand: no dependence on wall-clock time.
var timers = [];
function flush() { while (timers.length) timers.shift()(); }
"""


def _run_molecules(body: str) -> dict:
    html = dashboard_source()
    code = _functions("escHtml", "isAbort", "errHtml", "checkSession", "uiFetch", "detailText", "apiError", "apiJSON",
                      "apiReply", "fmtFixed", "brokenBadge", "statusCell", "spExtraSlot",
                      "spExtraHtml", "fetchSpTasks", "spTasksPromise", "applySpExtras", "loadMoleculesPage",
                      "appendMolChunks")
    consts = "\n".join(re.search(rf"\n *var {n} = [^\n]*\n", html).group(0)
                       for n in ("MOLS_CHUNK", "molsRender", "molsSp", "CANCELLED_HTML"))
    script = (_MOLECULES_STUB
              + "(function (setTimeout) {\n" + consts + code
              + "\nreturn (async function () { var out = {};\n" + body + "\nreturn out; })();\n"
              + "})(function (f) { timers.push(f); }).then(function (out) { process.stdout.write(JSON.stringify(out)); },"
              + " function (e) { console.error(e); process.exit(1); });\n")
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_the_tickboxes_are_off_and_not_restored_by_the_browser():
    html = dashboard_source()
    assert '<input type="checkbox" id="showEnergies" autocomplete="off">' in html
    assert '<input type="checkbox" id="showDensities" autocomplete="off">' in html
    assert '<input type="checkbox" id="showDownloads" autocomplete="off">' in html


def test_the_density_viewer_is_not_under_the_overlay_and_close_aborts():
    body = _functions("webglAvailable", "openDensityModal", "closeDensityModal")
    assert "loadingFetch" not in body and "withLoading" not in body
    assert "signal: ctl.signal" in body and "densityView.ctl.abort()" in body


def _density_code() -> str:
    html = dashboard_source()
    start = html.index("var DENSITY_ISO = ")
    return (html[start:html.index("function renderDensity(", start)]
            + "var molsSp = { project: 'nho/p', densities: { 5: { build: { eldens: true } } } };\n"
            + "function projectPath(n) { return encodeURIComponent(n.replace('/', ':')); }\n"
            + "function load3Dmol() { return Promise.resolve('3D'); }\n"
            + "var rendered = [], asked = [];\n"
            + "function renderDensity($3D, cube) { rendered.push(cube); }\n")


_BIG_CUBE = {"Content-Length": str(200 * 1024 * 1024)}


@needs_node
@pytest.mark.parametrize("answer", [True, False])
def test_a_large_cube_is_asked_for_with_its_read_released_and_fetched_again_on_yes(answer):
    out = _run_overlay("""
        globalThis.confirm = function (m) { asked.push([m.indexOf('200 MB') !== -1, calls[0].opts.signal.aborted]); return ANSWER; };
        var p = openDensityModal('5', 'eldens');
        await sleep(5);
        calls[0].resolve('cube', BIG);
        await sleep(20);
        if (calls[1]) calls[1].resolve('cube', BIG);
        await p;
        out.asked = asked;
        out.posts = calls.map(function (c) { return c.opts.method + ' ' + c.url; });
        out.rendered = rendered;
        out.modal = els.densityModal.style.display;
    """.replace("ANSWER", json.dumps(answer)).replace("BIG", json.dumps(_BIG_CUBE)), _density_code())
    assert out["asked"] == [[True, True]]
    post = "POST /api/projects/nho%3Ap/densities/5/eldens"
    assert out["posts"] == ([post, post] if answer else [post])
    assert out["rendered"] == (["cube"] if answer else [])
    assert out["modal"] == ("flex" if answer else "none")


@needs_node
def test_a_cube_without_content_length_loads_without_asking():
    out = _run_overlay("""
        globalThis.confirm = function () { asked.push(true); return false; };
        var p = openDensityModal('5', 'eldens');
        await sleep(5);
        calls[0].resolve('cube');
        await p;
        out.asked = asked;
        out.posts = calls.length;
        out.rendered = rendered;
    """, _density_code())
    assert out["asked"] == [] and out["posts"] == 1 and out["rendered"] == ["cube"]


@needs_node
def test_navigation_retires_the_old_pages_reads_but_not_actions():
    out = _run_overlay("""
        var steps = [];
        var flow = withLoading('Loading molecules…', async function (live) {
            try { await loadingFetch('Loading projects…', '/a'); } catch (e) { steps.push(e.name); }
            if (live()) steps.push('went on');
        });
        var post = loadingFetch('Submitting…', '/b', { method: 'POST' });
        await sleep(60);
        loadingRetireReads();
        await flow;
        out.steps = steps;
        out.aborted = calls.map(function (c) { return c.opts.signal.aborted; });
        await idle();
        out.during = seen();
        calls[1].resolve('queued');
        out.post = await (await post).text();
        await idle();
        out.end = seen();
    """)
    assert out["steps"] == ["AbortError"] and out["aborted"] == [True, False]
    assert out["during"]["visible"] and out["during"]["label"] == "Submitting…"
    assert out["post"] == "queued" and not out["end"]["blocked"]


def _start_up_code() -> str:
    html = dashboard_source()
    start = html.index("// Initial load")
    assert html.count("\nstartUp();\n") == 1
    ident = html[html.index("var ME = {"):html.index("async function loadIdentity")]
    return (ident + _functions("detailText", "plainDetail", "httpLabel", "sendJSON", "loadIdentity")
            + html[start:html.index("Promise.all([", start)]
            + "var routed = [];\n"
            # As the real one: navigation retires the open reads.
            + "function activateRoute(r) { loadingRetireReads(); routed.push(r); }\n"
            + "var route = 'projects.molecules';\n"
            + "function currentRoute() { return route; }\n"
            + "function renderHeadersList() {}\n")


@needs_node
def test_start_up_cancel_leaves_a_retry_link_and_navigation_asks_for_whoami_again():
    out = _run_overlay("""
        await sleep(300);  // startUp ran before the harness shortened the show delay
        out.waiting = seen();
        els.loadingCancel.on.click();
        await sleep(5);
        out.cancelled = seen();
        out.aborted = calls[0].opts.signal.aborted;
        out.note = document.querySelector('.container').inserted;
        out.routedAfterCancel = routed.slice();
        route = 'admin';
        navigate();  // a sidebar click
        await sleep(60);
        out.retrying = seen();
        out.calls = calls.map(function (c) { return c.url; });
        calls[1].resolve(JSON.stringify({ username: 'nho', is_admin: true }));
        await idle();
        out.routed = routed;
        out.name = els.identityName.textContent;
        out.end = seen();
    """, _start_up_code())
    assert out["waiting"]["visible"] and out["waiting"]["label"] == "Connecting…"
    assert out["aborted"] and not out["cancelled"]["blocked"]
    assert out["routedAfterCancel"] == []
    assert "cancelled-note" in out["note"] and "data-retry" in out["note"]
    assert out["retrying"]["visible"] and out["retrying"]["label"] == "Connecting…"
    assert out["calls"] == ["/api/whoami", "/api/whoami"]
    assert out["routed"] == ["admin"] and out["name"] == "nho (admin)"
    assert not out["end"]["blocked"]


@needs_node
def test_navigation_during_start_up_waits_for_whoami_and_routes_once_to_the_new_page():
    out = _run_overlay("""
        await sleep(10);
        route = 'status';
        navigate();  // Back/Forward while whoami runs
        await sleep(10);
        out.aborted = calls[0].opts.signal.aborted;
        out.routedDuring = routed.slice();
        calls[0].resolve(JSON.stringify({ username: 'nho', is_admin: false }));
        await idle();
        out.calls = calls.length;
        out.routed = routed;
        out.name = els.identityName.textContent;
        out.note = document.querySelector('.container').inserted || null;
        out.end = seen();
    """, _start_up_code())
    assert not out["aborted"] and out["routedDuring"] == [] and out["calls"] == 1
    assert out["routed"] == ["status"] and out["name"] == "nho"
    assert out["note"] is None and not out["end"]["blocked"]


@needs_node
def test_a_saved_form_is_restored_after_whoami_and_kept_until_the_restore_ends():
    html = dashboard_source()
    restore = re.search(r"\n *Promise\.all\(\[[^\n]*restoreSubmitForm[^\n]*\n", html).group(0)
    out = _run_overlay("""
        await sleep(30);
        out.before = extended.slice();
        calls[0].resolve(JSON.stringify({ username: 'nho', is_admin: false }));
        await idle();
        out.after = extended;
        out.left = Object.keys(store);
    """, "var store = {};\n"
         "var sessionStorage = { getItem: function (k) { return k in store ? store[k] : null; },\n"
         "    setItem: function (k, v) { store[k] = String(v); }, removeItem: function (k) { delete store[k]; } };\n",
        _submit_form_key(),
        "store[SUBMIT_FORM_KEY] = JSON.stringify({ fields: {}, extend: 'nho/q' });\n"
        "function fetchHeaders() { return Promise.resolve(); }\n"
        "function fetchAdvancedDefaults() { return Promise.resolve(); }\n"
        "var submitDirty = {};\nasync function fetchSubmitDefaults() {}\n"
        "var extended = [];\n"
        "async function enterExtendMode(p) { extended.push([p, identityState, SUBMIT_FORM_KEY in store]); await sleep(5); }\n",
        _start_up_code(), _functions("restoreSubmitForm"), restore)
    assert out["before"] == []
    assert out["after"] == [["nho/q", "done", True]]
    assert out["left"] == []


@needs_node
@pytest.mark.parametrize("copied", [True, False])
def test_saving_a_used_header_says_it_was_saved_as_a_new_one(copied):
    script = ("var els = {};\n"
              "var document = {getElementById: function (id) {\n"
              "    return els[id] || (els[id] = {id: id, value: id === 'headerText' ? '!PBE0' : '', textContent: ''});\n"
              "}};\n"
              "var editingHeaderId = 5, refreshed = 0, closed = 0;\n"
              "function isAbort() { return false; }\n"
              "async function fetchHeaders() { refreshed++; }\n"
              "function closeHeaderEditor() { closed++; }\n"
              "function setTimeout(f) { f(); }\n"
              "async function sendJSON(method, url, body, label) {\n"
              f"    return {{ok: true, status: 200, data: {{id: {12 if copied else 5}, "
              f"copied: {json.dumps(copied)}}}}};\n"
              "}\n"
              + _functions("saveHeader")
              + "\nsaveHeader().then(function () { process.stdout.write(JSON.stringify({\n"
              "    text: els.headerFeedback.textContent, refreshed: refreshed, closed: closed,\n"
              "    editing: editingHeaderId, title: els.headerEditorTitle && els.headerEditorTitle.textContent})); });\n")
    out = _node(script)
    assert out["refreshed"] == 1
    if copied:
        assert out == {"text": "In use; saved as new header #12", "refreshed": 1, "closed": 0,
                       "editing": 12, "title": "Edit Header #12"}
    else:
        assert (out["text"], out["closed"]) == ("Updated header #5", 1)


@needs_node
@pytest.mark.parametrize("is_admin", [True, False])
def test_the_headers_page_is_read_only_for_a_user(is_admin):
    script = ("var list = {innerHTML: '', querySelectorAll: function () { return []; }};\n"
              "var document = {getElementById: function () { return list; }};\n"
              f"var ME = {{is_admin: {json.dumps(is_admin)}}};\n"
              "var headerCache = {custom: [{id: 3, kind: 'optimization', description: 'm', text: '!x'}]};\n"
              "function escHtml(s) { return String(s); }\n"
              + _functions("renderHeadersList")
              + "\nrenderHeadersList(); var rows = list.innerHTML;\n"
              "headerCache.custom = []; renderHeadersList();\n"
              "process.stdout.write(JSON.stringify({rows: rows, empty: list.innerHTML}));\n")
    out = _node(script)
    assert "#3" in out["rows"]
    assert ('data-action="edit"' in out["rows"] and 'data-action="delete"' in out["rows"]) is is_admin
    assert ("New Header" in out["empty"]) is is_admin


def test_a_user_gets_no_new_header_button_or_editor():
    html = dashboard_source()
    identity = _functions("loadIdentity")
    user_branch = identity[identity.index("if (!ME.is_admin) {"):]
    assert "IDENTITY_GATED.forEach" in user_branch
    assert "'newHeaderBtn'" in html and "'headerEditor'" in html
    # Headers may have rendered before whoami answered.
    assert "renderHeadersList();" in identity
    assert 'id="newHeaderBtn"' in html and 'id="headerEditor"' in html


@needs_node
@pytest.mark.parametrize("is_admin", [False, True])
def test_the_admin_page_lists_a_users_projects_and_fetches_no_admin_data(is_admin):
    script = ("var els = {}, urls = [];\n"
              "var document = {getElementById: function (id) {\n"
              "    return els[id] || (els[id] = {id: id, style: {}, dataset: {}, innerHTML: '', textContent: '',\n"
              "        appendChild: function (c) { this.innerHTML += c.innerHTML; },\n"
              "        addEventListener: function () {}, querySelectorAll: function () { return []; }});\n"
              "}, createElement: function () { return {style: {}, innerHTML: '', appendChild: function () {},\n"
              "    addEventListener: function () {}}; }};\n"
              f"var ME = {{is_admin: {json.dumps(is_admin)}}};\n"
              "function refreshRemovalBanner() {}\n"
              "function loadUsers() {}\n"
              "function breakerRows() { return ''; }\n"
              "function adminEscape(s) { return String(s); }\n"
              "function adminRowsLine() { return ''; }\n"
              "function adminRenderUsage() {}\n"
              "async function sendJSON(method, url) {\n"
              "    urls.push(url);\n"
              "    var data = url === '/api/projects' ? [{name: 'u/p', molecules: 2, tasks_total: 5}]\n"
              "        : {owners: [], threshold: 0.5, window: 20, held: false, state: {}, projects: [], rows: {}};\n"
              "    return {ok: true, status: 200, data: data};\n"
              "}\n"
              + _functions("loadAdminPage")
              + "\nloadAdminPage().then(function () { process.stdout.write(JSON.stringify({\n"
              "    urls: urls, list: document.getElementById('adminProjectList').innerHTML})); });\n")
    out = _node(script)
    assert "/api/projects" in out["urls"]
    assert "Loading" not in out["list"]
    assert ("/api/admin/submission-hold" in out["urls"]) is is_admin
    if not is_admin:
        assert out["urls"] == ["/api/projects"]


@needs_node
@pytest.mark.parametrize("button, confirmed, reply, posted, shown, reloads", [
    ("Deactivate", False, None, False, "", 1),
    ("Deactivate", True, {"ok": False, "status": 400, "data": {"detail": "The admin account cannot be deactivated."}},
     True, "The admin account cannot be deactivated.", 1),
    ("Deactivate", True, {"ok": True, "status": 200, "data": {}}, True, "", 2),
    ("Reactivate", None, {"ok": True, "status": 200, "data": {}}, True, "", 2),
])
def test_deactivating_a_user_asks_first_and_shows_a_refusal(button, confirmed, reply, posted, shown, reloads):
    script = ("var key = {textContent: ''};\n"
              "var row = {getAttribute: function () { return 'bob'; }, querySelector: function () { return key; }};\n"
              f"var btn = {{textContent: {json.dumps(button)}, on: {{}}, closest: function () {{ return row; }},\n"
              "           addEventListener: function (t, f) { this.on[t] = f; }};\n"
              "var list = {innerHTML: '', querySelectorAll: function (s) { return s === '.adm-toggle' ? [btn] : []; }};\n"
              "var document = {getElementById: function () { return list; }};\n"
              "var urls = [], asked = [];\n"
              f"function confirm(m) {{ asked.push(m); return {json.dumps(confirmed)}; }}\n"
              "function escHtml(s) { return String(s); }\n"
              "function ignoreAbort() {}\n"
              "async function sendJSON(method, url) {\n"
              "    urls.push(method + ' ' + url);\n"
              "    if (method === 'GET') return {ok: true, status: 200, data: [{username: 'bob', role: 'user',\n"
              "        active: true, api_key_prefix: 'k', projects: [], molecules: 0}]};\n"
              f"    return {json.dumps(reply)};\n"
              "}\n"
              + _functions("loadUsers")
              + "\nloadUsers().then(function () { return btn.on.click(); }).then(function () {\n"
              "    process.stdout.write(JSON.stringify({urls: urls, asked: asked, key: key.textContent})); });\n")
    out = _node(script)
    assert len(out["asked"]) == (button == "Deactivate")
    if out["asked"]:
        assert "bob" in out["asked"][0] and "signed out" in out["asked"][0]
    assert any(u.startswith("POST ") for u in out["urls"]) is posted
    assert out["key"] == shown
    assert sum(u.startswith("GET ") for u in out["urls"]) == reloads


def test_a_user_gets_no_hold_section():
    identity = _functions("loadIdentity")
    user_branch = identity[identity.index("if (!ME.is_admin) {"):]
    assert "IDENTITY_GATED.forEach" in user_branch
    assert "'adminHoldSection'" in dashboard_source()


# ── RDKit.js ────────────────────────────────────────────────────────────

def _external_urls(html: str) -> list[str]:
    return [u for u in re.findall(r"https?://[^\s'\"<>)]+", html) if not u.startswith("http://www.w3.org/")]


def test_no_external_url_is_unpinned():
    urls = [u for name in ("dashboard.html", "login.html") for u in _external_urls(template_source(name))]
    assert len(urls) >= 2, urls
    for url in urls:
        assert re.search(r"(?:@|/)\d+(?:\.\d+)+/", url), url


def test_every_external_script_has_integrity():
    """Static tags and the dynamic loaders alike."""
    loaded = []
    for name in ("dashboard.html", "login.html"):
        html = template_source(name)
        consts = dict(re.findall(r"\bvar (\w+) = '([^']*)';", html))
        for tag in re.findall(r"<script\b[^>]*\bsrc=\"(?!/static/)[^>]*>", html):
            assert re.search(r'\bintegrity="sha384-[A-Za-z0-9+/]{64}"', tag), tag
            assert 'crossorigin="anonymous"' in tag, tag
            loaded.append(tag)
        for m in re.finditer(r"(\w+)\.src = (\w+)(?: \+ '([^']*)')?;", html):
            el, base, tail = m.group(1), m.group(2), m.group(3) or ""
            url = consts[base] + tail
            assert url.startswith("https://"), url
            body = html[m.end():html.index(f"appendChild({el})", m.end())]
            sri = re.search(rf"\b{el}\.integrity = (\w+);", body)
            assert sri and re.fullmatch(r"sha384-[A-Za-z0-9+/]{64}", consts[sri.group(1)]), url
            assert f"{el}.crossOrigin = 'anonymous';" in body, url
            loaded.append(url)
    assert any("RDKit_minimal.js" in u for u in loaded) and any("3Dmol-min.js" in u for u in loaded), loaded


_RDKIT_STUB = r"""
var appended = [];
var document = {
    createElement: function (t) { return { tag: t }; },
    head: { appendChild: function (s) { appended.push(s); } },
};
var window = {};
function escHtml(str) {
    return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function cell() { return { innerHTML: '' }; }
function tick() { return new Promise(function (r) { setTimeout(r, 0); }); }
console.warn = function () {};
"""


@needs_node
def test_rdkit_is_absent_at_start_and_loads_pinned_on_the_first_structure():
    html = dashboard_source()
    start = html.index("// ── Project Overview > Molecules subpage")
    block = html[start:html.index("function statusCell(", start)]
    script = (_RDKIT_STUB + "(async function () { var out = {};\n" + block + """
        out.atStart = appended.length;
        var a = cell(), b = cell();
        drawStructureInto(a, 'C1=CC=CC=C1<x>');
        drawStructureInto(b, 'CCO');
        var s = appended[0];
        out.first = { n: appended.length, src: s.src, integrity: s.integrity, cors: s.crossOrigin };
        out.loading = a.innerHTML;
        s.onerror();
        await tick();
        out.failed = [a.innerHTML, b.innerHTML];
        // A later structure tries again; this time the script and the WASM load.
        var c = cell();
        drawStructureInto(c, 'CCN');
        out.retry = appended.length;
        var wasm = null;
        window.initRDKitModule = function (opts) {
            wasm = opts.locateFile('RDKit_minimal.wasm');
            return Promise.resolve({ get_mol: function (smi) { return {
                is_valid: function () { return true; }, delete: function () {},
                get_svg_with_highlights: function () { return '<svg>' + smi + '</svg>'; } }; } });
        };
        appended[1].onload();
        await tick();
        out.drawn = c.innerHTML;
        out.wasm = wasm;
        return out;
    })().then(function (out) { process.stdout.write(JSON.stringify(out)); },
              function (e) { console.error(e); process.exit(1); });
    """)
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["atStart"] == 0
    first = out["first"]
    assert first["n"] == 1
    assert first["src"] == "https://unpkg.com/@rdkit/rdkit@2026.9.1/dist/RDKit_minimal.js"
    assert re.fullmatch(r"sha384-[A-Za-z0-9+/]{64}", first["integrity"]) and first["cors"] == "anonymous"
    assert "loading" in out["loading"]
    assert "C1=CC=CC=C1&lt;x&gt;" in out["failed"][0] and "CCO" in out["failed"][1]
    assert out["retry"] == 2
    assert out["drawn"] == "<svg>CCN</svg>"
    assert out["wasm"] == "https://unpkg.com/@rdkit/rdkit@2026.9.1/dist/RDKit_minimal.wasm"


# ── Project list cache ──────────────────────────────────────────────────

_PROJECTS_STUB = r"""
var hits = [];
// Per-URL replies a test sets: {status, body}.
var replies = {};
globalThis.fetch = function (url, opts) {
    hits.push(((opts && opts.method) || 'GET') + ' ' + url);
    if (replies[url]) return Promise.resolve(new Response(JSON.stringify(replies[url].body),
                                                          { status: replies[url].status }));
    var body = url === '/api/projects' ? [{name: 'nho/p', molecules: 1, tasks_successful: 0, tasks_total: 1}]
        : /wipe-preview$/.test(url) ? {rows: {molecules: 1}, files: {measured_completely: true,
                                       comp_data_human: '1 GB', comp_data_dirs: 1}}
        : /\/wipe$/.test(url) ? {rows: {molecules: 1}, freed_human: '1 GB'}
        : {molecules: [], status: 'empty'};
    return Promise.resolve(new Response(JSON.stringify(body)));
};
function count(what) { return hits.filter(function (h) { return h === what; }).length; }
var pages = [];
['loadMoleculesPage', 'loadStateAnalysisPage', 'loadPhotophysicsPage', 'loadMethodsPage',
 'loadTransitionStatesPage'].forEach(function (n) {
    globalThis[n] = async function () { pages.push(n); };
});
function fetchFailed() {}
function reloadAdminPage() {}
// A browser selects the first option once the list is filled.
document.getElementById('projectSelect').value = 'nho/p';
document.createElement = function () {
    var box = new El('box'), parts = {};
    box.querySelector = function (s) { return parts[s] || (parts[s] = new El(s)); };
    box.remove = function () {};
    return box;
};
"""


def _projects_code() -> str:
    html = dashboard_source()
    start = html.index("// ── Sidebar hash routing")
    routing = html[start:html.index("window.addEventListener('hashchange'", start)]
    start = html.index("// ── Project Overview ──")
    overview = html[start:html.index("// Archive and export now run as durable background jobs", start)]
    return (_functions("projectPath", "escHtml", "adminEscape", "sendJSON", "adminRowsLine", "atLeast",
                       "projectWipeSummary", "removalLine", "adminPrepareProjectWipe")
            + routing + overview + _functions("submitExtend") + _PROJECTS_STUB + IDENTITY_KNOWN)


@needs_node
def test_project_subpages_reuse_the_project_list_and_summary():
    out = _run_overlay("""
        for (var r of ['projects.summary', 'projects.molecules', 'projects.methods', 'projects.summary']) {
            activateRoute(r);
            await idle();
        }
        out.list = count('GET /api/projects');
        out.detail = count('GET /api/projects/nho%3Ap');
        out.pages = pages;
    """, _projects_code())
    assert out["list"] == 1 and out["detail"] == 1
    assert out["pages"] == ["loadMoleculesPage", "loadMethodsPage"]


@needs_node
def test_a_project_wipe_reloads_the_project_list_and_summary():
    out = _run_overlay("""
        activateRoute('projects.summary');
        await idle();
        activateRoute('projects.molecules');
        await idle();
        var row = new El('row'), box = null;
        row.parentNode = { querySelector: function () { return null; },
                           insertBefore: function (b) { box = b; } };
        await adminPrepareProjectWipe('nho/p', row, fetchProjects);
        box.querySelector('.adm-confirm').value = 'nho/p';
        var go = box.querySelector('.adm-go');
        await go.on.click.call(go);
        out.wiped = count('POST /api/projects/nho%3Ap/wipe');
        // Before the delayed reload: the next page still refetches.
        activateRoute('projects.methods');
        await idle();
        out.list = count('GET /api/projects');
        out.detail = count('GET /api/projects/nho%3Ap');
    """, _projects_code())
    assert out["wiped"] == 1
    assert out["list"] == 2 and out["detail"] == 2


@needs_node
def test_after_a_wipe_the_summary_says_which_project_it_shows_or_shows_nothing_of_it():
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        // A browser selects the first option when the list is replaced.
        Object.defineProperty($('projectSelect'), 'innerHTML', {
            set: function (h) { this._h = h; var m = /value="([^"]*)"/.exec(h); this.value = m ? m[1] : ''; },
            get: function () { return this._h; } });
        function shown() {
            return [$('projectStatusBanner').style.display, $('projectExtendSection').style.display,
                    $('projectSwitchNote').style.display, $('projectSwitchNote').textContent, currentProject];
        }
        var P = {name: 'nho/p', molecules: 1, tasks_successful: 0, tasks_total: 1};
        var Q = {name: 'nho/q', molecules: 1, tasks_successful: 0, tasks_total: 1};
        replies['/api/projects'] = {status: 200, body: [P, Q]};
        activateRoute('projects.summary');
        await idle();
        out.before = shown();
        replies['/api/projects'] = {status: 200, body: [Q]};
        await fetchProjects(true);
        await idle();
        out.switched = shown().concat([$('projectSelect').value, count('GET /api/projects/nho%3Aq')]);
        await fetchProjects(true);
        await idle();
        out.again = shown();
        replies['/api/projects'] = {status: 200, body: []};
        await fetchProjects(true);
        await idle();
        out.empty = shown();
    """, _projects_code())
    assert out["before"] == ["flex", "block", "none", "", "nho/p"]
    assert out["switched"] == ["flex", "block", "block", "nho/p no longer exists; showing nho/q.", "nho/q",
                               "nho/q", 1]
    assert out["again"][2] == "none"
    assert out["empty"] == ["none", "none", "none", "", None]


@needs_node
def test_the_cached_project_list_and_summary_expire_after_30_s():
    out = _run_overlay("""
        var now = 1000000, realNow = Date.now;
        Date.now = function () { return now; };
        var steps = [['projects.summary', 0], ['projects.molecules', 10000],
                     ['projects.summary', 20000], ['projects.summary', 31000]];
        out.counts = [];
        for (var s of steps) {
            now = 1000000 + s[1];
            activateRoute(s[0]);
            await idle();
            out.counts.push([count('GET /api/projects'), count('GET /api/projects/nho%3Ap')]);
        }
    """, _projects_code())
    assert out["counts"] == [[1, 1], [1, 1], [1, 1], [2, 2]]


@needs_node
def test_a_failed_summary_is_not_cached():
    out = _run_overlay("""
        console.warn = function () {};
        // A body that renders without throwing: only the status says it failed.
        replies['/api/projects/nho%3Ap'] = {status: 500, body: {detail: 'boom', molecules: []}};
        activateRoute('projects.summary');
        await idle();
        delete replies['/api/projects/nho%3Ap'];
        activateRoute('projects.summary');
        await idle();
        out.detail = count('GET /api/projects/nho%3Ap');
    """, _projects_code())
    assert out["detail"] == 2


@needs_node
@pytest.mark.parametrize("route, reloads", [("projects.summary", 1), ("submit", 0)])
def test_an_extend_reloads_the_summary_on_screen(route, reloads):
    out = _run_overlay("""
        globalThis.extendMode = {project: 'nho/p'};
        globalThis.exitExtendMode = function () {};
        globalThis.currentRoute = function () { return %s; };
        activateRoute('projects.summary');
        await idle();
        replies['/api/projects/nho%%3Ap/extend'] = {status: 200, body: {queued: [{id: 1}]}};
        var before = count('GET /api/projects/nho%%3Ap');
        await submitExtend({}, new El('btn'), new El('fb'));
        await idle();
        out.reloads = count('GET /api/projects/nho%%3Ap') - before;
    """ % json.dumps(route), _projects_code())
    assert out["reloads"] == reloads


@needs_node
def test_a_failed_project_load_shows_the_error_and_nothing_of_the_last_project():
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        var BTNS = ['exportProjectBtn', 'exportDeleteBtn', 'deleteProjectBtn'];
        replies['/api/projects/nho%3Ap'] = {status: 200, body: {status: 'complete', total_molecules: 1,
            molecules: [{id: 7, smiles: 'CCO', states: 1, tasks: 2, successful: 2, failed: 0}],
            submission_progress: {started: 1, total: 1},
            success_rate: {successful_molecules: 1, total_molecules: 1}}};
        replies['/api/projects/nho%3Aq'] = {status: 500, body: {detail: 'database is <locked>'}};
        activateRoute('projects.summary');
        await idle();
        out.good = [$('pcMolecules').textContent, $('projectMoleculesBody').innerHTML,
                    BTNS.map(function (id) { return $(id).disabled; })];
        await loadProjectDetail('nho/q', true);
        out.banner = $('psbText').innerHTML;
        out.cards = [$('projectCards').style.display, $('pcMolecules').textContent, $('pcSubmitted').textContent,
                     $('pcSuccess').textContent, $('pcTaskSucc').textContent];
        out.table = [$('projectMoleculesSection').style.display, $('projectMoleculesBody').innerHTML];
        out.disabled = BTNS.map(function (id) { return $(id).disabled; });
        // A good load gives the buttons back.
        await loadProjectDetail('nho/p', true);
        out.back = BTNS.map(function (id) { return $(id).disabled; });
    """, _projects_code(), _functions("fmtTime"))
    assert out["good"][0] == 1 and "CCO" in out["good"][1] and out["good"][2] == [False] * 3
    assert "database is &lt;locked&gt;" in out["banner"] and "No molecules yet" not in out["banner"]
    assert out["cards"] == ["none", "--", "--", "--", "--"]
    assert out["table"][0] == "none" and "CCO" not in out["table"][1]
    assert out["disabled"] == [True] * 3
    assert out["back"] == [False] * 3


@needs_node
def test_cancel_during_a_refresh_of_the_shown_project_keeps_its_summary():
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        var BTNS = ['exportProjectBtn', 'exportDeleteBtn', 'deleteProjectBtn'];
        function shown() {
            return [$('projectCards').style.display, String($('pcMolecules').textContent), $('psbText').innerHTML,
                    BTNS.map(function (id) { return $(id).disabled; })];
        }
        replies['/api/projects/nho%3Ap'] = {status: 200, body: {status: 'complete', total_molecules: 1,
            molecules: [{id: 7, smiles: 'CCO', states: 1, tasks: 2, successful: 2, failed: 0}]}};
        activateRoute('projects.summary');
        await idle();
        out.good = shown();
        // Later replies hang until aborted.
        globalThis.fetch = function (url, opts) {
            hits.push('GET ' + url);
            return new Promise(function (_, reject) {
                opts.signal.addEventListener('abort', function () { reject(new DOMException('aborted', 'AbortError')); });
            });
        };
        invalidateProjects();  // the Refresh button
        var refresh = loadProjectDetail('nho/p', true);
        await sleep(10);
        loadingCancel();
        await refresh;
        await idle();
        out.kept = shown();
        // Cancelling a switch to another project still leaves the retry link.
        var other = loadProjectDetail('nho/q', true);
        await sleep(10);
        loadingCancel();
        await other;
        out.other = shown();
    """, _projects_code(), _functions("fmtTime"))
    assert out["good"][0] == "grid" and out["good"][1] == "1" and out["good"][3] == [False] * 3
    assert out["kept"] == out["good"]
    assert out["other"][0] == "none" and out["other"][3] == [True] * 3 and "data-retry" in out["other"][2]


@needs_node
def test_a_failed_molecules_load_shows_the_error_not_an_empty_project():
    out = _run_molecules("""
        var a = loadMoleculesPage();
        fetches[0].resolve(molecules(2, 'A'));
        await a;
        flush();
        var b = loadMoleculesPage();
        fetches[1].resolve({ detail: 'database is <locked>' }, 500);
        await b;
        out.html = els.moleculesTableBody.children.map(function (r) { return r.html; }).join('');
        out.rows = els.moleculesTableBody.children.map(function (r) { return r.smiles; });
    """)
    assert "Failed: database is &lt;locked&gt;" in out["html"]
    assert "No molecules yet" not in out["html"]
    assert out["rows"] == [None]


@needs_node
def test_a_late_success_for_the_last_project_neither_renders_nor_caches():
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        var BTNS = ['exportProjectBtn', 'exportDeleteBtn', 'deleteProjectBtn'];
        // p's reply is held until released; q fails at once.
        var stubFetch = globalThis.fetch, release;
        var held = new Promise(function (r) { release = r; });
        globalThis.fetch = function (url, opts) {
            var resp = stubFetch(url, opts);
            return url === '/api/projects/nho%3Ap' ? held.then(function () { return resp; }) : resp;
        };
        replies['/api/projects/nho%3Ap'] = {status: 200, body: {status: 'complete', total_molecules: 1,
            molecules: [{id: 7, smiles: 'CCO', states: 1, tasks: 2, successful: 2, failed: 0}]}};
        replies['/api/projects/nho%3Aq'] = {status: 500, body: {detail: 'database is locked'}};
        var a = loadProjectDetail('nho/p', true);
        await loadProjectDetail('nho/q', true);
        release();
        await a;
        out.banner = $('psbText').innerHTML;
        out.cards = [$('projectCards').style.display, $('pcMolecules').textContent];
        out.table = $('projectMoleculesBody').innerHTML;
        out.disabled = BTNS.map(function (id) { return $(id).disabled; });
        out.cached = projectsCached.summary;
    """, _projects_code(), _functions("fmtTime"))
    assert "database is locked" in out["banner"]
    assert out["cards"] == ["none", "--"] and "CCO" not in out["table"]
    assert out["disabled"] == [True] * 3
    assert out["cached"] is None


# ── State Analysis and Photophysics: the selected project only ──────────

_ANALYSIS_STUB = r"""
var $ = function (id) { return document.getElementById(id); };
El.prototype.querySelectorAll = function () { return []; };
var modeBtn = new El('modeBtn');
modeBtn.dataset = { mode: 'rmsd_matched' };
var docAll = document.querySelectorAll;
document.querySelectorAll = function (s) { return s === '.sa-toggle-btn' ? [modeBtn] : docAll(s); };
var currentProject = null, started = [], alerts = [];
function alert(m) { alerts.push(m); }
async function startProjectJob(url) { started.push(url); return { ok: false, detail: 'stop' }; }
// The page's selector and currentProject move together, as the change handlers do.
function pick(sel, name) { $(sel).value = name; currentProject = name; }
"""


def _analysis_code() -> str:
    html = dashboard_source()
    start = html.index("// ── Project Overview > State Analysis subpage")
    return (_REPLIES_STUB + _ANALYSIS_STUB + _functions("projectPath", "escHtml")
            + html[start:html.index("// ── Refresh orchestration", start)])


_SA_A = {"status": 200, "body": {"solvation_mecn": False, "sce_ref": 0.24,
                                  "molecules": [{"id": 7, "smiles": "CCO", "note": "A's card"}]}}
_PP_A = {"status": 200, "body": {"molecules": [{"id": 7, "smiles": "CCO", "state_id": 1}]}}
_B_FAILS = {"status": 500, "body": {"detail": "database is locked"}}


@needs_node
def test_state_analysis_after_a_failed_switch_neither_exports_nor_draws_the_last_project():
    out = _run_overlay("""
        replies['/api/projects/nho%%3Aa/state-analysis'] = %s;
        replies['/api/projects/nho%%3Ab/state-analysis'] = %s;
        pick('projectSelectSA', 'nho/a');
        await loadStateAnalysisPage();
        out.a = $('saCards').innerHTML;
        pick('projectSelectSA', 'nho/b');
        await loadStateAnalysisPage();
        $('saUnit').value = 'eV';
        $('saUnit').on.change.call($('saUnit'));
        out.unit = $('saCards').innerHTML;
        modeBtn.on.click();
        out.mode = $('saCards').innerHTML;
        await $('saExportBtn').on.click();
        out.started = started.slice(); out.alerts = alerts.slice();
        // Once B loads, Export builds B's workbook.
        replies['/api/projects/nho%%3Ab/state-analysis'] = %s;
        await loadStateAnalysisPage();
        await $('saExportBtn').on.click();
        out.later = started;
    """ % (json.dumps(_SA_A), json.dumps(_B_FAILS), json.dumps(_SA_A)), _analysis_code())
    assert "CCO" in out["a"]
    for html in (out["unit"], out["mode"]):
        assert "database is locked" in html and "CCO" not in html
    assert out["started"] == []
    assert len(out["alerts"]) == 1 and "nho/b" in out["alerts"][0]
    assert out["later"] == ["/api/projects/nho%3Ab/state-analysis/export"]


@needs_node
def test_a_late_state_analysis_reply_for_the_last_project_is_dropped():
    out = _run_overlay("""
        replies['/api/projects/nho%%3Aa/state-analysis'] = Object.assign({hang: true}, %s);
        replies['/api/projects/nho%%3Ab/state-analysis'] = %s;
        pick('projectSelectSA', 'nho/a');
        var a = loadStateAnalysisPage();
        pick('projectSelectSA', 'nho/b');
        await loadStateAnalysisPage();
        hung[0]();
        await a;
        out.html = $('saCards').innerHTML;
        await $('saExportBtn').on.click();
        out.started = started;
    """ % (json.dumps(_SA_A), json.dumps(_B_FAILS)), _analysis_code())
    assert "database is locked" in out["html"] and "CCO" not in out["html"]
    assert out["started"] == []


@needs_node
def test_photophysics_after_a_failed_switch_neither_exports_nor_draws_the_last_project():
    out = _run_overlay("""
        replies['/api/projects/nho%%3Aa/photophysics'] = %s;
        replies['/api/projects/nho%%3Ab/photophysics'] = %s;
        pick('projectSelectPP', 'nho/a');
        await loadPhotophysicsPage();
        out.a = $('ppCards').innerHTML;
        pick('projectSelectPP', 'nho/b');
        await loadPhotophysicsPage();
        $('ppUvFwhm').value = '0.5';
        $('ppUvFwhm').on.input();
        out.fwhm = $('ppCards').innerHTML;
        await $('ppExportBtn').on.click();
        out.started = started.slice(); out.alerts = alerts.slice();
        replies['/api/projects/nho%%3Ab/photophysics'] = %s;
        await loadPhotophysicsPage();
        await $('ppExportBtn').on.click();
        out.later = started;
    """ % (json.dumps(_PP_A), json.dumps(_B_FAILS), json.dumps(_PP_A)), _analysis_code())
    assert "CCO" in out["a"]
    assert "database is locked" in out["fwhm"] and "CCO" not in out["fwhm"]
    assert out["started"] == []
    assert len(out["alerts"]) == 1 and "nho/b" in out["alerts"][0]
    assert out["later"] == ["/api/projects/nho%3Ab/export?format=photophysics"]


@needs_node
def test_late_photophysics_replies_for_the_last_project_are_dropped():
    out = _run_overlay("""
        replies['/api/projects/nho%%3Aa/photophysics'] = %s;
        replies['/api/projects/nho%%3Ab/photophysics'] = %s;
        replies['/api/projects/nho%%3Aa/photophysics?molecule_id=7'] = {hang: true, status: 200,
            body: {molecules: [{id: 7, state_id: 1}]}};
        pick('projectSelectPP', 'nho/a');
        await loadPhotophysicsPage();
        // A's spectra and a reload of A are both in flight when B is picked.
        var spectra = ppToggle(7);
        replies['/api/projects/nho%%3Aa/photophysics'] = Object.assign({hang: true}, %s);
        var reload = loadPhotophysicsPage();
        pick('projectSelectPP', 'nho/b');
        await loadPhotophysicsPage();
        hung.forEach(function (r) { r(); });
        await spectra; await reload;
        out.html = $('ppCards').innerHTML;
        await $('ppExportBtn').on.click();
        out.started = started;
    """ % (json.dumps(_PP_A), json.dumps(_B_FAILS), json.dumps(_PP_A)), _analysis_code())
    assert "database is locked" in out["html"] and "CCO" not in out["html"]
    assert out["started"] == []


@needs_node
def test_spectra_asked_before_a_reload_of_the_same_project_are_dropped():
    out = _run_overlay("""
        replies['/api/projects/nho%%3Aa/photophysics'] = %s;
        replies['/api/projects/nho%%3Aa/photophysics?molecule_id=7'] = {hang: true, status: 200,
            body: {molecules: [{id: 7, state_id: 1}]}};
        pick('projectSelectPP', 'nho/a');
        await loadPhotophysicsPage();
        var spectra = ppToggle(7);
        await sleep(10);
        await loadPhotophysicsPage();  // Refresh: a new payload of the same project
        hung.forEach(function (r) { r(); });
        await spectra;
        out.open = Object.keys(ppState.details);
    """ % json.dumps(_PP_A), _analysis_code())
    assert out["open"] == []


# ── Extend shows the project's setup ───────────────────────────────────

_EXTEND_STUB = r"""
var window = globalThis;
El.prototype.value = '';
var ME = { is_admin: false };
var currentProject = null;
function invalidateProjects() {}
function currentRoute() { return 'submit'; }
function refreshAll() {}
function renderHeadersList() {}
function advancedSettings() { return {}; }
document.createElement = function (tag) { var o = new El(); o.tagName = tag.toUpperCase(); return o; };
// A <select> whose value is its selected option's.
function select(id, values, value) {
    var el = field(id, 'select-one', '');
    el.tagName = 'SELECT';
    el.options = [];
    el.appendChild = function (o) { o.parentNode = el; el.options.push(o); };
    el.removeChild = function (o) {
        var v = el.value;
        el.options.splice(el.options.indexOf(o), 1);
        o.parentNode = null;
        el.value = v;
    };
    Object.defineProperty(el, 'innerHTML', { configurable: true, set: function () {
        el.options.forEach(function (o) { o.parentNode = null; });
        el.options = [];
        el.selectedIndex = -1;
    } });
    Object.defineProperty(el, 'value', { configurable: true,
        get: function () { var o = el.options[el.selectedIndex]; return o ? o.value : ''; },
        set: function (v) { el.selectedIndex = el.options.map(function (o) { return o.value; }).indexOf(v); } });
    values.forEach(function (v) { var o = document.createElement('option'); o.value = v; el.appendChild(o); });
    el.value = value;
    return el;
}
var headerCache = { defaults: [], custom: [
    { id: 5, kind: 'confsearch', text: '!GOAT XTB2' }, { id: 7, kind: 'optimization', text: '!wB97X-D3 def2-SVP' },
    { id: 8, kind: 'optimization', text: '!PBE0 def2-SVP' }, { id: 3, kind: 'singlepoint', text: '!PBE0 def2-TZVP' }] };
var sent = {};
var plainFetch = globalThis.fetch;
globalThis.fetch = function (url, opts) { if (opts && opts.body) sent[url] = JSON.parse(opts.body); return plainFetch(url, opts); };
"""


def _extend_code() -> str:
    html = dashboard_source()
    start = html.index("// ── Show/hide the settings of ticked categories")
    notes = html[start:html.index("// ── Live SMILES validation", start)]
    start = html.index("// ── Extend: add calculations")
    extend = html[start:html.index("// ── Skip Conformer Search toggle", start)]
    return (_REPLIES_STUB + _EXTEND_STUB + _method_vars()
            + _functions("escHtml", "projectPath", "normalizeHeaderText", "populateHeaderSelect", "fetchHeaders",
                         "isMethodControl", "methodFields")
            + notes + extend)


def _extend_info(tolerance) -> dict:
    none = {"request_spec_uvvis": "none", "request_spec_ir": "none", "request_spec_nmr": "none", "request_esd": "none",
            "request_densities": "none", "request_singlepoint_nbo": "none", "request_sp_reactivity": "none"}
    return {"project": "nho/p", "molecules": 2, "archived": 0, "extendable": True, "reason": None,
            # Header 9 (UV/Vis would be refused) is in no dropdown: legacy, deleted or another user's.
            "headers": {"confsearch": None, "optimization": {"id": 7, "text": "!wB97X-D3 def2-SVP"},
                        "singlepoint": {"id": 9, "text": "!wB97X-D3 def2-TZVP\n%tddft nroots 5 end\n"}},
            "advanced": None, "orca_versions": ["6.1"], "imag_freq_tolerance": tolerance, "categories": none,
            "options": {},
            "states": {"T1": "none", "ox": "none", "red": "none"}, "max_conformers": {"S0": 1},
            "settings": {"request_singlepoint_vertical_excitations": True, "request_confsearch": False},
            "submit_only": [], "smiles": ["CCO", "CC=O"]}


_EXTEND_FORM = """
    $('submitForm').elements = [
        field('smiles', 'textarea', ''), field('project', 'text', 'mine'), field('skipConfsearch', 'checkbox', 'on'),
        select('headerConfsearch', ['id:5'], 'id:5'), select('headerOptimization', ['id:7', 'id:8'], 'id:8'),
        select('headerSinglepoint', ['id:3'], 'id:3'), field('imagFreqTolerance', 'number', '0'),
        field('requestUvvis', 'checkbox', 'on'), field('requestVertEx', 'checkbox', 'on'),
        select('orcaVersion', ['6.1', '7.0'], '7.0')];
"""


@needs_node
@pytest.mark.parametrize("extend", [False, True])
def test_a_422_list_detail_reads_as_its_messages(extend):
    detail = [{"loc": ["body", "priority"], "msg": "Input should be a valid integer", "type": "int_parsing"},
              {"loc": ["body", "uvvis_nroots"], "msg": "Input should be less than or equal to 100"}]
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        FORM
        var reply = { status: 422, body: { detail: DETAIL } };
        replies['/api/submit-batch'] = reply;
        replies['/api/projects/nho%3Ap/extend'] = reply;
        if (EXTEND) {
            replies['/api/projects/nho%3Ap/extend-info'] = { status: 200, body: INFO };
            await enterExtendMode('nho/p');
        } else {
            $('smiles').value = 'CCO';
            window.lastSmilesResults = [{ result: { valid: true } }];
        }
        await $('submitForm').on.submit({ preventDefault: function () {} });
        await idle();
        out.text = $('submitFeedback').textContent;
    """.replace("FORM", _EXTEND_FORM).replace("DETAIL", json.dumps(detail)).replace("EXTEND", json.dumps(extend))
        .replace("INFO", json.dumps(_extend_info(-10))), _extend_code())
    messages = "Input should be a valid integer; Input should be less than or equal to 100"
    assert "[object Object]" not in out["text"]
    assert out["text"] == (messages if extend else "Submitted 0/1 — Failed: CCO (" + messages + ")")


@needs_node
@pytest.mark.parametrize("tolerance", [-10, None])
def test_extend_shows_the_projects_headers_and_tolerance_and_sends_no_tolerance(tolerance):
    info = _extend_info(tolerance)
    out = _run_overlay("""
        var $ = function (id) { return document.getElementById(id); };
        var slots = ['headerConfsearch', 'headerOptimization', 'headerSinglepoint'];
        function snap() {
            return { values: slots.map(function (id) { return $(id).value; }),
                     options: slots.map(function (id) { return $(id).options.length; }),
                     locked: slots.concat(['imagFreqTolerance']).map(function (id) { return !!$(id).disabled; }),
                     tolerance: String($('imagFreqTolerance').value), uvvisNote: $('uvvisHeaderNote').textContent };
        }
        FORM
        window.refreshCategoryDetails();
        out.before = snap();
        replies['/api/projects/nho%3Ap/extend-info'] = { status: 200, body: INFO };
        await enterExtendMode('nho/p');
        out.extending = snap();
        out.orca = [$('orcaVersion').value, !!$('orcaVersion').disabled];
        out.labels = slots.map(function (id) { return $(id).options.map(function (o) { return o.textContent; }); });
        out.note = $('extendHeaders').textContent;
        // A header reload while extending keeps the project's headers.
        replies['/api/headers'] = { status: 200, body: headerCache };
        await fetchHeaders();
        out.reloaded = snap();
        replies['/api/projects/nho%3Ap/extend'] = { status: 200, body: { queued: [], rejected: [], skipped: [] } };
        await $('submitForm').on.submit({ preventDefault: function () {} });
        await idle();
        out.body = sent['/api/projects/nho%3Ap/extend'];
        exitExtendMode();
        out.after = snap();
        out.orcaAfter = [$('orcaVersion').value, !!$('orcaVersion').disabled, $('orcaVersion').options.length];
    """.replace("FORM", _EXTEND_FORM).replace("INFO", json.dumps(info)), _extend_code())
    assert out["orca"] == ["6.1", True] and out["orcaAfter"] == ["7.0", False, 2]
    assert out["before"] == {"values": ["id:5", "id:8", "id:3"], "options": [1, 2, 1],
                             "locked": [False] * 4, "tolerance": "0", "uvvisNote": ""}
    shown = {"values": ["", "id:7", "id:9"], "options": [2, 2, 2], "locked": [True] * 4,
             "tolerance": "" if tolerance is None else str(tolerance)}
    assert {k: out["extending"][k] for k in shown} == shown
    assert [labels[-1] for labels in out["labels"]] == ["None", "", "Header #9 (this project)"]
    assert "UV/Vis will be refused" in out["extending"]["uvvisNote"]
    assert out["reloaded"] == out["extending"]
    assert ("-10 cm" in out["note"]) is (tolerance is not None)
    assert ("differs between molecules" in out["note"]) is (tolerance is None)
    assert "imag_freq_tolerance" not in out["body"] and "orca_version" not in out["body"]
    # Locked to the first molecule's S0; each molecule keeps its own (service._extend).
    assert "request_singlepoint_vertical_excitations" not in out["body"]
    # The server runs the project's own headers; the form names none.
    assert not [k for k in out["body"] if k.startswith("header_")]
    assert out["after"] == out["before"]


# ── Error states ────────────────────────────────────────────────────────

@needs_node
def test_a_failed_whoami_shows_the_error_keeps_the_gates_shut_and_retries_until_it_answers():
    out = _run_overlay("""
        IDENTITY_RETRY_MS = 30;
        await sleep(10);
        out.before = { users: els.adminUsersSection.style.display, submit: els.submitBtn.disabled,
                       extend: els.extendBtn.disabled };
        calls[0].resolve(JSON.stringify({ detail: 'db <b>down</b>' }), {}, 503);
        await idle();
        out.error = { text: els.identityError.textContent, shown: els.identityError.style.display,
                      signed: els.identitySigned.style.display };
        out.gated = { users: els.adminUsersSection.style.display, hold: els.adminHoldSection.style.display,
                      submit: els.submitBtn.disabled, extend: els.extendBtn.disabled };
        out.routed = routed.slice();
        await sleep(60);
        out.retries = calls.map(function (c) { return c.url; });
        out.quiet = calls[1].opts.signal === undefined && !seen().blocked;
        calls[1].resolve(JSON.stringify({ detail: 'still down' }), {}, 502);
        await idle();
        out.second = els.identityError.textContent;
        await sleep(60);
        calls[2].resolve(JSON.stringify({ username: 'nho', is_admin: true }));
        await idle();
        out.ok = { error: els.identityError.style.display, signed: els.identitySigned.style.display,
                   name: els.identityName.textContent, users: els.adminUsersSection.style.display,
                   submit: els.submitBtn.disabled, extend: els.extendBtn.disabled, routed: routed.slice() };
        var n = calls.length;
        await sleep(80);
        out.stopped = calls.length === n;
    """, _start_up_code())
    assert out["before"] == {"users": "none", "submit": True, "extend": True}
    assert out["error"] == {"text": "Could not check your account (503): db <b>down</b>", "shown": "", "signed": "none"}
    assert out["gated"] == {"users": "none", "hold": "none", "submit": True, "extend": True}
    assert out["routed"] == ["projects.molecules"]
    assert out["retries"] == ["/api/whoami", "/api/whoami"] and out["quiet"]
    assert out["second"] == "Could not check your account (502): still down"
    assert out["ok"] == {"error": "none", "signed": "", "name": "nho (admin)", "users": "",
                         "submit": False, "extend": False, "routed": ["projects.molecules"] * 2}
    assert out["stopped"]


@needs_node
def test_an_html_error_page_reads_as_its_status_line_never_as_markup():
    script = (_functions("detailText", "plainDetail", "httpLabel", "apiError", "sendJSON") + """
var html = '<html><body>502 Bad Gateway</body></html>';
async function uiFetch(label, url, opts) {
    return new Response(html, { status: 502, statusText: 'Bad Gateway', headers: { 'Content-Type': 'text/html' } });
}
(async function () {
    var viaApi = await apiError(await uiFetch());
    var viaAdmin = await sendJSON('GET', '/x');
    var odd = plainDetail({ headers: new Headers() , status: 500}, '  <!doctype html><p>x');
    var plain = plainDetail({ headers: new Headers(), status: 500 }, 'boom');
    process.stdout.write(JSON.stringify([viaApi.message, viaAdmin.data.detail, odd, plain]));
})();
""")
    out = _node(script)
    assert out == ["HTTP 502 Bad Gateway", "HTTP 502 Bad Gateway", "HTTP 500", "boom"]


_FETCH_PROJECTS_STUB = """
var els = {};
function El(id) { this.id = id; this.style = {}; this.innerHTML = ''; this.textContent = ''; this.value = ''; }
El.prototype.querySelector = function () { return null; };
var document = { getElementById: function (id) { return els[id] || (els[id] = new El(id)); } };
els.projectEmptyState = new El('projectEmptyState');
els.projectEmptyState.innerHTML = 'No projects yet';
els.moleculesEmptyState = new El('moleculesEmptyState');
els.moleculesEmptyState.innerHTML = 'No molecules yet';
var projectsCached = { gen: 0, listAt: null }, projectCache = [], currentProject = null, projectShown = null;
function isAbort(e) { return e && e.name === 'AbortError'; }
function loadProjectDetail() {}
var replies = [];
async function apiJSON() { var r = replies.shift(); if (r instanceof Error) throw r; return r; }
"""


@needs_node
def test_a_failed_first_project_list_shows_the_error_and_the_next_fetch_retries():
    state = re.search(r"\n( *var EMPTY_STATES = .*?;\n *var emptyTexts = .*?;)\n", dashboard_source(), re.S)
    script = (_FETCH_PROJECTS_STUB + state.group(1) + _functions("escHtml", "showNoProjects", "fetchProjects") + """
replies.push(new Error('db <b>locked</b>'), [], [{ name: 'nho/p', molecules: 1, tasks_successful: 0, tasks_total: 1 }]);
(async function () {
    var out = {};
    await fetchProjects();
    out.failed = { sel: els.projectSelect.innerHTML, empty: els.projectEmptyState.textContent,
                   mols: els.moleculesEmptyState.textContent, shown: els.projectEmptyState.style.display,
                   listAt: projectsCached.listAt };
    await fetchProjects();
    out.empty = { empty: els.projectEmptyState.innerHTML, mols: els.moleculesEmptyState.innerHTML };
    await fetchProjects();
    out.ok = { hidden: els.projectEmptyState.style.display, listAt: projectsCached.listAt !== null };
    process.stdout.write(JSON.stringify(out));
})();
""")
    out = _node(script)
    assert out["failed"] == {"sel": '<option value="">Could not load projects</option>',
                             "empty": "Could not load projects: db <b>locked</b>",
                             "mols": "Could not load projects: db <b>locked</b>", "shown": "block", "listAt": None}
    assert out["empty"] == {"empty": "No projects yet", "mols": "No molecules yet"}
    assert out["ok"] == {"hidden": "none", "listAt": True}


@needs_node
@pytest.mark.parametrize("gl, viewer, text, shown, fetched", [
    (False, "return {};", "return 'cube';", "This browser cannot show 3D views (WebGL is unavailable).", 0),
    (True, "throw new Error('context lost');", "return 'cube';", "Failed: context lost", 1),
    (True, "return {};", "throw 'boom';", "Failed: boom", 1),
])
def test_the_density_popup_checks_webgl_before_fetching_and_never_prints_undefined(gl, viewer, text, shown, fetched):
    script = (_functions("projectPath", "detailText", "apiError", "webglAvailable", "renderDensity",
                         "openDensityModal", "closeDensityModal") + """
var els = {};
var document = {
    getElementById: function (id) { return els[id] || (els[id] = { style: {}, textContent: '', innerHTML: '' }); },
    createElement: function () { return { getContext: function () { return GL ? {} : null; } }; },
};
var densityView = { token: 0, viewer: null, volume: null, kind: null, ctl: null };
var DENSITY_ASK_BYTES = 1e12;
var molsSp = { project: 'nho/p', densities: { 7: { build: { eldens: true } } } };
var fetched = 0;
function load3Dmol() { return Promise.resolve({ createViewer: function () { VIEWER } }); }
async function uiFetch() {
    fetched++;
    return { ok: true, status: 200, headers: { get: function () { return '10'; } }, text: async function () { TEXT } };
}
openDensityModal('7', 'eldens').then(function () {
    process.stdout.write(JSON.stringify([els.densityStatus.textContent, fetched, els.densityModal.style.display]));
});
""".replace("GL", "true" if gl else "false").replace("VIEWER", viewer).replace("TEXT", text))
    out = _node(script)
    assert out == [shown, fetched, "flex"]


@needs_node
def test_a_user_recovering_from_a_failed_whoami_loses_the_admin_sections_and_a_401_retry_stops():
    out = _run_overlay("""
        IDENTITY_RETRY_MS = 30;
        await sleep(10);
        calls[0].resolve(JSON.stringify({ detail: 'down' }), {}, 503);
        await idle();
        els.adminUsersSection.removed = false;
        els.adminUsersSection.remove = function () { this.removed = true; };
        await sleep(60);
        calls[1].resolve(JSON.stringify({ username: 'u', is_admin: false }));
        await idle();
        out.user = { removed: els.adminUsersSection.removed, name: els.identityName.textContent,
                     error: els.identityError.style.display, submit: els.submitBtn.disabled };
    """, _start_up_code())
    assert out["user"] == {"removed": True, "name": "u", "error": "none", "submit": False}
    out = _run_overlay("""
        IDENTITY_RETRY_MS = 30;
        await sleep(10);
        calls[0].resolve(JSON.stringify({ detail: 'down' }), {}, 503);
        await idle();
        await sleep(60);
        calls[1].resolve(JSON.stringify({ detail: 'Authentication required.' }), {}, 401);
        await idle();
        out.shown = els.identityError.textContent;
        var n = calls.length;
        await sleep(100);
        out.stopped = calls.length === n;
    """, _start_up_code(), "function checkSession(resp) { return resp; }")
    assert out["shown"].startswith("Could not check your account (503)") and out["stopped"]


@needs_node
def test_a_job_start_answered_by_an_html_page_reads_as_its_status_line():
    script = (_functions("httpLabel", "plainDetail", "detailText", "sendJSON", "startProjectJob") + """
var STOPPED_WAITING = 'stopped';
function isAbort() { return false; }
async function uiFetch() {
    return new Response('<html><body>bad</body></html>', { status: 502, statusText: 'Bad Gateway' });
}
startProjectJob('/x').then(function (r) { process.stdout.write(JSON.stringify(r)); });
""")
    out = _node(script)
    assert out == {"ok": False, "status": 502, "detail": "HTTP 502 Bad Gateway"}


def _rule(css: str, selector: str) -> str:
    m = re.search(r"(?<![\w\]-])" + re.escape(selector) + r"\s*\{([^}]*)\}", css)
    assert m, selector
    return m.group(1)


def test_layout_rules_keep_long_content_inside_its_box():
    css = dashboard_source()
    assert "overflow-wrap: anywhere" in _rule(css, ".smiles-hint")
    assert "min-width: 0" in _rule(css, ".container")
    assert "padding-right" not in _rule(css, ".page-header")
    assert re.search(r"@media \(min-width: 901px\)\s*\{\s*\.page-header \{ padding-right: 80px; \}", css)
    assert "max-width: 1750px" in _rule(css, '.container:has(.page.active[data-page="projects.molecules"])')
    assert "max-width: 1400px" in _rule(css, ".container")
    # Status tables: as many 440px columns as fit, never wider than the page.
    assert "repeat(auto-fit, minmax(min(440px, 100%), 1fr))" in _rule(css, ".tables-grid")
    phone = css[css.index("@media (max-width: 900px) {"):]
    assert ".page-header { flex-wrap: wrap;" in phone[:phone.index("\n}\n")]


def test_admin_inputs_are_styled_like_the_form_ones_in_both_themes():
    css = dashboard_source()
    for sel in ('[data-page="admin"] input[type="text"]', '[data-page="admin"] input[type="number"]',
                '[data-page="admin"] select'):
        assert sel in css
    rule = _rule(css, '[data-page="admin"] select')
    assert ".form-group input," in css[css.index(".form-group input,"):css.index('[data-page="admin"] select')]
    assert "var(--bg-input)" in rule and "var(--border)" in rule and "var(--text-primary)" in rule


@needs_node
def test_a_long_invalid_line_is_quoted_at_80_characters():
    html = dashboard_source()
    start = html.index("// ── Live SMILES validation")
    block = html[start:html.index("// ── Headers: fetch", start)]
    out = _run_overlay("""
        var input = document.getElementById('smiles'), hint = document.getElementById('smilesHint');
        globalThis.fetch = function (url, opts) {
            var lines = JSON.parse(opts.body).smiles_list;
            return Promise.resolve(new Response(JSON.stringify(lines.map(function (s) {
                return { valid: s.length < 10, error: 'bad' };
            }))));
        };
        input.value = 'C'.repeat(300) + '\\n' + 'CCO';
        input.on.input();
        await sleep(400);
        out.hint = hint.textContent;
    """, _REPLIES_STUB, "var window = globalThis;", IDENTITY_KNOWN, _functions("escHtml", "setConnected"), block)
    assert '"' + "C" * 80 + '…" — bad' in out["hint"] and "C" * 81 not in out["hint"]


@needs_node
def test_admin_sections_go_before_the_gates_open_for_a_non_admin():
    out = _run_overlay("""
        IDENTITY_RETRY_MS = 30;
        await sleep(10);
        calls[0].resolve(JSON.stringify({ detail: 'down' }), {}, 503);
        await idle();
        els.adminUsersSection.remove = function () { out.gatedAtRemoval = els.submitBtn.disabled; };
        await sleep(60);
        calls[1].resolve(JSON.stringify({ username: 'u', is_admin: false }));
        await idle();
    """, _start_up_code())
    assert out["gatedAtRemoval"] is True


# ── Transition states page ──────────────────────────────────────────────

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_the_transition_states_page_is_routed_after_photophysics(client):
    c, headers = client
    html = _served_dashboard(c, headers)
    nav = re.findall(r'data-route="(projects\.[a-z-]+)"', html)
    assert nav[nav.index("projects.photophysics") + 1] == "projects.transition-states"
    assert 'href="#/projects/transition-states"' in html
    assert 'data-page="projects.transition-states"' in html and 'id="projectSelectTS"' in html
    assert '<script src="/static/transition_states.js' in html
    core = (STATIC / "core.js").read_text()
    assert "'projects.transition-states'" in core[core.index("var ROUTES"):core.index("function normaliseRoute")]
    assert ("if (route === 'projects.transition-states') "
            "loadProjectPage('Reading reactions…', loadTransitionStatesPage);") in core


def test_the_transition_states_page_has_no_export_and_no_priority_field():
    js = (STATIC / "transition_states.js").read_text()
    page = (TEMPLATE / "dashboard.html").read_text()
    section = page[page.index('data-page="projects.transition-states"'):page.index("<!-- /PAGE: Project Overview > Transition states")]
    assert "export" not in section.lower() and "export" not in js.lower()
    assert 'id="tsPriority"' in section and "<input" not in section[section.index('id="tsPriority"'):][:200]
    assert "priority" not in js
    # 3Dmol only through molecules.js.
    assert "load3Dmol()" in js and "3Dmol-min.js" not in js


@needs_node
def test_the_imaginary_mode_is_read_from_the_output_as_the_parser_reads_it():
    from autodft.qm.orca.parser import OrcaParser

    for version in ("orca6", "orca7"):
        text = (FIXTURES / version / "ts_opt" / "output.out").read_text()
        script = ("var SA_UNITS = {kcal: {scale: 627.5094740631}};\n"
                  + _functions("tsAtoms", "tsImaginaryMode", "tsModeFrames")
                  + f"\nvar m = tsImaginaryMode({json.dumps(text)});\n"
                  + "var xyz = '3\\nx\\n' + m.mode.map(function (v, i) { return 'C 0 0 ' + i; }).join('\\n');\n"
                  + "var frames = tsModeFrames(xyz, m.mode, 20).trim().split('\\n');\n"
                  + "var quarter = tsAtoms(frames.slice(25, 30).join('\\n')), base = tsAtoms(xyz);\n"
                  + "var big = Math.max.apply(null, quarter.map(function (q, i) {\n"
                  + "    return Math.hypot(q.x - base[i].x, q.y - base[i].y, q.z - base[i].z); }));\n"
                  + "process.stdout.write(JSON.stringify([m, frames.length, big]));")
        mode, lines, big = _node(script)
        assert mode["freq"] == min(OrcaParser.extract_imaginary_frequencies(text))
        assert mode["mode"] == OrcaParser.extract_imaginary_modes(text)[0].tolist()
        assert lines == 20 * 5
        # A quarter period: the largest displacement is 0.5 Å.
        assert big == pytest.approx(0.5, abs=1e-4)
    script = _functions("tsImaginaryMode") + "\nprocess.stdout.write(JSON.stringify(tsImaginaryMode('no freq')));"
    assert _node(script) is None


@needs_node
def test_barriers_follow_the_unit_and_the_open_shell_singlet_is_named():
    script = (_functions("fmtFixed") + "var SA_UNITS = " + re.search(
        r"var SA_UNITS = (\{.*?\n\});", (STATIC / "analysis.js").read_text(), re.S).group(1) + ";\n"
        + _functions("tsEnergy", "tsImag", "tsOpenShellSinglet")
        + "\nprocess.stdout.write(JSON.stringify(["
        + "['kcal', 'kJ', 'eV'].map(function (u) { return tsEnergy(24.1, u); }), tsEnergy(null, 'kJ'),"
        + "tsImag(-512.4), tsImag(null),"
        + "tsOpenShellSinglet(1, [[{multiplicity: 2}, {multiplicity: 2}], [{multiplicity: 1}]]),"
        + "tsOpenShellSinglet(3, [[{multiplicity: 2}, {multiplicity: 2}], [{multiplicity: 1}]]),"
        + "tsOpenShellSinglet(1, [[{multiplicity: 2}, {multiplicity: 1}], [{multiplicity: 2}]])]));")
    assert _node(script) == [["24.10", "100.8", "1.045"], "—", "512i", "—", True, False, False]


@needs_node
def test_start_sends_the_picked_species_and_multiplicity_and_never_a_priority():
    script = (r"""
        var vals = {tsReactant1: '12', tsReactant2: '15', tsMult: '3', tsMapped: '  ', tsProduct: 'p1'};
        var document = {getElementById: function (id) { return {value: vals[id]}; }};
        var tsState = {candidates: {singles: [], pairs: [
            {products: [{state_id: 31}], allowed: [1]},
            {products: [{state_id: 31}, {state_id: 40}], allowed: [1, 3], default: 1}]}};
        """ + _functions("tsReactantIds", "tsCandidate", "tsCandidateAt", "tsBody") + r"""
        var a = tsBody();
        vals.tsReactant2 = ''; vals.tsMapped = '[CH3:1][CH3:2]>>x';
        var b = tsBody();
        vals.tsProduct = '';
        process.stdout.write(JSON.stringify([a, b, tsBody()]));
    """)
    a, b, none = _node(script)
    assert a == {"reactants": [12, 15], "products": [31, 40], "multiplicity": 3}
    assert b == {"reactants": [12], "products": [31, 40], "multiplicity": 3, "mapped_smiles": "[CH3:1][CH3:2]>>x"}
    assert none is None


@needs_node
@pytest.mark.parametrize("ts, text", [
    (None, "<strong>2</strong> molecule(s) still running (5 active tasks)"),
    ({"total": 1, "in_flight": 0}, "<strong>2</strong> molecule(s) still running (5 active tasks)"),
    ({"total": 3, "in_flight": 2}, "<strong>2</strong> molecule(s) and <strong>2</strong> transition-state reactions"
                                   " still running (5 active tasks)"),
])
def test_the_running_banner_names_reactions_only_when_they_run(ts, text):
    data = {"in_flight_molecules": 2, "in_flight_tasks": 5}
    if ts is not None:
        data["transition_states"] = ts
    script = _functions("escHtml", "runningText") + f"\nprocess.stdout.write(JSON.stringify(runningText({json.dumps(data)})));"
    assert _node(script) == text
    only = {"in_flight_molecules": 0, "in_flight_tasks": 1, "transition_states": {"in_flight": 1}}
    script = _functions("escHtml", "runningText") + f"\nprocess.stdout.write(JSON.stringify(runningText({json.dumps(only)})));"
    assert _node(script) == "<strong>1</strong> transition-state reaction still running (1 active task)"


@needs_node
def test_the_banner_of_a_project_without_reactions_is_unchanged():
    out = _run_overlay("""
        replies['/api/projects/nho%3Ap'] = {status: 200, body: {status: 'running', total_molecules: 3,
            completed_molecules: 1, in_flight_molecules: 2, in_flight_tasks: 1, molecules: [],
            submission_progress: {started: 3, total: 3}, success_rate: {successful_molecules: 1, total_molecules: 3}}};
        activateRoute('projects.summary');
        await idle();
        out.text = document.getElementById('psbText').innerHTML;
        out.detail = document.getElementById('psbDetail').textContent;
    """, _projects_code(), _functions("fmtTime"))
    assert out["text"] == "<strong>2</strong> molecule(s) still running (1 active task)"
    assert out["detail"] == "1 of 3 complete"


@needs_node
def test_the_table_and_card_read_the_routes_fields_and_escape_them():
    from autodft.analysis import transition_states as tsr
    from autodft import service
    from autodft.models import Molecule
    from autodft.models.ts_reaction import TsReaction

    evil = "<img src=x onerror=alert(1)>"
    species = {"smiles": "C#N" + evil, "molecule_id": 1, "description": "S0" + evil, "multiplicity": 1,
               "charge": 0, "conformer": 1, "e_sp": -93.30, "g": -93.29, "pinned": True}
    conf = {"conformer": 0, "ts_opt_task_id": 7, "sp_task_id": 9, "status": "successful",
            "e_sp": -93.22, "g": -93.21,
            "imaginary_cm": -1116.5, "ts_character": 0.93, "rmsd": 0.0, "duplicate": False, "xyz": "1\n\nH 0 0 0\n",
            "mode": [[0.1, 0.0, 0.0]], "active_bonds": [{"label": "N2-H3" + evil, "length": 1.21}],
            "irc": {"task_id": 8, "status": "successful", "verdict": "ok"}}
    reaction = TsReaction(id=3, project_name="nho/p", host_molecule_id=9, reactant_state_ids="[1]",
                          product_state_ids="[2]", orca_version="7.0", stage="done", status="successful",
                          error=evil)
    payload = tsr.finish({"conformers": [conf], "solvated": False, "tasks": [], "neb": None,
                          "species": {"reactants": [species], "products": [dict(species, e_sp=-93.28, g=-93.27)]}},
                         reaction)
    reaction.results_json = json.dumps(payload)
    row = service.reaction_row(reaction, Molecule(id=9, smiles="C#N>>[C-]#[NH+]" + evil, project_name="nho/p"), {})
    detail = {**row, "spin_sets": None, "active_bonds": None, "mapped_smiles": evil, "results": payload}
    script = (_functions("escHtml", "symHtml", "badge", "fmtFixed") + "var SA_UNITS = " + re.search(
        r"var SA_UNITS = (\{.*?\n\});", (STATIC / "analysis.js").read_text(), re.S).group(1) + ";\n"
        + "var tsState = {open: {}, viewers: {}};\nvar TS_OPEN_SHELL = 'x';\n"
        + _functions("renderSaColumn", "tsEnergy", "tsUnitLabel", "tsImag", "tsIrcCell", "tsSchemeHtml",
                     "tsStatusCell", "tsRow", "tsPanel", "tsTable", "tsBarrierItems", "tsProfileSvg", "tsNebSvg",
                     "tsConformerRows", "tsTasksTable", "tsSpeciesLine", "tsOpenShellSinglet", "tsCard")
        + "\nvar TS_COLS = 6;"
        + f"\nprocess.stdout.write(JSON.stringify([tsTable([{json.dumps(row)}], 'kcal'),"
        + f" tsCard({json.dumps(detail)}, 'kcal')]));")
    table, card = _node(script)
    dg = payload["barriers"]["forward"]["dG_kcal"]
    assert row["summary"]["dG_fwd_kcal"] == dg
    for html in (table, card):
        assert evil not in html and "&lt;img src=x onerror=alert(1)&gt;" in html
        assert f"{dg:.2f}" in html
    assert 'data-ts-id="3"' in table and "1117i" in card and "✓" in card
    assert 'data-ts-card="3"' in card and 'data-conf="0"' in card and "reported" in card
    assert "ts-profile-svg" in card
    # Greek symbols and units keep their case under the uppercase header style.
    heads = re.findall(r"<th(?: [^>]*)?>(.*?)</th>", card.split('class="ts-conf-table"')[1].split("</thead>")[0])
    assert '<span class="sym">ν‡ / cm⁻¹</span>' in heads and '<span class="sym">ΔG / kcal/mol</span>' in heads
    assert '<span class="sym">ΔG_r</span>' in card and '<span class="sym">ΔG‡</span>' in card
    assert re.findall(r'<th class="num"><span class="sym">(.*?)</span>', table) == ["ΔG<sub>r</sub>", "ΔG‡", "ΔG‡"]
    assert table.count('<span class="sym">kcal/mol</span>') == 3


@needs_node
def test_every_3d_viewer_is_stopped_and_released_when_it_goes():
    script = (r"""
        var log = [];
        function V(name) {
            return {stopAnimate: function () { log.push(name + ' stop'); },
                    clear: function () { log.push(name + ' clear'); }};
        }
        var tsState = {viewers: {tsModeViewer1: {viewer: V('m1')}, tsModeViewer2: {viewer: V('m2')}},
                       preview: V('p')};
        """ + _functions("tsReleaseViewer", "tsDropViewer", "tsStopViewers") + r"""
        tsDropViewer('tsModeViewer1');
        var after = Object.keys(tsState.viewers);
        tsStopViewers();
        process.stdout.write(JSON.stringify([log, after, Object.keys(tsState.viewers), tsState.preview]));
    """)
    log, after, left, preview = _node(script)
    assert log == ["m1 stop", "m1 clear", "m2 stop", "m2 clear", "p stop", "p clear"]
    assert after == ["tsModeViewer2"] and left == [] and preview is None
    core = (STATIC / "core.js").read_text()
    assert "if (route !== 'projects.transition-states' && typeof tsStopViewers === 'function') tsStopViewers();" in core
    js = (STATIC / "transition_states.js").read_text()
    # Hide, a closed card, a project switch and a new preview release theirs.
    assert "tsDropViewer('tsModeViewer' + id);\n        tsRender();" in js
    assert "else tsDropViewer(k);" in js and "tsStopViewers();\n        tsState.open = {};" in js
    assert "if (tsState.preview) tsReleaseViewer(tsState.preview);\n    tsState.preview = null;" in js


@needs_node
def test_only_the_latest_mode_click_on_the_page_makes_a_viewer():
    script = r"""
        var created = 0, route = 'projects.transition-states', pending = [];
        var els = {tsModeStatus1: {}, tsModeViewer1: {style: {}}};
        var document = {getElementById: function (k) { return els[k]; }};
        var tsState = {project: 'p', open: {1: true}, viewers: {}, modeTokens: {}};
        function tsConformer() { return {xyz: 'x'}; }
        function webglAvailable() { return true; }
        function currentRoute() { return route; }
        function load3Dmol() { return Promise.resolve({createViewer: function () {
            created++;
            return {stopAnimate: function () {}, removeAllModels: function () {}, addModelsAsFrames: function () {},
                    setStyle: function () {}, zoomTo: function () {}, animate: function () {}, render: function () {}};
        }}); }
        function tsModeOf() { return new Promise(function (r) { pending.push(r); }); }
        function tsAtoms() { return [1]; }
        function tsImag(f) { return f; }
        function tsModeFrames() { return ''; }
        function errHtml(p, e) { throw e; }
        """ + _functions("tsShowMode") + r"""
        var found = {freq: -500, mode: [[0, 0, 1]]};
        (async function () {
            var a = tsShowMode(1, 0), b = tsShowMode(1, 1);
            await null;
            pending[1](found); await b;  // the second click answers first
            pending[0](found); await a;
            var afterRace = created, shown = els.tsModeStatus1.textContent;
            var c = tsShowMode(1, 0);
            await null;
            route = 'projects.summary';  // left the page while reading: its viewers were released
            tsState.viewers = {};
            pending[2](found); await c;
            process.stdout.write(JSON.stringify([afterRace, created, shown]));
        })();
    """
    after_race, created, status = _node(script)
    assert (after_race, created) == (1, 1)
    assert status.startswith("Conformer 1 ")


@needs_node
def test_a_reload_restores_the_product_by_its_species_not_its_place():
    script = _functions("tsCandidateKeys") + r"""
        var c = {singles: [{products: [{state_id: 31}]}, {products: [{state_id: 33}]}],
                 pairs: [{products: [{state_id: 31}, {state_id: 40}]}]};
        process.stdout.write(JSON.stringify(tsCandidateKeys(c)));
    """
    assert _node(script) == [["s0", "31"], ["s1", "33"], ["p0", "31,40"]]


# The candidates route's shape: hcn -> hnc exists at M1; hcn -> hnc2 is free; a pair allows M1 and M3, M1 taken.
TS_CANDIDATES = {"singles": [
    {"products": [{"state_id": 31, "molecule_id": 3, "smiles": "[C-]#[NH+]", "description": "S0", "multiplicity": 1}],
     "allowed": [1], "default": 1, "existing": [{"multiplicity": 1, "reaction_id": 7}]},
    {"products": [{"state_id": 33, "molecule_id": 4, "smiles": "C<b>", "description": "S0", "multiplicity": 1}],
     "allowed": [1], "default": 1, "existing": []}],
    "pairs": [{"products": [{"state_id": 40, "molecule_id": 5, "smiles": "[CH3]", "description": "D0", "multiplicity": 2},
                            {"state_id": 41, "molecule_id": 6, "smiles": "[H]", "description": "D0", "multiplicity": 2}],
               "allowed": [1, 3], "default": 1, "open_shell_singlet": True,
               "existing": [{"multiplicity": 1, "reaction_id": 9}]}]}


@needs_node
def test_the_product_menu_lists_the_candidates_and_greys_out_existing_reactions():
    script = ("var sel = {value: '', disabled: true, innerHTML: ''};\n"
              + "var document = {getElementById: function () { return sel; }};\n"
              + "function tsComboSyncAll() {}\n"
              + _functions("escHtml", "tsTaken", "tsExists", "tsProductText", "tsRenderProducts")
              + f"\nvar c = {json.dumps(TS_CANDIDATES)};\n"
              + "tsRenderProducts(c); var full = [sel.innerHTML, sel.disabled];\n"
              + "tsRenderProducts(null, '(looking for products…)'); var none = [sel.innerHTML, sel.disabled];\n"
              + "tsRenderProducts({singles: [], pairs: []}); var empty = sel.innerHTML;\n"
              + "process.stdout.write(JSON.stringify([full, none, empty]));")
    (html, disabled), none, empty = _node(script)
    assert not disabled and html.startswith('<option value="">(pick a product)</option><optgroup label="1 product">')
    options = re.findall(r'<option value="(\w+)"( disabled)?>(.*?)</option>', html)
    assert [(v, bool(d)) for v, d, _ in options] == [("s0", True), ("s1", False), ("p0", False)]
    assert options[0][2].endswith("— reaction exists (#7)")
    assert "C&lt;b&gt;" in options[1][2] and "exists" not in options[1][2]
    # One free multiplicity (3) keeps the pair offered.
    assert "[CH3] (mol 5 D0, M2) + [H] (mol 6 D0, M2) · TS M: 1, 3 ⚠ open-shell singlet" == options[2][2]
    assert none == ['<option value="">(looking for products…)</option>', True]
    assert empty == '<option value="">(no matching product)</option>'


@needs_node
@pytest.mark.parametrize("key, mult, options, disabled, start", [
    ("s1", "1", ['<option value="1">1</option>'], True, False),
    ("p0", "3", ['<option value="1" disabled>1 (reaction #9 exists)</option>', '<option value="3">3</option>'],
     True, False),
    ("", "", [], True, True),
])
def test_a_taken_multiplicity_is_never_picked_and_the_cards_follow_the_picks(key, mult, options, disabled, start):
    script = (r"""
        var els = {}, drawn = [];
        function el(id) { return els[id] || (els[id] = {id: id, value: '', innerHTML: '', disabled: false,
            querySelectorAll: function () { return (this.innerHTML.match(/data-smiles="[^"]*"/g) || []).map(
                function (m) { return {dataset: {smiles: m.slice(13, -1)}}; }); }}); }
        var document = {getElementById: el};
        el('tsFamily').value = 'f'; el('tsReactant1').value = '12'; el('tsReactant2').value = '';
        el('tsProduct').value = """ + json.dumps(key) + r""";
        var tsState = {species: {families: [{family: 'f', species: [{state_id: 12, molecule_id: 1, smiles: 'C#N',
            description: 'S0', multiplicity: 1, e_sp_eh: -93.4, g_eh: null}]}]}, candidates: """
              + json.dumps(TS_CANDIDATES) + r"""};
        var identityKnown = true, TS_OPEN_SHELL = 'x';
        function tsArchived() { return false; }
        function drawStructureInto(div, smiles) { drawn.push(smiles); }
        function tsComboSyncAll() {}
        """ + _functions("escHtml", "fmtFixed", "tsFamily", "tsReactantIds", "tsCandidate", "tsCandidateAt", "tsTaken",
                         "tsStructCard", "tsRenderStructures", "tsSyncForm") + r"""
        tsSyncForm();
        var mult = el('tsMult');
        process.stdout.write(JSON.stringify([mult.value, mult.innerHTML, mult.disabled, el('tsStartBtn').disabled,
                                             el('tsWarn').innerHTML, el('tsStructures').innerHTML, drawn]));
    """)
    value, html, mult_disabled, start_disabled, warn, cards, drawn = _node(script)
    assert (value, re.findall(r"<option.*?</option>", html), mult_disabled, start_disabled) == (
        mult, options, disabled, start)
    assert ("Reaction #9 exists at M 1." in warn) == (key == "p0")
    assert "C#N" in cards and "S0 · M1 · mol 1" in cards
    # One line per energy; no G here.
    assert re.findall(r'ts-struct-energy">(.*?)</div>', cards)[0] == "E(SP) -93.400000 Eh"
    products = {"s1": ["C<b>"], "p0": ["[CH3]", "[H]"], "": []}[key]
    assert drawn == ["C#N"] + [escape(p) for p in products]
    assert ("→" in cards) == bool(key)


# A select of the product picker: placeholder, one disabled ("reaction exists") and two free options in groups.
_COMBO_SELECT = r"""
function opt(value, text, disabled, group) {
    return {value: value, textContent: text, disabled: !!disabled,
            parentNode: group ? {tagName: 'OPTGROUP', label: group} : {tagName: 'SELECT'}};
}
var changes = [];
var sel = {value: '', selectedIndex: 0, disabled: false, options: [
    opt('', '(pick a product)'), opt('s0', 'CC=O (mol 2 S0, M1) · TS M: 1 — reaction exists (#1)', true, '1 product'),
    opt('s1', 'C1CO1 (mol 3 S0, M1) · TS M: 1', false, '1 product'),
    opt('p0', 'C=C (mol 4 S0, M1) + O (mol 5 S0, M1) · TS M: 1', false, '2 products')],
    dispatchEvent: function (e) { changes.push(this.value); }};
Object.defineProperty(sel, 'value', {get: function () { return this._v || ''; }, set: function (v) {
    this._v = v; this.selectedIndex = this.options.map(function (o) { return o.value; }).indexOf(v); }});
function Event(t) { this.type = t; }
var focused = [];
function fakeEl() { return {attrs: {}, setAttribute: function (k, v) { this.attrs[k] = v; },
                            focus: function () { focused.push(this.name); }}; }
var btn = fakeEl(), pop = fakeEl(), list = fakeEl();
btn.name = 'btn'; list.name = 'list';
var painted = [];
function tsComboPaint(c) { painted.push(c.active); }
var SPECIES = {s1: [{smiles: 'C1CO1', description: 'S0', multiplicity: 1, molecule_id: 3, e_sp_eh: -153.81, g_eh: null}],
               p0: [{smiles: 'C=C', description: 'S0', multiplicity: 1, molecule_id: 4},
                    {smiles: 'O', description: 'S0', multiplicity: 1, molecule_id: 5}]};
var c = {id: 'tsProduct', sel: sel, btn: btn, pop: pop, list: list, items: [], open: true, active: -1, buf: '', bufAt: 0,
         preview: function (v) { return SPECIES[v] || []; }};
"""


@needs_node
def test_the_picker_lists_the_options_with_groups_and_disabled_entries_marked():
    script = (_COMBO_SELECT + _functions("escHtml", "tsComboItems", "tsComboMove", "tsComboListHtml")
              + "\nc.items = tsComboItems(sel); sel.value = 's1';\n"
              + "process.stdout.write(JSON.stringify([c.items, tsComboListHtml('tsProduct', c.items, 's1', 2)]));")
    items, html = _node(script)
    assert [(i["value"], i["disabled"], i["group"]) for i in items] == [
        ("", False, ""), ("s0", True, "1 product"), ("s1", False, "1 product"), ("p0", False, "2 products")]
    assert re.findall(r'class="ts-combo-group" role="presentation">([^<]*)<', html) == ["1 product", "2 products"]
    opts = re.findall(r'<div class="ts-combo-opt([^"]*)" role="option" id="tsProductOpt(\d)" data-k="\d" '
                      r'data-value="\w*" aria-selected="(\w+)"( aria-disabled="true")?>', html)
    assert opts == [("", "0", "false", ""), (" disabled", "1", "false", ' aria-disabled="true"'),
                    (" active", "2", "true", ""), ("", "3", "false", "")]
    assert "reaction exists (#1)" in html


@needs_node
def test_the_picker_keyboard_skips_disabled_entries_picks_on_enter_and_closes_on_escape():
    script = (_COMBO_SELECT + _functions("escHtml", "tsComboItems", "tsComboMove", "tsComboFind", "tsComboActivate",
                                         "tsComboClose", "tsComboPick", "tsComboSync", "tsComboKey") + r"""
        c.items = tsComboItems(sel); c.active = 0;
        var log = [];
        tsComboKey(c, 'ArrowDown', 0); log.push(c.active);      // over the disabled s0
        tsComboKey(c, 'ArrowUp', 0); log.push(c.active);
        tsComboKey(c, 'End', 0); log.push(c.active);
        tsComboKey(c, 'ArrowDown', 0); log.push(c.active);      // stays at the end
        tsComboKey(c, 'Home', 0); log.push(c.active);
        tsComboKey(c, 'c', 1000); log.push(c.active);            // type-ahead: first enabled "c…" after the placeholder
        tsComboKey(c, '=', 1100); log.push(c.active);            // "c=": C=C + O
        tsComboKey(c, 'c', 5000); log.push(c.active);            // a new search after the pause: the next "c…"
        c.active = 1; tsComboKey(c, 'Enter', 6000);              // a disabled entry is never picked
        log.push([c.open, sel.value, changes.length]);
        c.active = 3; tsComboKey(c, 'Enter', 6000);
        log.push([c.open, sel.value, changes.slice(), btn.textContent, btn.attrs['aria-expanded'], focused.slice()]);
        c.open = true; c.active = 2; var handled = tsComboKey(c, 'Escape', 7000);
        log.push([handled, c.open, sel.value, pop.hidden, tsComboKey(c, 'F5', 7000)]);
        process.stdout.write(JSON.stringify(log));
    """)
    log = _node(script)
    assert log[:8] == [2, 0, 3, 3, 0, 2, 3, 2]
    assert log[8] == [True, "", 0]
    assert log[9] == [False, "p0", ["p0"], "C=C (mol 4 S0, M1) + O (mol 5 S0, M1) · TS M: 1", "false", ["btn"]]
    assert log[10] == [True, False, "p0", True, False]


@needs_node
def test_the_hovered_option_shows_its_species_in_2d():
    script = (_COMBO_SELECT + _functions("escHtml", "fmtFixed", "tsComboItems", "tsComboActivate", "tsStructCard",
                                         "tsComboPreviewHtml") + r"""
        c.items = tsComboItems(sel);
        var out = [];
        [0, 2, 3, 2].forEach(function (k) { tsComboActivate(c, k); out.push(tsComboPreviewHtml(c)); });
        process.stdout.write(JSON.stringify([out, painted]));
    """)
    (placeholder, one, two, again), painted = _node(script)
    assert placeholder == ""
    assert re.findall(r'data-smiles="([^"]*)"', one) == ["C1CO1"] and "E(SP) -153.810000 Eh" in one
    assert re.findall(r'data-smiles="([^"]*)"', two) == ["C=C", "O"] and two.count("ts-struct-sign") == 1
    assert "no energy" in two
    # Hovering repaints only when the active option changes.
    assert painted == [0, 2, 3, 2] and again == one


_TS_ROWS = [
    {"id": 4, "reaction": "C=C.[CH2]C>>[CH2]CCC", "status": "successful", "stage": "done",
     "tasks": {"total": 9, "successful": 9}, "error": None, "flag": None,
     "summary": {"dG_r_kcal": -21.234, "dG_fwd_kcal": 7.5, "dG_rev_kcal": 28.734, "no_barrier": None,
                 "imaginary_cm": -512.0, "irc": "ok", "neb_barrier_kcal": 3.0}},
    {"id": 5, "reaction": "C=CO>>CC=O", "status": "running", "stage": "neb", "tasks": {"total": 1, "successful": 0},
     "error": None, "flag": None,
     "summary": {"dG_r_kcal": None, "dG_fwd_kcal": None, "dG_rev_kcal": None, "no_barrier": "IRC pending",
                 "imaginary_cm": None, "irc": None, "neb_barrier_kcal": None}},
]


def _ts_table_script(open_state: str, body: str) -> str:
    return (_functions("escHtml", "symHtml", "badge", "fmtFixed") + "var SA_UNITS = " + re.search(
        r"var SA_UNITS = (\{.*?\n\});", (STATIC / "analysis.js").read_text(), re.S).group(1) + ";\n"
        + f"var tsState = {{open: {open_state}, viewers: {{}}}};\nvar TS_COLS = 6;\n"
        + _functions("tsEnergy", "tsUnitLabel", "tsImag", "tsIrcCell", "tsSchemeHtml", "tsStatusCell", "tsRow",
                     "tsPanel", "tsTable")
        + f"\nvar rows = {json.dumps(_TS_ROWS)};\n" + body)


def _cells(tr: str) -> list[str]:
    return re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)


@needs_node
def test_the_overview_shows_only_the_scheme_status_and_the_three_free_energies():
    table = _node(_ts_table_script("{}", "process.stdout.write(JSON.stringify(tsTable(rows, 'kcal')));"))
    head = re.findall(r"<th(?: [^>]*)?>(.*?)</th>", table)
    assert [re.sub(r"</?span[^>]*>", "", h) for h in head] == [
        "", "Reaction", "Status", "ΔG<sub>r</sub> (kcal/mol)", "ΔG‡ fwd (kcal/mol)", "ΔG‡ rev (kcal/mol)"]
    assert table.count("<col ") == 6 and "ts-table" in table
    rows = re.findall(r'<tr class="ts-row[^"]*" data-ts-id="(\d+)">(.*?)</tr>', table, re.S)
    assert [r[0] for r in rows] == ["4", "5"]
    done, running = (_cells(r[1]) for r in rows)
    assert len(done) == len(running) == 6
    assert re.findall(r'data-smiles="([^"]*)"', done[1]) == ["C=C", "[CH2]C", "[CH2]CCC"]
    assert done[1].count('ts-scheme-sign">+<') == 1 and done[1].count("→") == 1
    assert "badge-successful" in done[2] and "done · 9/9 tasks" in done[2]
    assert done[3:] == ["-21.23", "7.50", "28.73"]
    assert "badge-running" in running[2] and running[3:] == ["—", "—", "—"]
    # ν‡, IRC and NEB are in the details only.
    assert "512i" not in table and "✓" not in table and "NEB" not in table
    assert 'aria-expanded="false"' in done[0] and "ts-detail-row" not in table


@needs_node
def test_the_chevron_opens_the_details_in_a_full_width_row_under_its_reaction():
    open_state = '{5: {html: "<div class=\\"pp-waiting\\">Reading reaction #5…</div>"}}'
    table = _node(_ts_table_script(open_state, "process.stdout.write(JSON.stringify(tsTable(rows, 'kcal')));"))
    trs = re.findall(r"<tr[^>]*>", table.split("<tbody")[1])
    assert trs == ['<tr class="ts-row" data-ts-id="4">', '<tr class="ts-row open" data-ts-id="5">',
                   '<tr class="ts-detail-row" id="tsDetail5">']
    assert 'aria-expanded="true" aria-controls="tsDetail5"' in table
    detail = table[table.index('id="tsDetail5"'):]
    assert detail.startswith('id="tsDetail5"><td colspan="6"><div class="ts-panel" data-ts-card="5">')
    assert "Reading reaction #5…" in detail
    # The columns are fixed, so an open panel cannot move them.
    assert table.count("<col ") == 6

    script = r"""
        var tsState = {open: {}, viewers: {}}, log = [];
        function tsRender() { log.push(['render', Object.keys(tsState.open)]); }
        function tsLoadDetail(id) { log.push(['load', id]); }
        function tsDropViewer(vid) { log.push(['drop', vid]); }
        function escHtml(s) { return String(s); }
        """ + _functions("tsToggle") + r"""
        tsToggle('5'); var opened = tsState.open['5'].html;
        tsToggle('5');
        process.stdout.write(JSON.stringify([log, opened]));
    """
    log, opened = _node(script)
    assert log == [["render", ["5"]], ["load", "5"], ["drop", "tsModeViewer5"], ["render", []]]
    assert "Reading reaction #5" in opened



@needs_node
def test_greek_symbols_are_kept_out_of_uppercase_headers():
    script = (_functions("escHtml", "symHtml")
              + "\nprocess.stdout.write(JSON.stringify(['Forward λ (S0 → T1)', 'ΔG_r', 'ν‡ (cm⁻¹)', 'Δσ <b>',"
              + " 'Adiabatic ΔE(T1)', 'plain'].map(symHtml)));")
    assert _node(script) == ['Forward <span class="sym">λ</span> (S0 → T1)', '<span class="sym">ΔG_r</span>',
                             '<span class="sym">ν‡</span> (cm⁻¹)', '<span class="sym">Δσ</span> &lt;b&gt;',
                             'Adiabatic <span class="sym">ΔE</span>(T1)', "plain"]
    css = (STATIC / "dashboard.css").read_text()
    assert ".sym { text-transform: none;" in css
    analysis = (STATIC / "analysis.js").read_text()
    assert "'<div class=\"sa-metric-label\">' + symHtml(it.label)" in analysis
    for head in ("σ (ppm)", "Δσ (ppm)", "δ (ppm)", "η"):
        assert f'<th><span class="sym">{head}</span></th>' in analysis


@needs_node
@pytest.mark.parametrize("header, version, method", [
    ("!r2SCAN-3c\n", "7.0", "r2SCAN-3c"), ("!r2SCAN-3c\n", "6.1", None), ("!r2SCAN0-D4 def2-SVP\n", "7.0", "r2SCAN0-D4"),
    ("!R2SCAN-3C\n", "7.0", "R2SCAN-3C"), ("!wB97X-D3 def2-SVP # r2SCAN-3c\n", "7.0", None),
    ("!r2SCAN-3cX\n", "7.0", None), ("!UKS\n! r2SCANh-D4 def2-SVP\n", "7.0", "r2SCANh-D4"),
])
def test_the_esd_note_matches_the_server_refusal(header, version, method):
    from autodft import categories
    from autodft.qm.orca.defaults import DEFAULT_HEADER_SINGLEPOINT

    script = ("var src = " + json.dumps(_functions("esdVersionProblem")) + ";\n"
              + "var R2SCAN_RE = " + re.search(r"var R2SCAN_RE = (/.*/im);", dashboard_source()).group(1) + ";\n"
              + "eval(src);\n"
              + f"process.stdout.write(JSON.stringify(esdVersionProblem({json.dumps(header)}, {json.dumps(version)})));\n")
    note = _node(script)
    server = categories.rejection({"multiplicity": 1}, {categories.ESD: True}, header, DEFAULT_HEADER_SINGLEPOINT,
                                  advanced={}, orca_version=version)
    assert (note is None) == (method is None) == (server is None)
    if method:
        assert note + "." == server and f" for {method};" in server


