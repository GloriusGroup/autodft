"""The MCP endpoint: the seven verbs as tools, over the SDK's in-process client and over /mcp on the app."""

from __future__ import annotations

import json
import re
import threading
import time

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
import httpx2  # noqa: E402
from mcp import Client  # noqa: E402
from mcp.client.streamable_http import streamable_http_client  # noqa: E402

from autodft import service  # noqa: E402
from autodft.analysis import densities  # noqa: E402
from autodft.analysis.units import HARTREE_TO_KCAL  # noqa: E402
from autodft.api.identity import Identity  # noqa: E402
from autodft.api.mcp_server import _AUTH, _server_paths, build_server  # noqa: E402
from autodft.schemas import Operation  # noqa: E402
from tests.test_rest_goldens import _seed  # noqa: E402

VERBS = ["submit", "status", "search", "results", "export", "rerun", "cancel"]
LEAN = {"skip_confsearch": True, "request_singlepoint_vertical_excitations": False, "imag_freq_tolerance": -50}


@pytest.fixture(scope="module")
def _seeded(tmp_path_factory):
    yield from _seed(tmp_path_factory)


@pytest.fixture()
def seeded(_seeded):
    _seeded.activate()
    return _seeded


def _identity(username: str) -> Identity:
    from autodft import accounts
    from autodft.db import get_session

    with get_session() as session:
        user = accounts.get_user_by_username(session, username)
        return Identity(username=user.username, is_admin=user.is_admin, user_id=user.id)


@pytest.fixture()
def nho(seeded):
    return _identity("nho")


@pytest.fixture()
def app(seeded):
    from autodft.api.app import create_app
    from autodft.config import get_active_settings

    settings = get_active_settings()
    settings.api.mcp = True
    try:
        yield create_app(settings)
    finally:
        settings.api.mcp = False


def _inproc(identity, *calls):
    """Each ``(tool, arguments)`` of *calls* through the SDK's in-process client, as *identity*."""
    async def main():
        async with Client(build_server(identity)) as client:
            return [await client.call_tool(f"autodft_{name}", args) for name, args in calls]
    return anyio.run(main)


def _one(identity, name, args=None):
    [result] = _inproc(identity, (name, args or {}))
    return result


def _http(app, *calls):
    """Each ``(headers, tool, arguments)`` of *calls* through an MCP client on *app*'s /mcp, in one lifespan."""
    async def main():
        out = []
        async with app.router.lifespan_context(app):
            for headers, name, args in calls:
                async with _transport(app, headers) as http:
                    async with Client(streamable_http_client("http://testserver/mcp", http_client=http)) as client:
                        out.append(await client.call_tool(f"autodft_{name}", args))
        return out
    return anyio.run(main)


def _raw(app, *headers):
    """A bare tools/list POST to /mcp per *headers*, in one lifespan."""
    async def main():
        async with app.router.lifespan_context(app), _transport(app, {}) as http:
            return [await http.post("/mcp", headers={"Accept": "application/json, text/event-stream", **h},
                                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) for h in headers]
    return anyio.run(main)


def _transport(app, headers) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver", headers=headers)


def _wire(data):
    return json.loads(json.dumps(data))


def _ok(result) -> dict:
    assert not result.is_error, result.content
    assert json.loads(result.content[0].text) == result.structured_content
    return result.structured_content


def _refused(result, status: int, code: str) -> dict:
    assert result.is_error
    body = result.structured_content
    assert (body["status"], body["code"]) == (status, code), body
    return body


# -- tool list ---------------------------------------------------------------------


def test_the_seven_verbs_are_the_tools_with_their_hints_and_no_caller():
    async def main():
        async with Client(build_server()) as client:
            return (await client.list_tools()).tools
    listed = anyio.run(main)
    assert sorted(t.name for t in listed) == sorted(f"autodft_{v}" for v in VERBS)
    tools = {t.name.removeprefix("autodft_"): t for t in listed}
    for name, tool in tools.items():
        assert {"caller", "ctx", "wait", "output"}.isdisjoint(tool.input_schema["properties"]), name
        assert tool.output_schema["type"] == "object", name
        assert tool.annotations.open_world_hint is False
    assert {n for n, t in tools.items() if t.annotations.read_only_hint} == {"status", "search", "results"}
    assert {n for n, t in tools.items() if t.annotations.destructive_hint} == {"export", "rerun", "cancel"}
    assert tools["submit"].annotations.destructive_hint is False
    search = tools["search"].input_schema["properties"]
    assert search["limit"]["maximum"] == 500 and search["limit"]["minimum"] == 1
    [status] = [s for s in search["status"]["anyOf"] if "enum" in s]
    [kind] = [s for s in search["type"]["anyOf"] if "enum" in s]
    assert {"failed", "COMPLETED", "running", "all"} <= set(status["enum"])
    assert {"optimization", "ts_neb", "singlepoint"} <= set(kind["enum"])
    assert set(Operation.model_fields) <= set(tools["export"].output_schema["properties"])
    assert {"offset", "max_bytes"}.isdisjoint(tools["results"].input_schema["properties"])


def _properties(schema, where):
    """``(path, property)`` of every property of *schema* and its ``$defs``."""
    for name, prop in schema.get("properties", {}).items():
        yield f"{where}.{name}", prop
    for name, sub in schema.get("$defs", {}).items():
        yield from _properties(sub, f"{where}.$defs.{name}")


def test_every_tool_argument_and_spec_field_is_described_and_descriptions_are_dedented():
    async def main():
        async with Client(build_server()) as client:
            return (await client.list_tools()).tools
    tools = anyio.run(main)
    undescribed = [path for tool in tools for path, prop in _properties(tool.input_schema, tool.name)
                   if not (prop.get("description") or "").strip()]
    assert undescribed == []
    for tool in tools:
        lines = tool.description.splitlines()
        assert lines[0].startswith("Use to ") and lines[1].startswith("Next: "), tool.name
        assert not [line for line in lines if line[:1].isspace()], tool.name


def test_the_instructions_are_a_short_playbook_ending_in_the_docs():
    async def main():
        async with Client(build_server()) as client:
            return client.instructions
    lines = anyio.run(main).splitlines()
    assert len(lines) <= 12 and sum(map(len, lines)) <= 1300 and max(map(len, lines)) <= 120
    assert "autodft://docs/" in lines[-1] and "https://niklashoelter.github.io/autodft/" in lines[-1]
    text = " ".join(lines)
    for step in ("dry_run=True", "rejected", "status(project)", "results(", "spec.reactions", "status(reaction_id)",
                 "confirm", "export", "detail="):
        assert step in text, step


# -- each tool round-trips ---------------------------------------------------------


@pytest.mark.parametrize("name, args, verb", [
    ("status", {"project": "nho:p"}, lambda who, ids: service.status(who, project="nho:p")),
    ("status", {"molecule_id": "molecule_id", "detail": "detailed"},
     lambda who, ids: service.status(who, molecule_id=ids["molecule_id"])),
    ("status", {"project": "nho:ts", "reaction_id": "reaction_id", "detail": "detailed"},
     lambda who, ids: service.status(who, project="nho:ts", reaction_id=ids["reaction_id"])),
    ("search", {"kind": "tasks", "project": "nho:p", "status": "successful", "limit": 5},
     lambda who, ids: service.search(who, "tasks", project="nho:p", status="successful", limit=5)),
    ("search", {"kind": "reactions", "project": "nho:ts"},
     lambda who, ids: service.search(who, "reactions", project="nho:ts")),
    ("results", {"project": "nho:p", "view": "energies"}, lambda who, ids: service.results(who, "nho:p", "energies")),
    ("results", {"project": "nho:p", "view": "conformers", "molecule_id": "molecule_id", "detail": "detailed"},
     lambda who, ids: service.results(who, "nho:p", "conformers", molecule_id=ids["molecule_id"])),
    ("rerun", {"project": "nho:ts", "reaction_id": "failed_reaction", "dry_run": True},
     lambda who, ids: service.rerun(who, project="nho:ts", reaction_id=ids["failed_reaction"], dry_run=True)),
    ("cancel", {"molecule_id": "molecule_id"}, lambda who, ids: service.cancel(who, molecule_id=ids["molecule_id"])),
])
def test_a_tool_returns_what_its_verb_returns(seeded, nho, name, args, verb):
    args = {k: seeded.ids.get(v, v) if isinstance(v, str) and k.endswith("_id") else v for k, v in args.items()}
    assert _ok(_one(nho, name, args)) == _server_paths(_wire(verb(nho, seeded.ids)))


def test_submit_plans_and_queues(seeded, nho):
    spec = {"project": "mcp", "smiles_list": ["CCO", "not a smiles"], **LEAN}
    planned, queued = _inproc(nho, ("submit", {"spec": spec, "dry_run": True}), ("submit", {"spec": spec}))
    planned, queued = _ok(planned), _ok(queued)
    assert planned["dry_run"] and planned["project"] == "nho/mcp"
    assert [q["smiles"] for q in planned["queued"]] == ["CCO"] and planned["queued"][0]["queue_id"] is None
    assert [r["smiles"] for r in queued["rejected"]] == ["not a smiles"]
    assert queued["queued"][0]["queue_id"] is not None
    found = _ok(_one(nho, "search", {"kind": "queue", "project": "nho:mcp"}))
    assert [q["id"] for q in found["items"]] == [queued["queued"][0]["queue_id"]]


def test_an_export_runs_in_the_background_and_names_its_download(seeded, nho):
    started = _ok(_one(nho, "export", {"project": "nho:p", "format": "csv"}))
    Operation.model_validate(started)
    assert started["id"] is not None and started["kind"] == "export_csv"
    op = _poll(nho, started["id"])
    assert op["status"] == "successful", op
    route = f"/api/jobs/{started['id']}/download"
    assert op["download"] == {"method": "GET", "path": route, "url": None, "auth": _AUTH}
    got = _ok(_one(nho, "results", {"project": "nho:p", "view": "file", "operation_id": started["id"]}))
    with open(op["result"]["server_path"], "rb") as fh:
        size = len(fh.read())
    assert got == {"filename": op["result"]["server_path"].rsplit("/", 1)[1], "bytes": size,
                   "download": {"method": "GET", "path": route, "url": None, "auth": _AUTH}}


def _poll(identity, operation_id: int, timeout: float = 60) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        op = _ok(_one(identity, "status", {"operation_id": operation_id}))
        if op["status"] != "running" or time.monotonic() > deadline:
            return op
        time.sleep(0.2)


# -- files -------------------------------------------------------------------------


@pytest.mark.parametrize("project, target, method, route", [
    ("nho:p", {"task_id": "s0_optimization", "file": "out"}, "GET", "/api/projects/nho:p/tasks/{task_id}/files/out"),
    ("nho:p", {"task_id": "s0_optimization", "file": "xyz"}, "GET", "/api/projects/nho:p/tasks/{task_id}/files/xyz"),
    ("nho:dens", {"task_id": "dens_singlepoint", "file": "eldens"}, "POST",
     "/api/projects/nho:dens/densities/{task_id}/eldens"),
    ("nho:ts", {"reaction_id": "reaction_id", "file": "mep"}, "GET", "/api/projects/nho:ts/ts/{reaction_id}/files/mep"),
])
def test_a_file_is_named_with_its_download_never_its_content(seeded, nho, project, target, method, route):
    args = {k: seeded.ids[v] if k.endswith("_id") else v for k, v in target.items()}
    got = _ok(_one(nho, "results", {"project": project, "view": "file", **args}))
    found = service.results(nho, project, "file", **args)
    assert got == {"filename": found["filename"], "bytes": found["bytes"],
                   "download": {"method": method, "path": route.format(**args), "url": None, "auth": _AUTH}}


def test_the_file_view_takes_no_paging(seeded, nho):
    for extra in ({"offset": 0}, {"max_bytes": 10}):
        body = _refused(_one(nho, "results", {"project": "nho:p", "view": "file", "file": "out",
                                              "task_id": seeded.ids["s0_optimization"], **extra}),
                        400, "invalid_request")
        assert "Unknown argument" in body["detail"]


def test_a_missing_reaction_file_is_not_found(seeded, nho):
    _refused(_one(nho, "results", {"project": "nho:ts", "view": "file", "reaction_id": seeded.ids["failed_reaction"],
                                   "file": "irc"}), 404, "not_found")


def test_a_file_lookup_holds_the_project_for_its_archive(seeded, nho, monkeypatch):
    from autodft.api import project_jobs

    seen = []
    real = service.results

    def results(*args, **kwargs):
        seen.append(project_jobs.reads_in_flight("nho/p"))
        return real(*args, **kwargs)

    monkeypatch.setattr(service, "results", results)
    _ok(_one(nho, "results", {"project": "nho:p", "view": "file", "task_id": seeded.ids["s0_optimization"],
                              "file": "out"}))
    assert seen == [1] and project_jobs.reads_in_flight("nho/p") == 0


# -- refusals and faults -----------------------------------------------------------


def test_a_refusal_is_an_error_result_with_its_envelope(seeded, nho):
    body = _refused(_one(nho, "status", {"molecule_id": 1, "operation_id": 2}), 400, "invalid_request")
    assert "Give one of" in body["detail"]
    _refused(_one(nho, "cancel", {"molecule_id": seeded.ids["molecule_id"], "confirm": "C", "dry_run": False}),
             400, "confirmation_required")
    _refused(_one(nho, "export", {"project": "nho:p", "archive": True, "confirm": "nho/other"}),
             400, "confirmation_required")


@pytest.mark.parametrize("name, args, unknown", [
    ("export", {"project": "nho:p", "molecule_id": 1}, "molecule_id"),
    ("status", {"project": "nho:p", "bogus": 1, "zzz": 2}, "bogus, zzz"),
])
def test_an_unknown_argument_is_refused_by_name(seeded, nho, name, args, unknown):
    body = _refused(_one(nho, name, args), 400, "invalid_request")
    assert body["detail"] == f"Unknown argument(s) for autodft_{name}: {unknown}."


def test_a_huge_input_is_not_echoed_in_full(seeded, nho):
    body = _refused(_one(nho, "status", {"project": "x/" + "a" * 200_000}), 400, "invalid_name")
    assert len(body["detail"]) < 1100 and "more characters" in body["detail"]


@pytest.mark.parametrize("name, args", [("status", {"molecule_id": 2**70}), ("cancel", {"molecule_id": 2**70}),
                                        ("results", {"project": "nho:p", "view": "conformers", "task_id": 2**70})])
def test_an_id_past_sqlite_range_is_not_found(seeded, nho, name, args):
    _refused(_one(nho, name, args), 404, "not_found")


@pytest.mark.parametrize("exc", [densities.CubeError("orca_plot failed"), RuntimeError("boom")])
def test_a_cube_error_or_a_fault_is_internal(seeded, nho, monkeypatch, exc):
    def raises(*args, **kwargs):
        raise exc

    monkeypatch.setattr(service, "results", raises)
    body = _refused(_one(nho, "results", {"project": "nho:p", "view": "energies"}), 500, "internal")
    assert body["detail"] == f"{type(exc).__name__}: {exc}"


def test_bad_arguments_are_an_error_result(seeded, nho):
    assert _one(nho, "search", {"kind": "tasks", "limit": 501}).is_error
    assert _one(nho, "search", {"kind": "tasks", "status": "nope"}).is_error
    assert _one(nho, "submit", {"spec": {"project": "p", "smiles": "C", "caller": "admin"}}).is_error


# -- identity and auth -------------------------------------------------------------


def test_another_users_project_is_not_found(seeded):
    from autodft import accounts
    from autodft.db import get_session

    with get_session() as session:
        if accounts.get_user_by_username(session, "eve") is None:
            accounts.create_user(session, "eve")
            session.commit()
    eve = _identity("eve")
    for name, args in (("status", {"project": "nho/p"}), ("status", {"molecule_id": seeded.ids["molecule_id"]}),
                       ("results", {"project": "nho/p", "view": "energies"}),
                       ("export", {"project": "nho/p"}),
                       ("cancel", {"project": "nho/p"})):
        _refused(_one(eve, name, args), 404, "not_found")
    assert _ok(_one(eve, "search", {"kind": "molecules"}))["total"] == 0


def test_a_priority_in_the_spec_is_an_unknown_field(seeded, nho):
    for who in (nho, _identity("admin")):
        result = _one(who, "submit", {"spec": {"project": "p", "smiles": "CCO", "priority": 10, **LEAN},
                                      "dry_run": True})
        assert result.is_error and "spec.priority" in result.content[0].text
        assert "extra_forbidden" in result.content[0].text


def test_admin_only_arguments_stay_admins(seeded, nho):
    _refused(_one(nho, "rerun", {"task_id": seeded.ids["s0_optimization"], "dry_run": True}), 403, "forbidden")
    _refused(_one(nho, "rerun", {"all_projects": True, "dry_run": True}), 403, "forbidden")


def test_no_caller_is_refused():
    assert _refused(_one(None, "status"), 401, "unauthenticated")


def test_over_http_the_key_names_the_caller(seeded, app):
    own, other, eve, admin = _http(app, (seeded.keys["nho"], "status", {"project": "p"}),
                                   (seeded.keys["nho"], "status", {"project": "nho/p"}),
                                   ({"Authorization": f"Bearer {_eve_key()}"}, "status", {"project": "nho/p"}),
                                   (seeded.keys["admin"], "status", {"project": "nho/p"}))
    assert _ok(own)["name"] == "nho/p" and _ok(other) == _ok(own)
    _refused(eve, 404, "not_found")
    assert _ok(admin)["name"] == "nho/p"


def _eve_key() -> str:
    from autodft import accounts
    from autodft.db import get_session

    with get_session() as session:
        user = accounts.get_user_by_username(session, "eve")
        if user is None:
            user, key = accounts.create_user(session, "eve")
        else:
            key = accounts.rotate_api_key(session, user)
        session.commit()
    return key


def test_over_http_without_a_key_is_refused(seeded, app):
    client = seeded.client
    client.cookies.clear()
    login = client.post("/login", data={"username": "nho", "password": seeded.keys["nho"]["X-AutoDFT-API-Key"]},
                        follow_redirects=False)
    cookie = login.cookies.get("autodft_auth")
    client.cookies.clear()
    assert cookie
    *refused, keyed = _raw(app, {}, {"X-AutoDFT-API-Key": "not-a-key"}, {"Authorization": "Bearer nope"},
                           # A signed-in browser's cookie is not a credential here.
                           {"Cookie": f"autodft_auth={cookie}", "X-Requested-With": "x"}, seeded.keys["nho"])
    for response in refused:
        assert response.status_code == 401 and response.json()["code"] == "unauthenticated"
    assert keyed.status_code == 200
    assert {t["name"] for t in keyed.json()["result"]["tools"]} == {f"autodft_{v}" for v in VERBS}


def test_a_foreign_origin_is_refused(seeded, app):
    foreign, own = _raw(app, {**seeded.keys["nho"], "Origin": "http://evil.example"},
                        {**seeded.keys["nho"], "Origin": "http://testserver"})
    assert foreign.status_code == 403 and foreign.json()["code"] == "forbidden"
    assert own.status_code == 200


def test_the_endpoint_is_off_by_default(seeded):
    from autodft.api.app import create_app
    from autodft.config import Settings, get_active_settings

    assert Settings().api.mcp is False
    app = create_app(get_active_settings())
    assert not any(getattr(r, "path", None) == "/mcp" for r in app.routes)
    [response] = _raw(app, seeded.keys["nho"])
    assert response.status_code == 404
    # Without a key, /mcp is a path like any other: to the sign-in page.
    seeded.client.cookies.clear()
    response = seeded.client.post("/mcp", json={}, follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/login?next=/mcp"


# -- the event loop ----------------------------------------------------------------


def test_verbs_run_off_the_event_loop(seeded, nho, monkeypatch):
    seen = {}
    real = service.status

    def status(*args, **kwargs):
        seen["verb"] = threading.get_ident()
        return real(*args, **kwargs)

    monkeypatch.setattr(service, "status", status)

    async def main():
        seen["loop"] = threading.get_ident()
        async with Client(build_server(nho)) as client:
            return await client.call_tool("autodft_status", {"project": "nho:p"})

    _ok(anyio.run(main))
    assert seen["verb"] != seen["loop"]


def test_a_slow_verb_does_not_stall_the_app(seeded, app, monkeypatch):
    real = service.status

    def slow(*args, **kwargs):
        time.sleep(1.0)
        return real(*args, **kwargs)

    monkeypatch.setattr(service, "status", slow)

    async def main():
        async with app.router.lifespan_context(app):
            async with _transport(app, seeded.keys["nho"]) as http:
                async with Client(streamable_http_client("http://testserver/mcp", http_client=http)) as client:
                    done = {}

                    async def call():
                        await client.call_tool("autodft_status", {"project": "nho:p"})
                        done["mcp"] = time.monotonic()

                    async with anyio.create_task_group() as tg:
                        tg.start_soon(call)
                        await anyio.sleep(0.2)
                        await http.get("/api/whoami")
                        done["rest"] = time.monotonic()
                    return done

    done = anyio.run(main)
    assert done["rest"] < done["mcp"]


# -- archive, last: it deletes the project's job folders ---------------------------


def test_an_archive_runs_in_the_background_and_is_polled(seeded, nho):
    preview = _ok(_one(nho, "cancel", {"project": "nho:dens"}))
    assert preview
    started = _ok(_one(nho, "export", {"project": "nho:dens", "archive": True, "confirm": "nho/dens"}))
    assert started["kind"] == "archive" and started["id"] is not None
    op = _poll(nho, started["id"])
    assert op["status"] == "successful", op
    projects = {p["name"]: p for p in _ok(_one(nho, "search", {"kind": "projects"}))["items"]}
    assert projects["nho/dens"]["archived"]


# -- refusals say what to do next ----------------------------------------------------


def test_an_invalid_smiles_points_at_the_smiles_rules(seeded, nho):
    body = _refused(_one(nho, "submit", {"spec": {"project": "hints", "smiles": "C1CC"}}), 400, "invalid_smiles")
    assert body["detail"].endswith("See docs/guide/submitting.md#smiles-rules.")


def test_a_not_found_id_points_at_search(seeded, nho):
    for args, kind in (({"molecule_id": 10 ** 6}, "molecules"), ({"project": "nho:nope"}, "projects"),
                       ({"reaction_id": 10 ** 6}, "reactions"), ({"operation_id": 10 ** 6}, "operations")):
        assert f"autodft_search kind {kind}" in _refused(_one(nho, "status", args), 404, "not_found")["detail"], args
    body = _refused(_one(_identity("admin"), "rerun", {"task_id": 10 ** 6, "dry_run": True}), 404, "not_found")
    assert "autodft_search kind tasks" in body["detail"]


def test_a_missing_confirm_names_the_exact_value(seeded, nho):
    for name, args in (("cancel", {"project": "nho:p", "dry_run": False}),
                       ("export", {"project": "nho:p", "archive": True})):
        body = _refused(_one(nho, name, args), 400, "confirmation_required")
        assert body["detail"].startswith("Confirmation required: send confirm 'nho/p'"), name


def test_a_reaction_of_a_foreign_state_says_to_submit_its_molecule_first(seeded, nho):
    molecule = service.status(nho, molecule_id=seeded.ids["molecule_id"])["molecule"]
    states = {s["label"]: s["id"] for s in molecule["states"]}
    spec = {"project": "nho/ts", "reactions": [{"reactants": [states["S0"]], "products": [states["T1"]]}]}
    detail = _refused(_one(nho, "submit", {"spec": spec}), 400, "invalid_request")["detail"]
    assert "submit its molecule to the project first" in detail
    assert detail.endswith("See docs/guide/transition-states.md#species-and-what-may-be-combined.")


def test_extend_refusals_say_what_to_submit_instead(seeded, nho):
    from autodft import accounts
    from autodft.db import get_session

    with get_session() as session:
        accounts.get_or_create_project(session, accounts.get_user_by_username(session, "nho"), "empty")
        session.commit()
    body = _refused(_one(nho, "submit", {"spec": {"project": "nho/empty", "extend": True, "request_t1": True}}),
                    400, "conflict")
    assert "Submit the molecules without extend instead." in body["detail"]
    assert body["detail"].endswith("See docs/guide/submitting.md#extend-a-project.")
    out = _ok(_one(nho, "submit", {"spec": {"project": "nho/p", "extend": True, "smiles_list": ["CCO"],
                                            "request_t1": True}, "dry_run": True}))
    assert out["rejected"][0]["detail"].endswith("submit it without extend first.")


# -- concise and detailed ------------------------------------------------------------


def _both(identity, name, args):
    concise, detailed = _inproc(identity, (name, args), (name, {**args, "detail": "detailed"}))
    concise, detailed = _ok(concise), _ok(detailed)
    assert len(json.dumps(concise)) < len(json.dumps(detailed)), (name, args)
    return concise, detailed


def test_concise_status_keeps_counts_and_ids(seeded, nho):
    concise, detailed = _both(nho, "status", {"project": "nho:p", "view": "molecules"})
    [molecule] = concise["molecules"]
    assert {s["description"] for s in molecule["states"]} == {"S0", "T1", "ox", "red"}
    for state in molecule["states"]:
        assert set(state) == {"id", "description", "charge", "multiplicity", "confsearch", "conformers", "tasks",
                              "failed_task_ids", "lost_bonds"}
    concise, detailed = _both(nho, "status", {"molecule_id": seeded.ids["molecule_id"]})
    assert [t["id"] for t in concise["tasks"]] == [t["id"] for t in detailed["tasks"]]
    assert all(set(t) <= {"id", "state_id", "type", "status", "fail_reason"} for t in concise["tasks"])
    concise, _ = _both(nho, "status", {"project": "nho:ts", "reaction_id": seeded.ids["reaction_id"]})
    assert concise["results"]["conformers"] and all(
        "xyz" not in c and "mode" not in c for c in concise["results"]["conformers"])


def test_concise_results_keep_energies_and_compact_observables(seeded, nho):
    concise, detailed = _both(nho, "results", {"project": "nho:p", "view": "conformers",
                                                "molecule_id": seeded.ids["molecule_id"]})
    for row, full in zip(concise["results"], detailed["results"]):
        assert (row["task_id"], row["energy_eh"]) == (full["task_id"], full["energy_eh"])
        assert set(row["observables"]) | set(row["omitted"]) == set(full["observables"])
    assert any("transitions" in row["omitted"] for row in concise["results"])
    concise, _ = _both(nho, "results", {"project": "nho:p", "view": "state_analysis"})
    assert all("modes" not in m and "picks" in m for m in concise["molecules"])


def test_concise_submit_keeps_only_warned_checks(seeded, nho):
    args = {"spec": {"project": "hints", "smiles_list": ["CCO", "[CH2]C[CH2]C[CH2]"]}, "dry_run": True}
    concise, detailed = _both(nho, "submit", args)
    assert set(detailed["validation"]) == {"CCO", "[CH2]C[CH2]C[CH2]"}
    assert set(concise["validation"]) == {s for s, c in detailed["validation"].items() if c.get("warning")}


# -- docs resources ------------------------------------------------------------------


def _resources(server):
    async def main():
        async with Client(server) as client:
            listed = (await client.list_resources()).resources
            return listed, {str(r.uri): (await client.read_resource(str(r.uri))).contents[0].text for r in listed}
    return anyio.run(main)


def test_the_docs_pages_are_resources_read_at_request_time(tmp_path, monkeypatch):
    from autodft.api import mcp_server

    listed, read = _resources(build_server())
    assert {str(r.uri) for r in listed} == {f"autodft://docs/{p}" for p in mcp_server.DOC_PAGES}
    assert all(r.mime_type == "text/markdown" and r.description for r in listed)
    for uri, text in read.items():
        assert text == (mcp_server.DOCS / f"{uri.removeprefix('autodft://docs/')}.md").read_text(encoding="utf-8")
    (tmp_path / "guide").mkdir()
    page = tmp_path / "guide" / "submitting.md"
    page.write_text("# before\n")
    monkeypatch.setattr(mcp_server, "DOCS", tmp_path)
    server = build_server()
    page.write_text("# after\n")
    listed, read = _resources(server)
    assert read == {"autodft://docs/guide/submitting": "# after\n"}


def test_without_a_docs_directory_there_are_no_resources(tmp_path, monkeypatch):
    from autodft.api import mcp_server

    monkeypatch.setattr(mcp_server, "DOCS", tmp_path / "missing")
    listed, read = _resources(build_server())
    assert listed == [] and read == {}


def test_over_http_a_download_names_its_url_on_this_server(seeded, app):
    [got] = _http(app, (seeded.keys["nho"], "results", {"project": "nho:p", "view": "file", "file": "out",
                                                         "task_id": seeded.ids["s0_optimization"]}))
    route = f"/api/projects/nho:p/tasks/{seeded.ids['s0_optimization']}/files/out"
    assert _ok(got)["download"] == {"method": "GET", "path": route, "url": f"http://testserver{route}", "auth": _AUTH}


# -- evaluation round 1 ----------------------------------------------------------------

_RFC3339 = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)$")


def _tools():
    async def main():
        async with Client(build_server()) as client:
            return (await client.list_tools()).tools
    return {t.name.removeprefix("autodft_"): t for t in anyio.run(main)}


def _server_path_free(value, where="") -> list[str]:
    """Paths of every ``path`` key outside a ``download``."""
    if isinstance(value, dict):
        return [p for k, v in value.items() if k != "download"
                for p in ([f"{where}.{k}"] if k == "path" else []) + _server_path_free(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [p for v in value for p in _server_path_free(v, where)]
    return []


def test_every_structured_result_matches_its_output_schema(seeded, nho):
    from jsonschema import Draft202012Validator, FormatChecker

    checker = FormatChecker()
    checker.checks("date-time")(lambda value: not isinstance(value, str) or bool(_RFC3339.match(value)))
    ids = seeded.ids
    failed_opt = service.status(nho, molecule_id=ids["fail_molecule"])["tasks"][0]["id"]
    csv = _ok(_one(nho, "export", {"project": "nho:p", "format": "csv"}))
    _poll(nho, csv["id"])
    files = _ok(_one(nho, "export", {"project": "nho:p", "format": "files"}))
    _poll(nho, files["id"])
    calls = [("submit", {"spec": {"project": "schema", "smiles_list": ["CCO", "not a smiles"]}, "dry_run": True}),
             ("submit", {"spec": {"project": "nho/p", "extend": True, "request_t1": True}, "dry_run": True}),
             ("status", {}), ("status", {"project": "nho:p", "view": "extend"}),
             ("status", {"operation_id": csv["id"]}), ("status", {"operation_id": files["id"]}),
             ("search", {"kind": "reactions"}), ("search", {"kind": "jobs", "status": "failed"}),
             *[("search", {"kind": k, "project": "nho:p"} if k in ("operations", "reactions") else {"kind": k})
               for k in service.SearchKind.__args__],
             *[(name, {**args, "detail": d}) for d in ("concise", "detailed") for name, args in (
                 ("submit", {"spec": {"project": "schema", "smiles_list": ["CCO"]}, "dry_run": True}),
                 ("status", {"project": "nho:p"}), ("status", {"project": "nho:p", "view": "molecules"}),
                 ("status", {"molecule_id": ids["molecule_id"]}), ("status", {"molecule_id": ids["fail_molecule"]}),
                 ("status", {"project": "nho:ts", "reaction_id": ids["reaction_id"]}),
                 ("status", {"project": "nho:ts", "reaction_id": ids["failed_reaction"]}),
                 *[("results", {"project": "nho:p", "view": v}) for v in service.ResultView.__args__ if v != "file"])],
             ("results", {"project": "nho:p", "view": "file", "file": "out", "task_id": ids["s0_singlepoint"]}),
             ("results", {"project": "nho:fail", "view": "file", "file": "out", "task_id": failed_opt}),
             ("results", {"project": "nho:p", "view": "file", "operation_id": csv["id"]}),
             ("results", {"project": "nho:p", "view": "file", "operation_id": files["id"]}),
             ("rerun", {"project": "nho:ts", "reaction_id": ids["failed_reaction"], "dry_run": True}),
             ("cancel", {"molecule_id": ids["molecule_id"]}), ("cancel", {"project": "nho:p"}),
             ("cancel", {"project": "nho:p", "unfinished": True}),
             ("cancel", {"project": "nho:ts", "reaction_id": ids["failed_reaction"]})]
    tools = _tools()
    for (name, args), result in zip(calls, _inproc(nho, *calls)):
        body = _ok(result)
        errors = [e.message for e in Draft202012Validator(tools[name].output_schema, format_checker=checker)
                  .iter_errors(body)]
        assert errors == [], (name, args, errors)
        assert _server_path_free(body) == [], (name, args)


def test_a_failed_tasks_output_is_named_with_its_download(seeded, nho):
    [task] = service.status(nho, molecule_id=seeded.ids["fail_molecule"])["tasks"]
    assert task["status"] == "failed"
    got = _ok(_one(nho, "results", {"project": "nho:fail", "view": "file", "file": "out", "task_id": task["id"]}))
    assert got["download"]["path"] == f"/api/projects/nho:fail/tasks/{task['id']}/files/out"
    assert got["filename"].endswith(".out") and got["bytes"] > 0


def test_energies_name_their_molecule_state_and_type(seeded, nho):
    tasks = _ok(_one(nho, "results", {"project": "nho:p", "view": "energies"}))["tasks"]
    entry = tasks[str(seeded.ids["s0_singlepoint"])]
    assert entry["molecule_id"] == seeded.ids["molecule_id"] and entry["smiles"] == "CCC(C)=O"
    assert (entry["state"], entry["type"]) == ("S0", "singlepoint")
    assert {e["type"] for e in tasks.values()} >= {"singlepoint", "singlepoint_vert_ox"}


def test_reactions_are_searched_without_a_project_and_counted_in_the_overview(seeded, nho):
    found = _ok(_one(nho, "search", {"kind": "reactions"}))
    assert {r["id"] for r in found["items"]} == {seeded.ids["reaction_id"], seeded.ids["failed_reaction"]}
    assert {r["project"] for r in found["items"]} == {"nho/ts"}
    reactions = _ok(_one(nho, "status", {}))["reactions"]
    assert reactions["total"] == 2 and reactions["failed"] == 1


def test_an_extend_dry_run_says_what_each_molecule_gains_and_keeps(seeded, nho):
    out = _ok(_one(nho, "submit", {"spec": {"project": "nho/p", "extend": True, "request_spec_ir": True},
                                   "dry_run": True}))
    [entry] = out["queued"]
    assert entry["adds"] == {"states": [], "categories": ["IR"], "singlepoints": False}
    assert entry["kept_tasks"] == len(service.status(nho, molecule_id=seeded.ids["molecule_id"])["tasks"])


def test_a_files_export_is_one_zip_download(seeded, nho):
    import io
    import zipfile

    started = _ok(_one(nho, "export", {"project": "nho:p", "format": "files"}))
    op = _poll(nho, started["id"])
    route = f"/api/jobs/{started['id']}/download"
    assert op["status"] == "successful" and op["download"]["path"] == route
    got = _ok(_one(nho, "results", {"project": "nho:p", "view": "file", "operation_id": started["id"]}))
    assert got["filename"] == "p_files.zip" and got["download"]["path"] == route
    response = seeded.client.get(route, headers=seeded.keys["nho"])
    assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(response.content)).namelist()
    assert any(n.startswith("p/molecules/") and n.endswith("opt.xyz") for n in names), names


def test_header_fields_say_only_admin_creates_headers(seeded, nho):
    spec = _tools()["submit"].input_schema["$defs"]["Submission"]["properties"]
    for slot in ("confsearch", "optimization", "singlepoint"):
        assert "autodft_search" in spec[f"header_{slot}_id"]["description"]
        assert "only admin creates headers" in spec[f"header_{slot}"]["description"]
    body = _refused(_one(nho, "submit", {"spec": {"project": "hints", "smiles": "CCO",
                                                  "header_singlepoint": "! PBE def2-SVP\n"}}), 403, "forbidden")
    assert "only admin creates headers" in body["detail"] and "autodft_search kind headers" in body["detail"]


def test_a_running_reactions_summary_has_the_reaction_energy(seeded, nho):
    detail = _ok(_one(nho, "status", {"project": "nho:ts", "reaction_id": seeded.ids["failed_reaction"],
                                      "detail": "detailed"}))
    species = detail["results"]["species"]
    de = sum(s["e_sp"] for s in species["products"]) - sum(s["e_sp"] for s in species["reactants"])
    de *= HARTREE_TO_KCAL
    assert detail["summary"]["dE_r_kcal"] == pytest.approx(de, abs=1e-3)
    assert detail["summary"]["dG_r_kcal"] is not None and detail["summary"]["dG_fwd_kcal"] is None


def test_the_instructions_ask_for_plain_language():
    async def main():
        async with Client(build_server()) as client:
            return client.instructions
    assert "plain language" in anyio.run(main)


# -- evaluation round 2 ----------------------------------------------------------------

_BARE_CALL = re.compile(r"(?<![\w.])(submit|status|search|results|export|rerun|cancel)\(")


def test_every_tool_is_prefixed_and_no_text_names_a_bare_tool():
    async def main():
        async with Client(build_server()) as client:
            return client.instructions, (await client.list_tools()).tools
    instructions, tools = anyio.run(main)
    assert all(t.name.startswith("autodft_") for t in tools)
    for text in [instructions, *(t.description for t in tools)]:
        assert not _BARE_CALL.search(text), _BARE_CALL.search(text).group(0)


def test_the_instructions_say_the_agent_cannot_download_or_see_the_key():
    async def main():
        async with Client(build_server()) as client:
            return client.instructions
    text = anyio.run(main)
    assert "cannot download" in text and "API key" in text and len(text.splitlines()) <= 12


def test_rest_molecule_detail_names_each_jobs_orca_error(seeded):
    body = seeded.client.get(f"/api/molecules/{seeded.ids['fail_molecule']}", headers=seeded.keys["nho"]).json()
    assert all("orca_error" in job for state in body["states"] for task in state["tasks"] for job in task["jobs"])


def test_submit_names_queue_entries_not_molecules(seeded, nho):
    out = _ok(_one(nho, "submit", {"spec": {"project": "queued", "smiles_list": ["CCO"]}, "dry_run": True}))
    [entry] = out["queued"]
    assert "id" not in entry and entry["queue_id"] is None and entry["molecule_id"] is None
    out = _ok(_one(nho, "submit", {"spec": {"project": "nho/p", "extend": True, "request_spec_ir": True},
                                   "dry_run": True}))
    assert out["queued"][0]["molecule_id"] == seeded.ids["molecule_id"]
    described = _tools()["submit"].output_schema["properties"]["queued"]["description"]
    assert "queue_id" in described and "autodft_status" in described
    response = seeded.client.post("/api/submit", headers=seeded.keys["nho"],
                                  json={"project": "queued", "smiles": "CCN", **LEAN})
    assert "queue_id" in response.json() and "id" not in response.json()


def test_a_files_export_is_downloadable_and_the_route_names_the_key_header(seeded, nho):
    started = _ok(_one(nho, "export", {"project": "nho:p", "format": "files"}))
    op = _poll(nho, started["id"])
    assert op["result"]["downloadable"] is True
    download = _tools()["results"].output_schema["$defs"]["Download"]["properties"]["path"]["description"]
    assert "Authorization: Bearer" in download and "X-AutoDFT-API-Key" in download


def test_a_conformer_search_names_its_output_and_ensemble(seeded, nho):
    task = min((t for t in service.status(nho, molecule_id=seeded.ids["molecule_id"])["tasks"]
                if t["type"] == "confsearch"), key=lambda t: t["id"])
    out, xyz = _inproc(nho, *[("results", {"project": "nho:p", "view": "file", "file": kind, "task_id": task["id"]})
                              for kind in ("out", "xyz")])
    assert _ok(out)["filename"].endswith("_confsearch.out")
    assert _ok(xyz)["filename"].endswith("_confsearch_ensemble.xyz") and _ok(xyz)["bytes"] > 0


def test_an_input_error_tells_what_to_do_next():
    from autodft.api.mcp_server import _concise_molecule

    found = {"molecule": {"id": 1, "smiles": "C", "project": "a/b", "kind": "species", "archived": False,
                          "states": []},
             "tasks": [{"id": 5, "state_id": 1, "type": "singlepoint", "status": "failed", "jobs": [
                 {"attempt": 1, "fail_reason": "['Input Error']", "orca_error": "INPUT ERROR / UNRECOGNIZED"}]}]}
    [task] = _concise_molecule(found)["tasks"]
    assert "resubmit with a different header" in task["next"] and "admin" in task["next"]


def test_results_name_their_method_and_solvent(seeded, nho):
    method = "wB97X-D3/def2-TZVP, CPCM(MeCN)"
    energies = _ok(_one(nho, "results", {"project": "nho:p", "view": "energies"}))["tasks"]
    assert {e["method"] for e in energies.values()} == {method}
    photophysics = _ok(_one(nho, "results", {"project": "nho:p", "view": "photophysics"}))
    assert {m["method"] for m in photophysics["molecules"]} == {method}
    [done] = [r for r in _ok(_one(nho, "search", {"kind": "reactions"}))["items"]
              if r["id"] == seeded.ids["reaction_id"]]
    assert done["method"]


def test_the_method_label_reads_header_and_solvation():
    from autodft.qm.orca.advanced import method_label

    gas = {"advanced": {"singlepoint": {"grid": "DEFGRID3", "solvation": "omit", "solvent": "MeCN",
                                        "nprocs": 8, "maxcore": 1500}}}
    assert method_label("! wB97X-D3 def2-TZVP\n", gas) == "wB97X-D3/def2-TZVP, gas phase"
    assert method_label("! B3LYP def2-SVP TightSCF SMD(water)\n", {}) == "B3LYP/def2-SVP, SMD(water)"


def test_the_overview_has_time_open_tasks_and_typical_runtimes(seeded, nho):
    overview = _ok(_one(nho, "status", {}))
    assert _RFC3339.match(overview["server_time"])
    assert set(overview["open_tasks"]) <= {"nho/p", "nho/ts", "nho/dens", "nho/fail"}
    assert {"optimization", "singlepoint"} <= set(overview["typical_runtime_minutes"])
    assert all(r["median"] >= 0 and r["jobs"] > 0 for r in overview["typical_runtime_minutes"].values())


def test_a_reaction_names_when_its_stage_began(seeded, nho):
    for reaction in _ok(_one(nho, "search", {"kind": "reactions"}))["items"]:
        assert _RFC3339.match(reaction["stage_started_at"]), reaction


# -- evaluation round 3 ----------------------------------------------------------------


def test_every_download_names_the_auth_header(seeded, nho):
    got = _ok(_one(nho, "results", {"project": "nho:p", "view": "file", "file": "out",
                                    "task_id": seeded.ids["s0_optimization"]}))
    assert got["download"]["auth"] == "Authorization: Bearer <your API key> (or X-AutoDFT-API-Key: <your API key>)"


def test_the_input_error_hint_follows_every_failed_task_and_job():
    from autodft.api.mcp_server import _INPUT_ERROR_NEXT, _with_next

    job = {"id": 1, "success": False, "orca_error": "INPUT ERROR / UNRECOGNIZED"}
    found = {"items": [{"id": 5, "status": "failed", "orca_error": "INPUT ERROR / X"}, {"id": 6, "orca_error": None}],
             "tasks": [{"id": 7, "jobs": [job]}]}
    hinted = _with_next(found)
    assert hinted["items"][0]["next"] == _INPUT_ERROR_NEXT and "next" not in hinted["items"][1]
    assert hinted["tasks"][0]["jobs"][0]["next"] == _INPUT_ERROR_NEXT
    assert "re-run their own optimisation" in _INPUT_ERROR_NEXT and "admin-only" in _INPUT_ERROR_NEXT


def test_a_failed_task_row_names_its_orca_error(seeded, nho):
    [row] = [t for t in _ok(_one(nho, "search", {"kind": "tasks", "status": "failed"}))["items"]
             if t["smiles"] == "CCC(C)=O"]
    assert "orca_error" in row


def test_the_overview_names_the_molecules_with_open_work(seeded, nho):
    from autodft.db import get_session
    from autodft.models import ComputationTask, Molecule, MoleculeState, TaskStatus
    from sqlmodel import select

    with get_session() as session:
        task = session.exec(select(ComputationTask).join(MoleculeState).join(Molecule)
                            .where(Molecule.project_name == "nho/p")).first()
        task_id, before, task.status = task.id, task.status, TaskStatus.pending
        session.add(task)
        session.commit()
    try:
        open_work = _ok(_one(nho, "status", {}))["open_molecules"]
        assert open_work["nho/p"] == {"count": 1, "molecules": [{"id": seeded.ids["molecule_id"],
                                                                 "smiles": "CCC(C)=O"}]}
    finally:
        with get_session() as session:
            task = session.get(ComputationTask, task_id)
            task.status = before
            session.add(task)
            session.commit()



def test_concise_methods_drop_the_input_templates(seeded, nho):
    concise, detailed = _both(nho, "results", {"project": "nho:p", "view": "methods"})
    assert all("input" in i for g in detailed["groups"] for i in g["inputs"])
    assert all("input" not in i and i["task_type"] for g in concise["groups"] for i in g["inputs"])
    assert concise["groups"][0]["headers"] == detailed["groups"][0]["headers"]
