"""The MCP endpoint: the seven verbs as tools, over the SDK's in-process client and over /mcp on the app."""

from __future__ import annotations

import base64
import json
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
from autodft.api.identity import Identity  # noqa: E402
from autodft.api.mcp_server import MAX_BYTES, build_server  # noqa: E402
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
            return [await client.call_tool(name, args) for name, args in calls]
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
                        out.append(await client.call_tool(name, args))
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
    tools = {t.name: t for t in anyio.run(main)}
    assert sorted(tools) == sorted(VERBS)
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
    [max_bytes] = [s for s in tools["results"].input_schema["properties"]["max_bytes"]["anyOf"] if "maximum" in s]
    assert max_bytes["maximum"] == MAX_BYTES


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
        assert tool.description.startswith("Use to "), tool.name
        assert not [line for line in tool.description.splitlines() if line[:1].isspace()], tool.name


# -- each tool round-trips ---------------------------------------------------------


@pytest.mark.parametrize("name, args, verb", [
    ("status", {"project": "nho:p"}, lambda who, ids: service.status(who, project="nho:p")),
    ("status", {"molecule_id": "molecule_id"}, lambda who, ids: service.status(who, molecule_id=ids["molecule_id"])),
    ("status", {"project": "nho:ts", "reaction_id": "reaction_id"},
     lambda who, ids: service.status(who, project="nho:ts", reaction_id=ids["reaction_id"])),
    ("search", {"kind": "tasks", "project": "nho:p", "status": "successful", "limit": 5},
     lambda who, ids: service.search(who, "tasks", project="nho:p", status="successful", limit=5)),
    ("search", {"kind": "reactions", "project": "nho:ts"},
     lambda who, ids: service.search(who, "reactions", project="nho:ts")),
    ("results", {"project": "nho:p", "view": "energies"}, lambda who, ids: service.results(who, "nho:p", "energies")),
    ("results", {"project": "nho:p", "view": "conformers", "molecule_id": "molecule_id"},
     lambda who, ids: service.results(who, "nho:p", "conformers", molecule_id=ids["molecule_id"])),
    ("rerun", {"project": "nho:ts", "reaction_id": "failed_reaction", "dry_run": True},
     lambda who, ids: service.rerun(who, project="nho:ts", reaction_id=ids["failed_reaction"], dry_run=True)),
    ("cancel", {"molecule_id": "molecule_id"}, lambda who, ids: service.cancel(who, molecule_id=ids["molecule_id"])),
])
def test_a_tool_returns_what_its_verb_returns(seeded, nho, name, args, verb):
    args = {k: seeded.ids.get(v, v) if isinstance(v, str) and k.endswith("_id") else v for k, v in args.items()}
    assert _ok(_one(nho, name, args)) == _wire(verb(nho, seeded.ids))


def test_submit_plans_and_queues(seeded, nho):
    spec = {"project": "mcp", "smiles_list": ["CCO", "not a smiles"], **LEAN}
    planned, queued = _inproc(nho, ("submit", {"spec": spec, "dry_run": True}), ("submit", {"spec": spec}))
    planned, queued = _ok(planned), _ok(queued)
    assert planned["dry_run"] and planned["project"] == "nho/mcp"
    assert [q["smiles"] for q in planned["queued"]] == ["CCO"] and planned["queued"][0]["id"] is None
    assert [r["smiles"] for r in queued["rejected"]] == ["not a smiles"]
    assert queued["queued"][0]["id"] is not None
    found = _ok(_one(nho, "search", {"kind": "queue", "project": "nho:mcp"}))
    assert [q["id"] for q in found["items"]] == [queued["queued"][0]["id"]]


def test_an_export_runs_in_the_background_and_its_file_is_fetched(seeded, nho):
    started = _ok(_one(nho, "export", {"project": "nho:p", "format": "csv"}))
    Operation.model_validate(started)
    assert started["id"] is not None and started["kind"] == "export_csv"
    op = _poll(nho, started["id"])
    assert op["status"] == "successful", op
    got = _ok(_one(nho, "results", {"project": "nho:p", "view": "file", "operation_id": started["id"]}))
    with open(op["result"]["path"], "rb") as fh:
        assert got["content"].encode() == fh.read()
    assert got["encoding"] == "utf-8" and not got["truncated"] and got["filename"].endswith(".csv")
    assert "path" not in got


def _poll(identity, operation_id: int, timeout: float = 60) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        op = _ok(_one(identity, "status", {"operation_id": operation_id}))
        if op["status"] != "running" or time.monotonic() > deadline:
            return op
        time.sleep(0.2)


def test_a_workbook_export_comes_base64(seeded, nho):
    started = _ok(_one(nho, "export", {"project": "nho:p", "format": "xlsx"}))
    assert _poll(nho, started["id"])["status"] == "successful"
    got = _ok(_one(nho, "results", {"project": "nho:p", "view": "file", "operation_id": started["id"]}))
    assert got["encoding"] == "base64" and base64.b64decode(got["content"])[:2] == b"PK"


# -- files -------------------------------------------------------------------------


def test_file_content_is_capped_and_pages(seeded, nho):
    args = {"project": "nho:p", "view": "file", "task_id": seeded.ids["s0_optimization"], "file": "out"}
    path = service.results(nho, "nho:p", "file", task_id=seeded.ids["s0_optimization"], file="out")["path"]
    with open(path, "rb") as fh:
        whole = fh.read()
    first, rest, past = _inproc(nho, ("results", {**args, "max_bytes": 10}),
                                ("results", {**args, "offset": 10, "max_bytes": MAX_BYTES}),
                                ("results", {**args, "offset": len(whole)}))
    first, rest, past = _ok(first), _ok(rest), _ok(past)
    assert (first["length"], first["truncated"], first["bytes"]) == (10, True, len(whole))
    assert not rest["truncated"] and (first["content"] + rest["content"]).encode() == whole
    assert (past["length"], past["content"], past["truncated"]) == (0, "", False)
    assert _one(nho, "results", {**args, "max_bytes": MAX_BYTES + 1}).is_error


def test_a_text_page_ends_on_a_whole_character(seeded, nho, tmp_path, monkeypatch):
    path = tmp_path / "output.out"
    path.write_bytes("aé€😀b".encode())  # 1 + 2 + 3 + 4 + 1 bytes
    found = {"path": str(path), "filename": "x.out", "bytes": path.stat().st_size}
    monkeypatch.setattr(service, "results", lambda *args, **kwargs: found)
    args = {"project": "nho:p", "view": "file", "task_id": seeded.ids["s0_optimization"], "file": "out"}
    text, offset = "", 0
    while True:
        page = _ok(_one(nho, "results", {**args, "offset": offset, "max_bytes": 4}))
        text, offset = text + page["content"], offset + page["length"]
        if not page["truncated"]:
            break
    assert text == "aé€😀b"
    first = _ok(_one(nho, "results", {**args, "max_bytes": 2}))
    assert (first["content"], first["length"]) == ("a", 1)


def test_a_file_gone_before_it_is_read_is_not_found(seeded, nho, tmp_path, monkeypatch):
    gone = {"path": str(tmp_path / "gone" / "output.out"), "filename": "x.out", "bytes": 5}
    monkeypatch.setattr(service, "results", lambda *args, **kwargs: gone)
    body = _refused(_one(nho, "results", {"project": "nho:p", "view": "file", "task_id": 1, "file": "out"}),
                    404, "not_found")
    assert body["detail"] == "The file is no longer on disk." and str(tmp_path) not in json.dumps(body)


def test_paging_is_for_the_file_view(seeded, nho):
    for extra in ({"offset": 0}, {"max_bytes": 10}):
        _refused(_one(nho, "results", {"project": "nho:p", "view": "energies", **extra}), 400, "invalid_request")


def test_a_reaction_file_is_reachable(seeded, nho):
    got = _ok(_one(nho, "results", {"project": "nho:ts", "view": "file", "reaction_id": seeded.ids["reaction_id"],
                                    "file": "mep"}))
    assert got["content"] == "MEP\n" and got["filename"].startswith(f"ts{seeded.ids['reaction_id']}_task")
    _refused(_one(nho, "results", {"project": "nho:ts", "view": "file", "reaction_id": seeded.ids["failed_reaction"],
                                   "file": "irc"}), 404, "not_found")


def test_a_file_read_holds_the_project_for_its_archive(seeded, nho, monkeypatch):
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
    assert body["detail"] == f"Unknown argument(s) for {name}: {unknown}."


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


def test_admin_only_arguments_stay_admins(seeded, nho):
    _refused(_one(nho, "submit", {"spec": {"project": "p", "smiles": "CCO", "priority": 5, **LEAN},
                                  "dry_run": True}), 400, "invalid_option")
    _refused(_one(nho, "rerun", {"task_id": seeded.ids["s0_optimization"], "dry_run": True}), 403, "forbidden")
    _refused(_one(nho, "rerun", {"all_projects": True, "dry_run": True}), 403, "forbidden")
    admin = _identity("admin")
    assert _ok(_one(admin, "submit", {"spec": {"project": "mine", "smiles": "CCCO", "priority": 5, **LEAN},
                                      "dry_run": True}))["queued"]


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
    assert keyed.status_code == 200 and {t["name"] for t in keyed.json()["result"]["tools"]} == set(VERBS)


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
            return await client.call_tool("status", {"project": "nho:p"})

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
                        await client.call_tool("status", {"project": "nho:p"})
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
