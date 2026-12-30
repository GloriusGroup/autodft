"""Submit SMILES to AutoDFT directly from Python, through ``autodft.service.submit``.

No CLI, no HTTP: the same verb ``POST /api/submit`` and ``autodft submit``
call, so every option of the dashboard form is a keyword here (the fields of
``autodft.schemas.Submission``), with the same checks: categories, conflicts
with molecules already in the project, headers, Advanced settings, ORCA version.

Projects belong to accounts: they are stored as ``owner/project``. There
is no request here and so no API key to identify the caller, which is why
``USER`` below says whose namespace the work lands in — exactly what
``autodft submit --user`` does.

Run it as a script, on the controller host, with ``AUTODFT_CONFIG`` naming
the config you pass the CLI as ``--config`` (there is no default)::

    AUTODFT_CONFIG=config/local.toml python examples/01_submit_via_python.py

or import the helpers into your own code, with ``examples/`` on ``sys.path``
(the file name starts with a digit, so a plain ``import`` cannot name it)
and ``AUTODFT_CONFIG`` set the same way::

    import importlib
    example = importlib.import_module("01_submit_via_python")
    example.submit("CCO", project="alcohols")

Like the CLI, it refuses to open the database when ``controller.lock`` names
another host.
"""

from __future__ import annotations

from functools import cache

from _database import open_database

from autodft import service
from autodft.api.identity import Identity, local_admin
from autodft.config import Settings
from autodft.qm.orca.defaults import GFN2_HEADER_CONFSEARCH
from autodft.schemas import Submission


# ---------------------------------------------------------------------------
# Configuration — edit these for your environment.
# ---------------------------------------------------------------------------

# The account these submissions are made as. Its projects are stored as
# ``<USER>/<project>``, and only that account (plus admin) sees them.
USER = "admin"


@cache
def settings() -> Settings:
    """config/reaction.toml with its database opened (tables and the admin account created if missing)."""
    return open_database(create=True)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def submit(smiles: str, project: str, *, user: str = USER, dry_run: bool = False, **options) -> dict:
    """Queue one molecule in *user*'s *project* (bare name); *options* are Submission fields.

    Returns the verb's result (``queued[0]["queue_id"]`` is the new queue entry). A refused SMILES or option
    raises ``autodft.refusals.Refused`` with ``detail``, ``code`` and, for the SMILES, ``extra["validation"]``.
    """
    settings()
    # As on the controller's shell: the operator may set priority and header text.
    caller = Identity(username=user, is_admin=True)
    return service.submit(caller, Submission(smiles=smiles, project=project, **options), dry_run=dry_run)


def header_by_description(kind: str, contains: str) -> dict | None:
    """A stored header of *kind* whose description contains *contains* (case-insensitive)."""
    settings()
    headers = service.search(local_admin(), "headers", type=kind, limit=None)["items"]
    return next((h for h in headers if contains.lower() in (h["description"] or "").lower()), None)


# ---------------------------------------------------------------------------
# Examples — run when this file is executed directly.
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # 1) Minimal: S0 only, defaults everywhere. "alcohols" is bare here
    #    and lands as "<USER>/alcohols" — that is the name the dashboard,
    #    the extractor and the export directory all use.
    out = submit("CCO", project="alcohols")
    print(f"#{out['queued'][0]['queue_id']}  CCO  (defaults, project={out['project']})")

    # 2) T1 / ox / red, per-state conformer caps, vertical excitations off,
    #    non-default priority, GFN2-xTB conformer-search header, UV/Vis.
    out = submit(
        "c1ccc(O)cc1",
        project="phenols",
        priority=20,
        request_t1=True,
        request_ox=True,
        request_red=True,
        request_singlepoint_vertical_excitations=False,
        max_conformers_S0=5,
        max_conformers_T1=3,
        max_conformers_ox=2,
        max_conformers_red=2,
        header_confsearch=GFN2_HEADER_CONFSEARCH,
        request_spec_uvvis=True,
    )
    print(f"#{out['queued'][0]['queue_id']}  c1ccc(O)cc1  (T1/ox/red, per-state confs, GFN2-xTB, UV/Vis)")

    # 3) Skip-confsearch path — RDKit's geometry feeds optimization directly.
    out = submit("CC", project="quick", priority=5, skip_confsearch=True)
    print(f"#{out['queued'][0]['queue_id']}  CC   (skip_confsearch)")

    # 4) Stored headers picked by description. They are method only, so the
    #    Advanced settings come from the config defaults.
    tzvp_opt = header_by_description("optimization", "TZVP")
    qzvpd_sp = header_by_description("singlepoint", "QZVPD")
    if tzvp_opt and qzvpd_sp:
        out = submit("CCN", project="amines", request_t1=True,
                     header_optimization_id=tzvp_opt["id"], header_singlepoint_id=qzvpd_sp["id"])
        print(f"#{out['queued'][0]['queue_id']}  CCN  (opt header #{tzvp_opt['id']} + sp header #{qzvpd_sp['id']})")

    # 5) Pre-flight: a dry run checks a batch as the queue would, writing nothing
    #    (``validation`` is keyed by SMILES, so a repeated line has one entry).
    checked = service.submit(Identity(username=USER, is_admin=True), Submission(
        smiles_list=["c1ccccc1", "[Fe+2]", "not a smiles"], project="preflight"), dry_run=True)
    for smi, check in checked["validation"].items():
        refusal = next((r["detail"] for r in checked["rejected"] if r["smiles"] == smi), None)
        print(f"{'BAD ' if refusal else 'OK  '} {smi!r:<25}  {refusal or check['canonical']}")
