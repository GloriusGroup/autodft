"""Retry provenance: computation_jobs.retry_actions and what apply_retry_strategies records."""

from __future__ import annotations

import json

import pytest
from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

import autodft.models  # noqa: F401 - registers every table
from autodft.db import _migrate_sqlite_schema
from autodft.models import ComputationJob
from autodft.qm.orca.parser import ELECTRON_COUNT, NBO_RESULTS
from autodft.qm.orca.retry import FailureInfo, apply_retry_strategies, build_strategies

XYZ = "*xyzfile 0 1 input.xyz\n"
SUBMIT = "#SBATCH --ntasks-per-node=8\n#SBATCH --mem=16400\n#SBATCH --time=1-00:00:00\n"
SP = "! B3LYP def2-SVP TightSCF\n%maxcore 2000\n%pal nprocs 8 end\n" + XYZ
NBO = "! B3LYP NBO\n%nbo\n  NBOKEYLIST = \"$NBO MEMORY=1mb BNDIDX $END\"\nend\n" + XYZ
OPT = "! B3LYP def2-SVP Opt Freq\n%pal nprocs 8 end\n%geom Convergence Normal end\n" + XYZ


# -- recording ----------------------------------------------------------------------

def _failure(checks, attempt=2) -> FailureInfo:
    return FailureInfo(fail_reason=str(checks), previous_job_path="", attempt=attempt)


CASES = [
    ("singlepoint", SP, ["Termination"], 2, ["IncreaseResources"]),
    ("singlepoint", SP, ["SCF Convergence"], 3, ["RecoverSinglepointSCF"]),
    ("singlepoint", SP, ["Termination", "SCF Convergence"], 2, ["IncreaseResources", "RecoverSinglepointSCF"]),
    ("singlepoint", SP, [ELECTRON_COUNT], 2, ["RaiseOverlapThreshold"]),
    ("singlepoint", NBO, [NBO_RESULTS], 2, ["IncreaseNBOMemory"]),
    ("optimization", OPT, ["Optimization Convergence"], 2, ["IncreaseMaxIter"]),
    ("optimization", OPT, ["Imaginary Frequencies"], 2, ["TightenConvergence"]),
    ("optimization", OPT, ["Some unknown failure"], 2, []),
]


@pytest.mark.parametrize("task_type,inp,checks,attempt,expected", CASES)
def test_recording_changes_no_file(task_type, inp, checks, attempt, expected):
    failure = _failure(checks, attempt)
    actions: list[dict] = []
    recorded = apply_retry_strategies(task_type, failure, inp, SUBMIT, build_strategies(), actions=actions)
    assert recorded == apply_retry_strategies(task_type, failure, inp, SUBMIT, build_strategies())
    assert [a["strategy"] for a in actions] == expected
    assert all(a["changes"] for a in actions)


def test_the_changes_name_the_edited_lines():
    actions: list[dict] = []
    apply_retry_strategies("singlepoint", _failure(["Termination", "SCF Convergence"], 3), SP, SUBMIT,
                           build_strategies(), actions=actions)
    resources, scf = actions
    assert resources["changes"] == [
        "%pal nprocs 8 end → %pal nprocs 24 end",
        "submit.cmd: #SBATCH --ntasks-per-node=8 → #SBATCH --ntasks-per-node=24",
        "submit.cmd: #SBATCH --mem=16400 → #SBATCH --mem=49200",
        "submit.cmd: #SBATCH --time=1-00:00:00 → #SBATCH --time=4-00:00:00",
    ]
    assert scf["changes"] == [
        "! B3LYP def2-SVP TightSCF → ! B3LYP def2-SVP NormalSCF SlowConv",
        "+ %scf", "+ MaxIter 500", "+ Shift Shift 0.3 ErrOff 0.1 end", "+ end",
    ]


def test_a_long_insert_is_summarised():
    from autodft.qm.orca.retry import _changed_lines

    atoms = "".join(f"C 0 0 {i}\n" for i in range(10))
    assert _changed_lines(XYZ, f"*xyz 0 1\n{atoms}*\n") == [
        "- *xyzfile 0 1 input.xyz", "+ *xyz 0 1", "+ … 11 more lines"]


# -- schema ------------------------------------------------------------------------

def test_an_existing_database_gets_the_column(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE computation_jobs DROP COLUMN retry_actions"))
        conn.execute(text("INSERT INTO computation_jobs (task_id, attempt) VALUES (1, 1)"))
    _migrate_sqlite_schema(engine)
    _migrate_sqlite_schema(engine)  # idempotent
    with engine.connect() as conn:
        columns = {row[1] for row in conn.execute(text("PRAGMA table_info(computation_jobs)"))}
    assert "retry_actions" in columns
    with Session(engine) as session:
        job = session.exec(select(ComputationJob)).one()
        assert (job.attempt, job.retry_actions) == (1, None)
        job.retry_actions = json.dumps([{"strategy": "IncreaseResources", "changes": []}])
        session.add(job)
        session.commit()
