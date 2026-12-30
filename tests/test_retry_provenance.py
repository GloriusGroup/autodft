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

def _failure(checks, attempt=2, path="") -> FailureInfo:
    return FailureInfo(fail_reason=str(checks), previous_job_path=str(path), attempt=attempt)


CASES = [
    ("singlepoint", SP, ["Termination"], 2, ["IncreaseResources"]),
    ("singlepoint", SP, ["SCF Convergence"], 3, ["RecoverSinglepointSCF"]),
    ("singlepoint", SP, ["Termination", "SCF Convergence"], 2, ["IncreaseResources", "RecoverSinglepointSCF"]),
    ("singlepoint", SP, [ELECTRON_COUNT], 2, ["RaiseOverlapThreshold"]),
    ("singlepoint", NBO, [NBO_RESULTS], 2, ["IncreaseNBOMemory"]),
    ("optimization", OPT, ["Optimization Convergence"], 2, ["IncreaseMaxIter"]),
    ("optimization", OPT, ["Imaginary Frequencies"], 2, ["TightenConvergence", "PerturbImaginaryMode"]),
    ("optimization", OPT, ["Some unknown failure"], 2, []),
]


@pytest.mark.parametrize("task_type,inp,checks,attempt,expected", CASES)
def test_recording_changes_no_file(task_type, inp, checks, attempt, expected, tmp_path):
    from tests.test_imag_freq_tolerance import MODE, freq_block

    # The failed attempt's files, which the displacement reads.
    (tmp_path / "output.out").write_text(freq_block(-150.0, MODE))
    (tmp_path / "input.xyz").write_text("2\n\nC 0.0 0.0 0.0\nH 1.1 0.0 0.0\n")
    failure = _failure(checks, attempt, tmp_path)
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


def test_a_pathological_diff_is_fast_and_the_record_is_capped():
    import time

    from autodft.qm.orca.retry import _changed_lines

    ends = "end\n" * 3000
    start = time.perf_counter()
    _changed_lines("! B3LYP\n" + ends + XYZ, "! PBE0\n" + ends + "%scf\nend\n" + XYZ)
    assert time.perf_counter() - start < 0.5
    every_7th = "".join(f"x{i}\n" for i in range(2000))
    edited = "".join(f"y{i}\n" if i % 7 == 0 else f"x{i}\n" for i in range(2000))
    long = "!" + "A" * 5000 + "\n"

    class Edit:
        def __init__(self, before, after):
            self.before, self.after = before, after

        def applies(self, failure, task_type):
            return True

        def modify(self, inp, sub, failure):
            return inp.replace(self.before, self.after), sub

    for before, after in ((every_7th, edited), ("! B3LYP\n", long)):
        actions: list[dict] = []
        apply_retry_strategies("singlepoint", _failure(["x"]), before + XYZ, SUBMIT, [Edit(before, after)],
                               actions=actions)
        [record] = actions
        assert 0 < len(record["changes"]) <= 20 and all(len(c) <= 200 for c in record["changes"])
    assert record["changes"][0].endswith("…")


def test_a_failing_record_leaves_the_retry_alone(monkeypatch):
    from autodft.qm.orca import retry

    def broken(*args):
        raise RuntimeError("boom")

    expected = apply_retry_strategies("singlepoint", _failure(["SCF Convergence"]), SP, SUBMIT, build_strategies())
    monkeypatch.setattr(retry, "_changed_lines", broken)
    actions: list[dict] = []
    assert apply_retry_strategies("singlepoint", _failure(["SCF Convergence"]), SP, SUBMIT, build_strategies(),
                                  actions=actions) == expected
    assert actions == [{"strategy": "RecoverSinglepointSCF", "changes": []}]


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
