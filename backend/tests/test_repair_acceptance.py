from pathlib import Path

from experiments.run_repair_acceptance import run


def test_paired_repairs_improve_faults_without_harming_controls(tmp_path):
    workspace = Path(__file__).resolve().parents[2]
    report = run(tmp_path / "acceptance", workspace)
    summaries = report["summary"]
    assert summaries["deterministic"]["faults_valid"] > summaries["off"]["faults_valid"]
    assert summaries["deterministic"]["faults_valid"] == 20
    assert summaries["hybrid"]["faults_valid"] == 20
    for row in report["cases"]:
        assert not row["control_harmed"]
        assert row["llm_calls"] == 0
        if row["mode"] != "off":
            assert row["exact_fact_f1"] == 1
            assert row["export"]["constraints_satisfied"] == 24
    for case_id in {r["case_id"] for r in report["cases"]}:
        signatures = {
            r["input_signature"] for r in report["cases"] if r["case_id"] == case_id
        }
        assert len(signatures) == 1
