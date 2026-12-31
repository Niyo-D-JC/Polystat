"""Example Python recipe for DSS. Replace the illustrative dataset names and folder IDs."""
import polystat as ps


def run_recipe():
    """Read declared Flow inputs and write two dedicated datasets and an offline HTML report."""
    audit = ps.ModelAudit(
        parameter="pd", observed="default", predicted="score", features=["usage","overdue","coverage"],
        period="year", segment="segment", id_col="id", decision_col="decision", maturity_col="mature",
        expected_periods=[2021,2022,2023],
        rules=[ps.BacktestRule("auc","min",.70,.60,min_n=100,min_events=10,source="Exemple"),
               ps.BacktestRule("brier","max",.10,.13,min_n=100,source="Exemple")],
    )
    return ps.audit_dataiku(
        audit, development="audit_dev",validation="audit_validation",population="audit_population",
        exercises="audit_exercises", evidence_folder="INPUT_FOLDER_ID",
        paths=["audit_model.py"], as_of="2024-12-31",
        findings_output="audit_findings",backtests_output="audit_backtests",
        report_folder="OUTPUT_FOLDER_ID",report_path="audit.html",
    )


if __name__=="__main__":
    run_recipe()
