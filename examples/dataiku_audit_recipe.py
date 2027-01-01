"""Example Python recipe for DSS. Replace the illustrative dataset names and folder IDs."""
import polystat as ps


def run_recipe():
    """Evaluate the illustrative score within a configured Dataiku Flow.

    Returns
    -------
    AuditResult
        Review of the named DSS datasets and explicit evidence files. The active recipe also writes
        the configured findings, backtests and HTML report.
    """
    audit = ps.ModelAudit(
        parameter="pd", observed="default", predicted="score", features=["usage","overdue","coverage"],
        period="year", segment="segment", id_col="id", decision_col="decision", maturity_col="mature",
        expected_periods=[2021,2022,2023],
        rules=[ps.BacktestRule("auc","min",.70,.60,min_n=100,min_events=10,source="Exemple"),
               ps.BacktestRule("brier","max",.10,.13,min_n=100,source="Exemple")],
    )
    # Variante en lecture seule. Déclarer le dossier dans le Flow et adapter les chemins DSS.
    # Les exercices sont déclarés dans le notebook, sans dataset exercises supplémentaire.
    # plan = ps.audit_dataiku(audit, development="audit_dev", validation="audit_validation",
    #                         population="audit_population", evidence_folder="INPUT_FOLDER_ID",
    #                         paths=["audit_model.py", "audit_exercises.ipynb"],
    #                         as_of="2024-12-31", lazy=True)
    # return plan.collect()
    return ps.audit_dataiku(
        audit, development="audit_dev",validation="audit_validation",population="audit_population",
        exercises="audit_exercises", evidence_folder="INPUT_FOLDER_ID",
        paths=["audit_model.py"], as_of="2024-12-31",
        findings_output="audit_findings",backtests_output="audit_backtests",
        report_folder="OUTPUT_FOLDER_ID",report_path="audit.html",
    )


if __name__=="__main__":
    run_recipe()
