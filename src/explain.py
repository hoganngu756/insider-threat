import anthropic
import os
import time

import pandas as pd

from src.risk_genai import Risk_genAI as risk_ai



def build_investigations(incidents, use_llm=True):
    """
    Generate one investigation report per incident.

    Reuses previous successful Groq reports when the incident
    summary and evidence have not changed.
    """

    if incidents is None or incidents.empty:
        return pd.DataFrame(columns=risk_ai.REPORT_COLUMNS)

    # Use the same persistent output folder as Risk_genAI.main().
    folder = risk_ai.PROJECT_FOLDER / risk_ai.OUTPUT_FOLDER
    folder.mkdir(parents=True, exist_ok=True)

    # Load previous successful Groq reports.
    previous = risk_ai.existing_groq_reports(folder)

    client = None

    if use_llm:
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv(risk_ai.PROJECT_FOLDER.parents[1] / ".env")

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("Missing GROQ_API_KEY.")

        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=45.0,
        )

    reports = []
    new_requests = 0
    last_request_time = None
    quota_reached = False

    # Process highest-risk incidents first.
    priority_incidents = incidents.sort_values(
        ["risk_score", "timestamp"],
        ascending=[False, True],
    ).reset_index(drop=True)

    for i, row in priority_incidents.iterrows():

        incident_id = str(row["incident_id"])
        facts = risk_ai.report_basics(row)

        old = previous.get(incident_id)

        # 1. Reuse an existing Groq report if its evidence
        # and summary are unchanged.
        if (
            old
            and old.get("method") == "groq"
            and old["summary"] == facts["summary"]
            and old["evidence"] == facts["evidence"]
        ):
            report = {
                key: old[key]
                for key in risk_ai.REPORT_COLUMNS
                if key != "incident_id"
            }

        # 2. Otherwise, generate a new report if allowed.
        else:
            can_call_groq = (
                client is not None
                and not quota_reached
                and (
                    risk_ai.MAX_REAL_AI_REPORTS is None
                    or new_requests < risk_ai.MAX_REAL_AI_REPORTS
                )
            )

            if can_call_groq:

                if last_request_time is not None:
                    elapsed = time.monotonic() - last_request_time

                    pause = max(
                        0,
                        risk_ai.AI_REQUEST_DELAY_SECONDS - elapsed,
                    )

                    if pause > 0:
                        time.sleep(pause)

                new_requests += 1
                last_request_time = time.monotonic()

                try:
                    report = risk_ai.groq_with_retry(row, client)

                except Exception as error:
                    print(
                        f"WARNING: Groq failed for {incident_id}: {error}",
                        flush=True,
                    )

                    report = risk_ai.template_report(row)
                    report["method"] = "template_fallback"

                    if getattr(error, "status_code", None) == 429:
                        quota_reached = True

            # 3. Use a template if the limit is reached,
            # Groq is unavailable, or offline mode is enabled.
            else:
                report = risk_ai.template_report(row)

                if client is not None:
                    report["method"] = (
                        "template_rate_limit"
                        if quota_reached
                        else "template_limit"
                    )

        reports.append({
            "incident_id": incident_id,
            **report,
        })

        # Save progress after every report.
        risk_ai.save_reports(reports, folder)

        if (i + 1) % 25 == 0 or i + 1 == len(priority_incidents):
            print(
                f"[{i + 1}/{len(priority_incidents)}] "
                f"{incident_id}: {report['method']}",
                flush=True,
            )

    return pd.DataFrame(
        reports,
        columns=risk_ai.REPORT_COLUMNS,
    )
