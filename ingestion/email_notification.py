from __future__ import annotations

import os
import smtplib
import ssl
from datetime import datetime, timezone
from email.message import EmailMessage


def build_message(status: str) -> EmailMessage:
    repository = os.getenv("GITHUB_REPOSITORY", "repository")
    workflow = os.getenv("GITHUB_WORKFLOW", "GitHub Actions")
    run_id = os.getenv("GITHUB_RUN_ID", "")
    server_url = os.getenv("GITHUB_SERVER_URL", "https://github.com")
    run_url = f"{server_url}/{repository}/actions/runs/{run_id}" if run_id else ""

    message = EmailMessage()
    message["From"] = os.getenv("SMTP_FROM") or os.environ["SMTP_USERNAME"]
    message["To"] = os.environ["SMTP_TO"]
    message["Subject"] = f"{workflow}: {status}"
    message.set_content(
        "\n".join(
            [
                f"Workflow: {workflow}",
                f"Workflow status: {status}",
                f"Tests: {os.getenv('TEST_OUTCOME', 'not_run')}",
                f"Docker image publish: {os.getenv('PUBLISH_OUTCOME', 'not_run')}",
                f"Repository: {repository}",
                f"Branch: {os.getenv('GITHUB_REF_NAME', 'unknown')}",
                f"Commit: {os.getenv('GITHUB_SHA', 'unknown')}",
                f"Run: {run_url or 'unavailable'}",
                f"Completed at (UTC): {datetime.now(timezone.utc).isoformat()}",
            ]
        )
    )
    return message


def main() -> None:
    required = ("SMTP_HOST", "SMTP_USERNAME", "SMTP_PASSWORD", "SMTP_TO")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            "Missing GitHub Actions mail configuration: " + ", ".join(missing)
        )

    host = os.environ["SMTP_HOST"]
    port = int(os.getenv("SMTP_PORT", "587"))
    username = os.environ["SMTP_USERNAME"]
    password = os.environ["SMTP_PASSWORD"]
    status = os.getenv("JOB_STATUS", "unknown")
    message = build_message(status)
    tls_context = ssl.create_default_context()

    if port == 465:
        with smtplib.SMTP_SSL(
            host, port, context=tls_context, timeout=30
        ) as server:
            server.login(username, password)
            server.send_message(message)
    else:
        with smtplib.SMTP(host, port, timeout=30) as server:
            server.ehlo()
            server.starttls(context=tls_context)
            server.ehlo()
            server.login(username, password)
            server.send_message(message)

    print("GitHub Actions notification email sent.", flush=True)


if __name__ == "__main__":
    main()
