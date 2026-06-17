"""Drift alerting and retraining workflow trigger."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import boto3
import requests
from apscheduler.schedulers.blocking import BlockingScheduler
from loguru import logger

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from monitoring.drift_check import run_drift_check


def send_slack_alert(summary: dict[str, Any]) -> None:
    """Send a drift alert to Slack when SLACK_WEBHOOK_URL is configured."""
    webhook = os.getenv("SLACK_WEBHOOK_URL")
    if not webhook:
        logger.warning("SLACK_WEBHOOK_URL is not set; skipping Slack alert")
        return
    message = {
        "text": (
            "Churn model monitoring alert\n"
            f"Drift detected: {summary['drift_detected']}\n"
            f"Model quality drop: {summary['model_quality_drop']}\n"
            f"Drifted features: {', '.join(summary['drifted_features']) or 'none'}"
        )
    }
    response = requests.post(webhook, json=message, timeout=15)
    response.raise_for_status()
    logger.info("Sent Slack alert")


def trigger_retraining_workflow() -> None:
    """Trigger GitHub Actions retraining workflow via repository_dispatch."""
    token = os.getenv("GITHUB_TOKEN")
    repository = os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        logger.warning("GITHUB_TOKEN or GITHUB_REPOSITORY missing; skipping workflow trigger")
        return
    url = f"https://api.github.com/repos/{repository}/dispatches"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    payload = {"event_type": "drift_detected", "client_payload": {"source": "monitoring/alert.py"}}
    response = requests.post(url, headers=headers, json=payload, timeout=15)
    response.raise_for_status()
    logger.info("Triggered GitHub retraining workflow")


def log_cloudwatch_alert(summary: dict[str, Any]) -> None:
    """Log a monitoring event to CloudWatch Logs."""
    region = os.getenv("AWS_DEFAULT_REGION", "ap-south-1")
    log_group = os.getenv("CLOUDWATCH_LOG_GROUP", "/mlops-churn/monitoring")
    log_stream = "drift-alerts"
    logs = boto3.client("logs", region_name=region)
    try:
        logs.create_log_group(logGroupName=log_group)
    except logs.exceptions.ResourceAlreadyExistsException:
        pass
    try:
        logs.create_log_stream(logGroupName=log_group, logStreamName=log_stream)
    except logs.exceptions.ResourceAlreadyExistsException:
        pass
    streams = logs.describe_log_streams(logGroupName=log_group, logStreamNamePrefix=log_stream)["logStreams"]
    kwargs: dict[str, Any] = {}
    if streams and "uploadSequenceToken" in streams[0]:
        kwargs["sequenceToken"] = streams[0]["uploadSequenceToken"]
    logs.put_log_events(
        logGroupName=log_group,
        logStreamName=log_stream,
        logEvents=[{"timestamp": __import__("time").time_ns() // 1_000_000, "message": str(summary)}],
        **kwargs,
    )
    logger.info("Logged drift alert to CloudWatch")


def check_and_alert() -> dict[str, Any]:
    """Run drift detection and alert/retrain when drift or quality drop is detected."""
    summary = run_drift_check()
    if summary["drift_detected"] or summary["model_quality_drop"]:
        send_slack_alert(summary)
        trigger_retraining_workflow()
        log_cloudwatch_alert(summary)
    else:
        logger.info("No drift alert needed")
    return summary


def schedule_daily() -> None:
    """Run drift checks every 24 hours using APScheduler."""
    scheduler = BlockingScheduler(timezone="Asia/Kolkata")
    scheduler.add_job(check_and_alert, "interval", hours=24, next_run_time=__import__("datetime").datetime.now())
    logger.info("Starting daily drift monitor")
    scheduler.start()


if __name__ == "__main__":
    schedule_daily()
