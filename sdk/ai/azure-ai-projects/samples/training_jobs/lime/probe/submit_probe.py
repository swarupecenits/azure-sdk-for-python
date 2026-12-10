# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------

"""
DESCRIPTION:
    Submits probe.py as a Foundry training job, waits for it, and saves the job's output to
    {job name}-std_log.txt in the current folder. probe.py reports what a job sees that matters for
    sending telemetry to Lime. Training jobs have no code upload helper yet, so the probe code is passed
    compressed in an environment variable.

USAGE:
    python submit_probe.py

    Before running the sample:

    pip install azure-ai-projects azure-identity

    Set these environment variables with your own values. The private-preview settings.ps1 sets the first five.
    1) FOUNDRY_PROJECT_ENDPOINT - Required. The Foundry project endpoint.
    2) TRAINING_COMPUTE_ID - Required. The compute resource ID.
    3) TRAINING_INSTANCE_TYPE - Required. The instance type, for example Singularity.D2_v3-n1.
    4) TRAINING_IMAGE_REFERENCE - Required. A Python training image, pinned by digest.
    5) TRAINING_USER_ASSIGNED_IDENTITY_ID - Required. The job's user-assigned identity.
    6) TRAINING_JOB_NAME - Required. A new job name for every submission.
"""

import base64
import datetime
import os
import time
import zlib
from pathlib import Path
from urllib.request import urlopen

from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import CommandJob, TrainingJob, TrainingJobResourceConfiguration

name = os.environ["TRAINING_JOB_NAME"]
packed = base64.b64encode(zlib.compress((Path(__file__).resolve().parent / "probe.py").read_bytes(), 9)).decode()
command = (
    "python -c \"import base64,os,zlib;"
    "exec(zlib.decompress(base64.b64decode(os.environ['PROBE_CODE'])).decode())\""
)
job = TrainingJob(
    properties=CommandJob(
        command=command,
        environment_image_reference=os.environ["TRAINING_IMAGE_REFERENCE"],
        compute=os.environ["TRAINING_COMPUTE_ID"],
        resources=TrainingJobResourceConfiguration(instance_type=os.environ["TRAINING_INSTANCE_TYPE"]),
        user_assigned_identity_id=os.environ["TRAINING_USER_ASSIGNED_IDENTITY_ID"],
        experiment_name="lime-integration-probe",
        tags={"purpose": "lime-integration-probe"},
        environment_variables={
            "PROBE_CODE": packed,
            "PROBE_PROJECT_ENDPOINT": os.environ["FOUNDRY_PROJECT_ENDPOINT"],
            "PROBE_JOB_NAME": name,
        },
    )
)

with (
    DefaultAzureCredential(process_timeout=60) as credential,
    AIProjectClient(endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential) as project_client,
):
    jobs = project_client.beta.training_jobs
    jobs.create_or_update(name=name, training_job=job)
    print(f"Submitted {name} with {len(packed)} characters of packed probe code", flush=True)

    last, started = None, time.time()
    while True:
        current = jobs.get(name=name).properties
        status = getattr(current.status, "value", current.status)
        if status != last:
            print(f"{datetime.datetime.now():%H:%M:%S} +{int(time.time() - started)}s {status}", flush=True)
            last = status
        if status in ("Completed", "Failed", "Canceled"):
            break
        if time.time() - started > 40 * 60:
            raise SystemExit("Stopped waiting after 40 minutes.")
        time.sleep(20)
    if status != "Completed" and current.error and current.error.message:
        print("Error:", current.error.message)

    logs = [a for a in jobs.list_artifacts(name=name, path="user_logs") if a.path == "user_logs/std_log.txt"]
    if not logs:
        raise SystemExit("The job has no user_logs/std_log.txt.")
    uri = jobs.get_artifact_content_information(name=name, path=logs[0].path).content_uri
    with urlopen(uri, timeout=60) as response:
        text = response.read().decode("utf-8", "replace")
    saved = Path.cwd() / f"{name}-std_log.txt"
    saved.write_text(text, encoding="utf-8")
    print(f"--- user_logs/std_log.txt (saved as {saved})")
    print(text)
