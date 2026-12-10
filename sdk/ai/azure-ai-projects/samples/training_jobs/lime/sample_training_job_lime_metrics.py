# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------

"""
DESCRIPTION:
    Prototype of the Lime integration for Foundry training jobs. Given an AIProjectClient, this sample
    submits a training job whose code (workload/train_with_lime.py) sends its training metrics to Lime,
    the project's experiment tracking store, with the job name as the Lime run ID. It then waits for the
    job and reads the metrics back from Lime by job name.

    Inside the job, the token for Lime comes from the job's user-assigned identity. That identity needs a
    role with Microsoft.CognitiveServices/accounts/projects/write on the project, such as Contributor, and
    the project must be onboarded to Lime. The private-preview training image has Python 3.10, so the job
    installs opentelemetry-proto when it starts and sends OTLP requests directly. On a Python 3.11 image
    with foundry-lime-sdk installed, the same training code uses the Lime SDK instead.

    Training jobs have no code upload helper yet. By default (--code inline) the sample passes
    train_with_lime.py to the job compressed in an environment variable. --code dataset uploads it as a
    file dataset and mounts it as a job input instead.

USAGE:
    python sample_training_job_lime_metrics.py submit [--code inline|dataset] [--dry-run]
    python sample_training_job_lime_metrics.py wait
    python sample_training_job_lime_metrics.py read
    python sample_training_job_lime_metrics.py all [--code inline|dataset]

    Before running the sample:

    pip install azure-ai-projects azure-identity
    pip install --pre --index-url https://pkgs.dev.azure.com/msdata/Vienna/_packaging/foundry/pypi/simple/ "foundry-lime-sdk[otel]"

    Only the read action uses the Lime SDK, which needs Python 3.11 or later.

    Set these environment variables with your own values. The private-preview settings.ps1 sets the first five.
    1) FOUNDRY_PROJECT_ENDPOINT - Required. The Foundry project endpoint.
    2) TRAINING_COMPUTE_ID - Required. The compute resource ID.
    3) TRAINING_INSTANCE_TYPE - Required. The instance type, for example Singularity.D2_v3-n1.
    4) TRAINING_IMAGE_REFERENCE - Required. A Python training image, pinned by digest.
    5) TRAINING_USER_ASSIGNED_IDENTITY_ID - Required. The job's user-assigned identity.
    6) TRAINING_JOB_NAME - Required. The job name and Lime run ID. Use a new name for every submission.
"""

import argparse
import base64
import collections
import datetime
import json
import os
import time
import zlib
from pathlib import Path
from urllib.request import urlopen

from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import CommandJob, TrainingJob, TrainingJobInput, TrainingJobResourceConfiguration

WORKLOAD = Path(__file__).resolve().parent / "workload" / "train_with_lime.py"
TRAINING_ARGS = "--steps 60 --eval-every 10 --strict"
INSTALL = 'python -m pip install --quiet --disable-pip-version-check "opentelemetry-proto>=1.27"'
UNPACK = (
    "python -c \"import base64,os,zlib;open('train_with_lime.py','wb')"
    ".write(zlib.decompress(base64.b64decode(os.environ['LIME_WORKLOAD_CODE'])))\""
)
TERMINAL = ("Completed", "Failed", "Canceled")


def state_text(status):
    # Known states are enum members; a state this SDK doesn't list yet arrives as a plain string.
    return getattr(status, "value", status)


def build_job(project_client, name, code, dry_run):
    environment_variables = {
        "FOUNDRY_PROJECT_ENDPOINT": os.environ["FOUNDRY_PROJECT_ENDPOINT"],
        "TRAINING_JOB_NAME": name,
    }
    inputs = None
    if code == "inline":
        packed = base64.b64encode(zlib.compress(WORKLOAD.read_bytes(), 9)).decode()
        environment_variables["LIME_WORKLOAD_CODE"] = packed
        command = f"{INSTALL} && {UNPACK} && python train_with_lime.py {TRAINING_ARGS}"
    else:
        dataset_id = "<dataset ID after upload>"
        if not dry_run:
            dataset_id = project_client.datasets.upload_file(
                name="lime-training-workload", version=name, file_path=str(WORKLOAD)
            ).id
        inputs = {"workload": TrainingJobInput(type="uri_file", path=dataset_id, mode="ReadOnlyMount")}
        command = f"{INSTALL} && python '${{{{inputs.workload}}}}' {TRAINING_ARGS}"
    return TrainingJob(
        properties=CommandJob(
            command=command,
            environment_image_reference=os.environ["TRAINING_IMAGE_REFERENCE"],
            compute=os.environ["TRAINING_COMPUTE_ID"],
            resources=TrainingJobResourceConfiguration(instance_type=os.environ["TRAINING_INSTANCE_TYPE"]),
            user_assigned_identity_id=os.environ["TRAINING_USER_ASSIGNED_IDENTITY_ID"],
            experiment_name="lime-metrics-prototype",
            tags={"purpose": "lime-metrics-prototype"},
            inputs=inputs,
            environment_variables=environment_variables,
        )
    )


def submit(project_client, name, code, dry_run):
    job = build_job(project_client, name, code, dry_run)
    if dry_run:
        body = job.as_dict()
        variables = body["properties"]["environmentVariables"]
        if "LIME_WORKLOAD_CODE" in variables:
            variables["LIME_WORKLOAD_CODE"] = f"<{len(variables['LIME_WORKLOAD_CODE'])} characters>"
        print(json.dumps(body, indent=2))
        return
    jobs = project_client.beta.training_jobs
    jobs.create_or_update(name=name, training_job=job)
    created = jobs.get(name=name).properties
    print(f"Submitted {name}: {state_text(created.status)}")
    studio = (created.services or {}).get("Studio")
    if studio is not None and studio.endpoint:
        print(f"Studio: {studio.endpoint}")


def wait(project_client, name, timeout_minutes=45):
    jobs = project_client.beta.training_jobs
    last, started = None, time.time()
    while True:
        job = jobs.get(name=name).properties
        status = state_text(job.status)
        if status != last:
            print(f"{datetime.datetime.now():%H:%M:%S} {status}", flush=True)
            last = status
        if status in TERMINAL:
            break
        if time.time() - started > timeout_minutes * 60:
            raise SystemExit(f"Stopped waiting after {timeout_minutes} minutes; the job is {status}.")
        time.sleep(20)
    if status != "Completed" and job.error and job.error.message:
        print(f"Error: {job.error.message}")
    logs = [a for a in jobs.list_artifacts(name=name, path="user_logs") if a.path == "user_logs/std_log.txt"]
    if logs:
        uri = jobs.get_artifact_content_information(name=name, path=logs[0].path).content_uri
        with urlopen(uri, timeout=60) as response:
            lines = response.read().decode("utf-8", "replace").splitlines()
        print("--- end of user_logs/std_log.txt")
        print("\n".join(lines[-12:]))
    return status


def attribute(point, key):
    """Return a typed attribute value from a Lime metric point."""
    value = (point.get("attributes") or {}).get(key) or {}
    return {
        "string": value.get("valueString"),
        "int64": value.get("valueLong"),
        "double": value.get("valueDouble"),
        "bool": value.get("valueBool"),
    }.get(value.get("valueType"))


def read(name, attempts):
    try:
        import foundry_lime as lime  # pylint: disable=import-error
    except ImportError as error:
        raise SystemExit("The read action needs foundry-lime-sdk[otel] and Python 3.11 or later; see USAGE.") from error
    points = []
    with (
        DefaultAzureCredential(process_timeout=60) as credential,
        lime.Client.from_foundry_project_endpoint(
            os.environ["FOUNDRY_PROJECT_ENDPOINT"], token_credential=credential
        ) as client,
    ):
        for attempt in range(attempts):
            cursor = None
            while True:
                page = client.for_run(name).metric_points(cursor=cursor)
                points.extend(page.items)
                cursor = page.next_cursor
                if not cursor:
                    break
            if points or attempt == attempts - 1:
                break
            print("No metrics yet; Lime reads can lag behind writes. Trying again in 30 seconds.", flush=True)
            time.sleep(30)
    if not points:
        print(f"Lime has no metrics for run {name}.")
        return
    series = collections.defaultdict(list)
    for point in points:
        value = point.get("value") if point.get("value") is not None else point.get("valueLong")
        series[point["metricName"]].append((attribute(point, "training.step"), value))
    print(f"Lime run {name}: {len(points)} metric points")
    print(f"  {'metric':<22}{'points':>7}  {'steps':<10}{'last value':>12}")
    for metric_name, values in sorted(series.items()):
        values.sort(key=lambda pair: (pair[0] is None, pair[0]))
        steps = [step for step, _ in values if step is not None]
        span = f"{min(steps)}-{max(steps)}" if steps else "-"
        last = values[-1][1]
        shown = f"{last:>12.4f}" if isinstance(last, (int, float)) else f"{str(last):>12}"
        print(f"  {metric_name:<22}{len(values):>7}  {span:<10}{shown}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("submit", "wait", "read", "all"))
    parser.add_argument("--code", choices=("inline", "dataset"), default="inline")
    parser.add_argument("--dry-run", action="store_true", help="print the job instead of submitting it")
    args = parser.parse_args()
    name = os.environ["TRAINING_JOB_NAME"]

    status = None
    if args.action != "read":
        with (
            DefaultAzureCredential(process_timeout=60) as credential,
            AIProjectClient(endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential) as project_client,
        ):
            if args.action in ("submit", "all"):
                submit(project_client, name, args.code, args.dry_run)
                if args.dry_run:
                    return
            if args.action in ("wait", "all"):
                status = wait(project_client, name)
    if args.action == "read":
        read(name, attempts=1)
    elif args.action == "all" and status == "Completed":
        read(name, attempts=10)


if __name__ == "__main__":
    main()
