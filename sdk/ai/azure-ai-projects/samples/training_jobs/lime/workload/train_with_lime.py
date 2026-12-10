# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------

"""
DESCRIPTION:
    Training code for sample_training_job_lime_metrics.py. It runs inside a Foundry training job,
    trains a tiny linear model, and sends its training metrics to Lime, the project's experiment
    tracking store, with the training job name as the Lime run ID. The metrics can then be read back
    from Lime by job name.

    Metrics can be sent in two ways:
    - "sdk": the Lime SDK (foundry-lime-sdk[otel], Python 3.11 or later), used the same way as the
      fine-tuning recipes use it: a TrainingTelemetryLogger over Client.agent_telemetry().
    - "otlp": OTLP/HTTP protobuf requests built with opentelemetry-proto and requests (Python 3.10 or
      later), one gauge point per value with the routing headers and resource attributes that the
      Lime SDK uses. It doesn't use the OpenTelemetry SDK's gauges, because they re-send every earlier
      step on each export.
    "auto" picks "sdk" when the Lime SDK can run, and "otlp" otherwise.

    Inside a training job, the token comes from the job's user-assigned identity: the runtime sets
    AZURE_CLIENT_ID and MSI_ENDPOINT. Elsewhere, DefaultAzureCredential uses your Azure CLI login, so
    the script also runs locally against any project that's onboarded to Lime.

USAGE:
    python train_with_lime.py --steps 60 --eval-every 10

    Set these environment variables:
    1) FOUNDRY_PROJECT_ENDPOINT - Required unless --emitter none. The project endpoint, in the form
       https://{account}.services.ai.azure.com/api/projects/{project}.
    2) TRAINING_JOB_NAME - Optional. The Lime run ID. Defaults to AZUREML_RUN_ID, which the training
       job runtime sets to the job name.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

TOKEN_SCOPE = "https://ai.azure.com/.default"
SCOPE_NAME = "foundry.training_job"
SERVICE_NAME = "foundry-training-job"
OUTPUTS = Path("outputs")


def lime_routing(project_endpoint: str) -> tuple[str, str, str]:
    """Return Lime's route root, account and project for a project endpoint, as the Lime SDK derives them."""
    parsed = urlsplit(project_endpoint.strip().rstrip("/"))
    path = [unquote(part) for part in parsed.path.split("/") if part]
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or len(path) != 3
        or [part.lower() for part in path[:2]] != ["api", "projects"]
    ):
        raise ValueError(
            "FOUNDRY_PROJECT_ENDPOINT must look like https://{account}.services.ai.azure.com/api/projects/{project}"
        )
    root = f"https://{parsed.netloc}/api/projects/{path[2]}/experiment_tracking"
    return root, parsed.hostname.split(".", 1)[0], path[2]


def make_credential():
    """Use the job's user-assigned identity inside a training job, and DefaultAzureCredential elsewhere."""
    from azure.identity import DefaultAzureCredential, ManagedIdentityCredential

    client_id = os.environ.get("AZURE_CLIENT_ID") or os.environ.get("DEFAULT_IDENTITY_CLIENT_ID")
    if os.environ.get("MSI_ENDPOINT") and client_id:
        return ManagedIdentityCredential(client_id=client_id)
    return DefaultAzureCredential(exclude_managed_identity_credential=True)


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ImportError:
        return False


class _CachedToken:
    """An Entra token for Lime, refreshed five minutes before it expires."""

    def __init__(self, credential) -> None:
        self._credential = credential
        self._token = None
        self._lock = threading.Lock()

    def get(self) -> str:
        with self._lock:
            if self._token is None or self._token.expires_on - 300 < time.time():
                self._token = self._credential.get_token(TOKEN_SCOPE)
            return self._token.token

    def reset(self) -> None:
        with self._lock:
            self._token = None


def _key_values(common_pb2, attributes: dict) -> list:
    values = []
    for key, value in attributes.items():
        if isinstance(value, bool):
            any_value = common_pb2.AnyValue(bool_value=value)
        elif isinstance(value, int):
            any_value = common_pb2.AnyValue(int_value=value)
        elif isinstance(value, float):
            any_value = common_pb2.AnyValue(double_value=value)
        else:
            any_value = common_pb2.AnyValue(string_value=str(value))
        values.append(common_pb2.KeyValue(key=key, value=any_value))
    return values


class OtlpEmitter:
    """OTLP/HTTP protobuf gauge points, one per value, sent the way the Lime SDK sends its own metrics."""

    name = "otlp"

    def __init__(self, project_endpoint: str, run_id: str, credential, flush_seconds: float = 5.0) -> None:
        import requests
        from opentelemetry.proto.collector.metrics.v1 import metrics_service_pb2
        from opentelemetry.proto.common.v1 import common_pb2
        from opentelemetry.proto.metrics.v1 import metrics_pb2
        from opentelemetry.proto.resource.v1 import resource_pb2

        self._pb = (metrics_service_pb2, common_pb2, metrics_pb2)
        root, account, project = lime_routing(project_endpoint)
        self._token = _CachedToken(credential)
        self._session = requests.Session()

        # Lime accepts telemetry only for onboarded projects. The PUT is idempotent, and the Lime SDK makes the
        # same call before it enables hosted telemetry.
        response = self._session.put(
            f"{root}/onboarding",
            json={},
            headers={"Authorization": f"Bearer {self._token.get()}", "Accept": "application/json"},
            timeout=60,
        )
        if not response.ok:
            raise RuntimeError(f"Lime onboarding check failed: HTTP {response.status_code} {response.text[:300]}")
        print(f"Lime onboarding check: HTTP {response.status_code}, status {response.json().get('status')}", flush=True)

        self._url = f"{root}/protocols/otlp/v1/metrics"
        self._headers = {
            "Content-Type": "application/x-protobuf",
            "X-WANDB-USERNAME": account,
            "x-helios-run-id": run_id,
        }
        self._resource = resource_pb2.Resource(
            attributes=_key_values(
                common_pb2,
                {
                    "service.name": SERVICE_NAME,
                    "helios.account_id": account,
                    "helios.project_id": project,
                    "helios.run_id": run_id,
                    "wandb.run.id": run_id,
                },
            )
        )
        self._flush_seconds = flush_seconds
        self._last_flush = time.monotonic()
        self._points: list = []
        self.sent = self.failed = 0

    def log_config(self, config: dict) -> None:
        """This mode sends metrics only; the Lime SDK mode also sends the config as a log record."""

    def log_metrics(self, metrics: dict, step: int, section: str) -> None:
        attributes = {
            "training.step": step,
            "helios.training.step": step,
            "training.section": section,
            "helios.training.section": section,
        }
        now = time.time_ns()
        self._points.extend((name, value, attributes, now) for name, value in metrics.items())
        if time.monotonic() - self._last_flush >= self._flush_seconds:
            self.flush()

    def flush(self) -> None:
        points, self._points = self._points, []
        self._last_flush = time.monotonic()
        if not points:
            return
        metrics_service_pb2, common_pb2, metrics_pb2 = self._pb
        by_name: dict = {}
        for name, value, attributes, time_ns in points:
            point = metrics_pb2.NumberDataPoint(time_unix_nano=time_ns, attributes=_key_values(common_pb2, attributes))
            if isinstance(value, int) and not isinstance(value, bool):
                point.as_int = value
            else:
                point.as_double = float(value)
            by_name.setdefault(name, []).append(point)
        body = metrics_service_pb2.ExportMetricsServiceRequest(
            resource_metrics=[
                metrics_pb2.ResourceMetrics(
                    resource=self._resource,
                    scope_metrics=[
                        metrics_pb2.ScopeMetrics(
                            scope=common_pb2.InstrumentationScope(name=SCOPE_NAME),
                            metrics=[
                                metrics_pb2.Metric(name=name, description=name, gauge=metrics_pb2.Gauge(data_points=dps))
                                for name, dps in by_name.items()
                            ],
                        )
                    ],
                )
            ]
        ).SerializeToString()
        outcome = ""
        for attempt in range(3):
            try:
                response = self._session.post(
                    self._url,
                    data=body,
                    headers={**self._headers, "Authorization": f"Bearer {self._token.get()}"},
                    timeout=30,
                )
            except Exception as error:  # network errors are retried
                outcome = f"{type(error).__name__}: {error}"
            else:
                if response.ok:
                    self.sent += len(points)
                    return
                outcome = f"HTTP {response.status_code} {response.text[:200]}"
                if response.status_code == 401:
                    self._token.reset()
                elif response.status_code not in (408, 429) and response.status_code < 500:
                    break
            time.sleep(2**attempt)
        self.failed += len(points)
        print(f"Lime didn't accept {len(points)} metric point(s): {outcome}", flush=True)

    def close(self) -> tuple[bool, str]:
        self.flush()
        self._session.close()
        return self.failed == 0 and self.sent > 0, f"{self.sent} metric point(s) sent, {self.failed} failed"


class LimeSdkEmitter:
    """The Lime SDK, used the way the fine-tuning recipes use it."""

    name = "sdk"

    def __init__(self, project_endpoint: str, run_id: str, credential) -> None:
        import foundry_lime as lime
        from foundry_lime.integrations import TrainingTelemetryLogger

        fallback_dir = OUTPUTS / "lime_fallback"
        self._stack = contextlib.ExitStack()
        try:
            client = self._stack.enter_context(
                lime.Client.from_foundry_project_endpoint(
                    project_endpoint, token_credential=credential, telemetry_fallback_dir=fallback_dir
                )
            )
            sink = self._stack.enter_context(
                client.agent_telemetry(run_id=run_id, session_id=run_id, agent_name=SERVICE_NAME)
            )
            # Without confirmed onboarding, the SDK writes OTLP files locally instead of sending them.
            self.hosted = type(sink).__name__ != "OtlpFileAgentTelemetry"
            where = "sending to Lime" if self.hosted else f"onboarding not confirmed, writing files under {fallback_dir}"
            print(f"Lime SDK {lime.__version__}: {where}", flush=True)
            self._logger = self._stack.enter_context(
                TrainingTelemetryLogger(
                    sink, scope_name=SCOPE_NAME, step_span_name="training.step", run_span_name="training.run"
                )
            )
        except BaseException:
            self._stack.close()
            raise

    def log_config(self, config: dict) -> None:
        self._logger.log_hparams(config)

    def log_metrics(self, metrics: dict, step: int, section: str) -> None:
        self._logger.log_metrics(metrics, step=step, section=section)

    def close(self) -> tuple[bool, str]:
        # Drains the logger, then delivers and closes the sink, then closes the client.
        self._stack.close()
        stats = self._logger.stats()
        summary = f"{stats.completed} of {stats.submitted} telemetry task(s) completed, {stats.failed} failed"
        if not self.hosted:
            summary += "; written to local files, not sent"
        return self.hosted and stats.failed == 0, summary


def create_emitter(kind: str, project_endpoint: str, run_id: str):
    sdk_ready = sys.version_info >= (3, 11) and has_module("foundry_lime")
    otlp_ready = has_module("opentelemetry.proto.collector.metrics.v1.metrics_service_pb2") and has_module("requests")
    if kind == "auto":
        kind = "sdk" if sdk_ready else "otlp" if otlp_ready else ""
    if kind == "sdk" and sdk_ready:
        return LimeSdkEmitter(project_endpoint, run_id, make_credential())
    if kind == "otlp" and otlp_ready:
        return OtlpEmitter(project_endpoint, run_id, make_credential())
    raise RuntimeError(
        "No usable emitter. Install foundry-lime-sdk[otel] (Python 3.11 or later) for 'sdk', or "
        "opentelemetry-proto and requests for 'otlp'."
    )


def mean_squared_error(rows, weight: float, bias: float) -> float:
    return sum((weight * x + bias - y) ** 2 for x, y in rows) / len(rows)


def train(args, emitter) -> dict:
    """Fit y = 2x + 7 with mini-batch gradient descent and a cosine learning-rate schedule."""
    rng = random.Random(7)
    rows = [(x, 2.0 * x + 7.0 + rng.gauss(0.0, 0.3)) for x in (rng.uniform(-3.0, 3.0) for _ in range(256))]
    train_rows, eval_rows = rows[:224], rows[224:]
    weight = bias = 0.0
    for step in range(1, args.steps + 1):
        batch = rng.sample(train_rows, 32)
        grad_weight = sum(2.0 * (weight * x + bias - y) * x for x, y in batch) / len(batch)
        grad_bias = sum(2.0 * (weight * x + bias - y) for x, y in batch) / len(batch)
        learning_rate = args.learning_rate * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / args.steps))
        weight -= learning_rate * grad_weight
        bias -= learning_rate * grad_bias
        metrics = {
            "train.loss": mean_squared_error(batch, weight, bias),
            "train.learning_rate": learning_rate,
            "train.grad_norm": math.hypot(grad_weight, grad_bias),
        }
        if emitter:
            emitter.log_metrics(metrics, step, "train")
        if step % args.eval_every == 0 or step == args.steps:
            eval_loss = mean_squared_error(eval_rows, weight, bias)
            if emitter:
                emitter.log_metrics({"eval.loss": eval_loss}, step, "eval")
            print(f"step {step}: train.loss={metrics['train.loss']:.4f} eval.loss={eval_loss:.4f}", flush=True)
        if args.step_seconds:
            time.sleep(args.step_seconds)
    return {"weight": weight, "bias": bias, "eval_loss": mean_squared_error(eval_rows, weight, bias)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--step-seconds", type=float, default=0.2, help="pause per step, to look like real training")
    parser.add_argument("--emitter", choices=("auto", "sdk", "otlp", "none"), default="auto")
    parser.add_argument("--run-id", help="Lime run ID; defaults to TRAINING_JOB_NAME, then AZUREML_RUN_ID")
    parser.add_argument("--strict", action="store_true", help="exit with code 3 if the metrics weren't delivered")
    args = parser.parse_args()

    run_id = args.run_id or os.environ.get("TRAINING_JOB_NAME") or os.environ.get("AZUREML_RUN_ID")
    endpoint = os.environ.get("FOUNDRY_PROJECT_ENDPOINT", "")
    config = {key: value for key, value in vars(args).items() if key != "strict"}
    print(f"Python {sys.version.split()[0]}, Lime run ID {run_id}, emitter requested: {args.emitter}", flush=True)

    emitter = None
    delivered, summary = args.emitter == "none", "telemetry disabled"
    if args.emitter != "none":
        try:
            if not run_id:
                raise RuntimeError("No run ID: set TRAINING_JOB_NAME or pass --run-id.")
            emitter = create_emitter(args.emitter, endpoint, run_id)
            print(f"Sending metrics with the '{emitter.name}' emitter", flush=True)
            emitter.log_config(config)
        except Exception as error:  # telemetry problems must not stop training
            summary = f"Lime telemetry is off: {type(error).__name__}: {error}"
            print(summary, flush=True)

    result = train(args, emitter)

    if emitter:
        try:
            delivered, summary = emitter.close()
        except Exception as error:
            delivered, summary = False, f"Lime telemetry failed while flushing: {type(error).__name__}: {error}"

    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "model.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Model: weight={result['weight']:.3f} bias={result['bias']:.3f} eval.loss={result['eval_loss']:.4f}")
    print(f"Telemetry: {summary}", flush=True)
    return 3 if args.strict and not delivered else 0


if __name__ == "__main__":
    sys.exit(main())
