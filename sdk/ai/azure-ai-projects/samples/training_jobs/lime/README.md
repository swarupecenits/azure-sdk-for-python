# Lime metrics for training jobs (prototype)

This prototype shows how a Foundry training job can send its training metrics to Lime, the project's experiment tracking store. The job name is the Lime run ID, so the metrics can be read back by job name. It follows the pattern the fine-tuning recipes use with the Lime SDK, adapted to code that runs inside a training job.

## Files

| File | Runs | Purpose |
|---|---|---|
| `sample_training_job_lime_metrics.py` | On your machine | Submits the job, waits for it, and reads its metrics back from Lime by job name |
| `workload/train_with_lime.py` | Inside the job, or locally | Trains a tiny model and sends `train.loss`, `train.learning_rate`, `train.grad_norm` and `eval.loss` for each step |
| `probe/submit_probe.py` | On your machine | Submits `probe/probe.py` and saves its output |
| `probe/probe.py` | Inside the job | Reports the run identity, identity token, Lime access, Python packages and network reach a job has |

## How it works

1. **Run ID.** The sample passes the job name to the job as `TRAINING_JOB_NAME`. On the training job runtime, `AZUREML_RUN_ID` is also the job name.
2. **Route.** Lime lives under the project endpoint at `{project endpoint}/experiment_tracking`. Metrics go to `POST /protocols/otlp/v1/metrics` as OTLP/HTTP protobuf, and are read with `GET /runs/{runId}/metrics`.
3. **Token.** The job's user-assigned identity gets an Entra token for `https://ai.azure.com`. The runtime sets `AZURE_CLIENT_ID` and `MSI_ENDPOINT`, so `ManagedIdentityCredential(client_id=...)` works. The job token in `AZUREML_RUN_TOKEN` has the `azureml` audience, and Lime rejects it.
4. **Onboarding.** Lime accepts telemetry only for onboarded projects. The workload makes the idempotent `PUT /onboarding` call first, as the Lime SDK does.
5. **What each point carries:**
   - headers `X-WANDB-USERNAME: {account}` and `x-helios-run-id: {run ID}`;
   - resource attributes `helios.account_id`, `helios.project_id`, `helios.run_id` and `wandb.run.id`;
   - point attributes `training.step`, `helios.training.step`, `training.section` and `helios.training.section`.
6. **Two ways to send metrics:**
   - `sdk`: the Lime SDK's `TrainingTelemetryLogger` over `Client.agent_telemetry()`. Needs `foundry-lime-sdk[otel]` and Python 3.11 or later. It also sends the run config as a log record and a span for each step.
   - `otlp`: OTLP requests built with `opentelemetry-proto`, one gauge point per value. Works on Python 3.10, which the private-preview training image uses. It doesn't use the OpenTelemetry SDK's synchronous gauges: they re-send every earlier step on each export, and OpenTelemetry Python 1.45 doesn't let them switch to delta.

## Prerequisites

- The project is onboarded to Lime. A one-time `PUT {project endpoint}/experiment_tracking/onboarding` with `{}`; the workload repeats it safely.
- The job's user-assigned identity has a role with `Microsoft.CognitiveServices/accounts/projects/write` on the project, such as Contributor or Foundry Owner. Foundry User only allows reads.
- Scheduler quota for your account on the compute.
- For the read action, the Lime SDK, which needs Python 3.11 or later:

```powershell
pip install --pre --index-url https://pkgs.dev.azure.com/msdata/Vienna/_packaging/foundry/pypi/simple/ "foundry-lime-sdk[otel]"
```

## Run it

From PowerShell, with the private-preview `settings.ps1` loaded:

```powershell
$env:TRAINING_JOB_NAME = 'ftj-lime-metrics-<date><letter>'    # a new name every time
python sample_training_job_lime_metrics.py submit --dry-run      # print the job without submitting
python sample_training_job_lime_metrics.py all                   # submit, wait, read back
```

The job fails with exit code 3 if its metrics weren't delivered, so a `Completed` job means Lime accepted every point.

To try the workload without a job, against any onboarded project:

```powershell
$env:FOUNDRY_PROJECT_ENDPOINT = 'https://<account>.services.ai.azure.com/api/projects/<project>'
$env:TRAINING_JOB_NAME = 'ftj-lime-localtest-<something unique>'
python workload\train_with_lime.py --steps 30 --emitter otlp --strict
python sample_training_job_lime_metrics.py read
```

## Status (December 11, 2026)

- **End to end in Canary:** job `ftj-lime-metrics-1211a` ran in the Canary project on the private-preview image (Python 3.10, so the `otlp` sender).
  - It completed about 4 minutes after submission.
  - Inside the job: the onboarding check returned `active`, and 186 points were sent for 60 steps with 0 failures.
  - Read by job name about 30 seconds after the job: all 186 points (`train.*` for steps 1-60, `eval.loss` for steps 10-60).
- **Probe job in Canary:** confirmed the run ID, the identity token through `MSI_ENDPOINT`, and Lime access for the identity.
- **Locally against `lime-eus/eus-proj`:** both senders delivered every point, and the reads returned exactly what was sent. A 30-step `sdk` run returned 93 points; a 40-step `otlp` run returned 124.

## Not covered yet

- **Platform-side injection.** The training job runtime could set the Lime route, run ID and resource attributes for every job, so training code wouldn't need this setup.
- **Reading through `azure-ai-projects`.** The training observability API would replace the Lime SDK reads.
- **Logs, traces and system metrics.** These are beyond the training metrics above.
- **A metrics view in the Foundry UI.** The training job page doesn't show these metrics yet.
