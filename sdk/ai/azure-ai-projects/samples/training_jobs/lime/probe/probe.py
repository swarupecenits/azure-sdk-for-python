# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------

"""
DESCRIPTION:
    Runs inside a Foundry training job (submitted by submit_probe.py) and reports what the job sees that
    matters for sending telemetry to Lime: the run identity, the identity and token variables, whether the
    job's user-assigned identity can get an Entra token for https://ai.azure.com, whether Lime accepts that
    token for a read and for the onboarding call, which Python packages the image has, and whether PyPI is
    reachable. It uses only the standard library and never prints tokens or secret values.

USAGE:
    Submitted by submit_probe.py. It reads these environment variables:
    1) PROBE_PROJECT_ENDPOINT - Required. The Foundry project endpoint.
    2) PROBE_JOB_NAME - Required. The job name, used as the Lime run ID.
    3) PROBE_ACCOUNT - Optional. The X-WANDB-USERNAME routing value. Defaults to the endpoint's account name.
    4) PROBE_UAMI_CLIENT_ID - Optional. Defaults to AZURE_CLIENT_ID, which the runtime sets.
"""
import base64
import importlib.util
import json
import os
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request

ENDPOINT = os.environ.get("PROBE_PROJECT_ENDPOINT", "").rstrip("/")
ACCOUNT = os.environ.get("PROBE_ACCOUNT") or (urllib.parse.urlsplit(ENDPOINT).hostname or "").split(".")[0]
JOB = os.environ.get("PROBE_JOB_NAME", "")
CLIENT_ID = (
    os.environ.get("PROBE_UAMI_CLIENT_ID")
    or os.environ.get("AZURE_CLIENT_ID")
    or os.environ.get("DEFAULT_IDENTITY_CLIENT_ID", "")
)
RESOURCE = "https://ai.azure.com"
SECRET_WORDS = ("TOKEN", "SECRET", "KEY", "PASSWORD", "SAS", "SIG", "HEADER", "CONNECTION", "CREDENTIAL", "CODE")
SAFE_PREFIXES = (
    "AZUREML_RUN_ID", "MLFLOW_", "AZUREML_EXPERIMENT", "AZUREML_WORKSPACE", "AZUREML_ARM_",
    "AZUREML_SERVICE_ENDPOINT", "AZUREML_RUN_HISTORY_SERVICE_ENDPOINT", "DEFAULT_IDENTITY_CLIENT_ID",
    "IDENTITY_ENDPOINT", "MSI_ENDPOINT", "IMDS_ENDPOINT", "AZURE_CLIENT_ID", "AZURE_TENANT_ID", "OTEL_", "PROBE_",
)
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
DEFAULT = urllib.request.build_opener()


def section(title):
    print(f"\n== {title}", flush=True)


def short(text, limit=220):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def safe_value(name, value):
    upper = name.upper()
    if any(word in upper for word in SECRET_WORDS):
        return "<hidden>" if upper.startswith(SAFE_PREFIXES) else None
    if not upper.startswith(SAFE_PREFIXES):
        return None
    if "eyJ" in value or "sig=" in value.lower():
        return "<hidden>"
    return value[:200]


def has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def call(url, headers=None, method="GET", body=None, opener=DEFAULT, timeout=20):
    request = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")
    except Exception as error:  # pylint: disable=broad-exception-caught
        return None, f"{type(error).__name__}: {error}"


def claims(token):
    try:
        part = token.split(".")[1]
        part += "=" * (-len(part) % 4)
        data = json.loads(base64.urlsafe_b64decode(part))
        keep = ("aud", "iss", "appid", "azp", "oid", "tid", "idtyp", "xms_mirid")
        return {key: data[key] for key in keep if key in data}
    except Exception as error:  # pylint: disable=broad-exception-caught
        return {"decode_error": type(error).__name__}


def token_from(label, url, headers):
    status, body = call(url, headers=headers, opener=NO_PROXY)
    if status == 200:
        try:
            token = json.loads(body)["access_token"]
        except Exception as error:  # pylint: disable=broad-exception-caught
            print(f"{label}: 200 but unreadable response ({type(error).__name__})")
            return None
        print(f"{label}: OK {claims(token)}")
        return token
    print(f"{label}: {status} {short(body)}")
    return None


section("runtime")
print("python", sys.version.split()[0])
for module in ("azure.identity", "azure.core", "requests", "opentelemetry.sdk", "opentelemetry.proto",
               "opentelemetry.exporter.otlp.proto.http", "foundry_lime", "mlflow", "torch"):
    print(f"module {module}: {'yes' if has_module(module) else 'no'}")

section("environment variables")
names = sorted(os.environ)
print(f"{len(names)} variables: {', '.join(names)}")
for name in names:
    value = safe_value(name, os.environ[name])
    if value is not None:
        print(f"  {name} = {value}")
print("job name passed by the submitter:", JOB)
print("AZUREML_RUN_ID equals the job name:", os.environ.get("AZUREML_RUN_ID") == JOB)

section(f"token for the job identity, audience {RESOURCE}")
quoted = urllib.parse.quote(RESOURCE, safe="")
attempts = []
if os.environ.get("MSI_ENDPOINT") and os.environ.get("MSI_SECRET"):
    url = f"{os.environ['MSI_ENDPOINT']}?api-version=2017-09-01&resource={quoted}"
    attempts.append(("MSI_ENDPOINT (AzureML style)", url + (f"&clientid={CLIENT_ID}" if CLIENT_ID else ""),
                     {"secret": os.environ["MSI_SECRET"]}))
if os.environ.get("IDENTITY_ENDPOINT") and os.environ.get("IDENTITY_HEADER"):
    url = f"{os.environ['IDENTITY_ENDPOINT']}?api-version=2019-08-01&resource={quoted}"
    attempts.append(("IDENTITY_ENDPOINT", url + (f"&client_id={CLIENT_ID}" if CLIENT_ID else ""),
                     {"X-IDENTITY-HEADER": os.environ["IDENTITY_HEADER"]}))
imds = f"http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource={quoted}"
if CLIENT_ID:
    attempts.append(("IMDS with the identity's client ID", imds + f"&client_id={CLIENT_ID}", {"Metadata": "true"}))
attempts.append(("IMDS default identity", imds, {"Metadata": "true"}))
token = None
for label, url, headers in attempts:
    token = token_from(label, url, headers) or token

federated = os.environ.get("AZURE_FEDERATED_TOKEN_FILE")
federated_client = os.environ.get("AZURE_CLIENT_ID") or CLIENT_ID
if federated and os.environ.get("AZURE_TENANT_ID") and federated_client:
    with open(federated, encoding="utf-8") as handle:
        assertion = handle.read().strip()
    form = urllib.parse.urlencode({
        "client_id": federated_client,
        "scope": f"{RESOURCE}/.default",
        "grant_type": "client_credentials",
        "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
        "client_assertion": assertion,
    }).encode()
    status, body = call(f"https://login.microsoftonline.com/{os.environ['AZURE_TENANT_ID']}/oauth2/v2.0/token",
                        headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST", body=form)
    if status == 200:
        federated_token = json.loads(body)["access_token"]
        print("workload identity: OK", claims(federated_token))
        token = token or federated_token
    else:
        print("workload identity:", status, short(body))
else:
    print("workload identity: not configured")

if has_module("azure.identity"):
    try:
        from azure.identity import ManagedIdentityCredential

        sdk_token = ManagedIdentityCredential(client_id=CLIENT_ID or None).get_token(f"{RESOURCE}/.default").token
        print("azure-identity ManagedIdentityCredential: OK", claims(sdk_token))
        token = token or sdk_token
    except Exception as error:  # pylint: disable=broad-exception-caught
        print("azure-identity ManagedIdentityCredential:", type(error).__name__, short(error))

section("network and Lime")
host = urllib.parse.urlsplit(ENDPOINT).hostname or ""
try:
    print("DNS", host, "->", socket.gethostbyname(host))
except Exception as error:  # pylint: disable=broad-exception-caught
    print("DNS failed:", type(error).__name__, error)
read = f"{ENDPOINT}/experiment_tracking/runs/{urllib.parse.quote(JOB)}/metrics?api-version=v1&take=1"
routing = {"X-WANDB-USERNAME": ACCOUNT} if ACCOUNT else {}
status, body = call(read)
print("Lime read without a token (expect 401):", status, short(body))
if token:
    status, body = call(read, headers={"Authorization": f"Bearer {token}", **routing})
    print("Lime read with the identity token:", status, short(body))
    status, body = call(f"{ENDPOINT}/experiment_tracking/onboarding", method="PUT", body=b"{}",
                        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                                 "Accept": "application/json"})
    print("Lime onboarding PUT with the identity token (needs write permission):", status, short(body))
else:
    print("No identity token, so the Lime calls with a token were skipped")
run_token = os.environ.get("AZUREML_RUN_TOKEN")
if run_token:
    print("AZUREML_RUN_TOKEN claims:", claims(run_token))
    status, body = call(read, headers={"Authorization": f"Bearer {run_token}", **routing})
    print("Lime read with AZUREML_RUN_TOKEN:", status, short(body))
else:
    print("AZUREML_RUN_TOKEN: not set")
status, _ = call("https://pypi.org/simple/opentelemetry-proto/", timeout=15)
print("PyPI reachable, so packages could be installed at job start:", status)
print("\nprobe finished", flush=True)
