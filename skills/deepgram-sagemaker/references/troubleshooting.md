# Troubleshooting

Start with `endpoint_status.py <name> --region <r>`: status, FailureReason, whether
the container log group exists, last log lines and a `classification`.

## Subscribing

| Symptom | Cause | Fix |
|---|---|---|
| An AWS employee expected a Field Demonstration Program offer but `list_products.py` shows only `public` and `subscribe.py` selects the public offer | the account is not enrolled in the AWS Marketplace Field Demonstration Program; only enrolled accounts see the offer | enrollment is handled by AWS Marketplace, not by this kit — the person's AWS internal guidance covers it. Meanwhile the public offer (free trial once per product per account) or a private offer works. See `field-demonstration-program.md`. |
| `list_products.py` says a product is subscribed on the `public` offer although an FDP offer is available | the subscription predates enrollment, or was made with `--no-fdp` / in the console | only one agreement per product can be active: cancel it in the console (Manage subscriptions), then re-run `subscribe.py <slug>`; it selects the FDP offer. |
| `CreateAgreementRequest` rejected with the free-trial term | this account already used the 14-day trial for this product | `subscribe.py` retries without it automatically; or pass `--no-free-trial`. |

```bash
aws logs tail --follow /aws/sagemaker/Endpoints/<name> --region <r>
aws sagemaker describe-endpoint --endpoint-name <name> --region <r> --query '{Status:EndpointStatus,FailureReason:FailureReason}'
```

## Endpoint never reaches InService

| Signal | Cause (`classification.kind`) | Fix |
|---|---|---|
| `ResourceLimitExceeded` at create / FailureReason mentions quota | `quota` | `check_quota.py`; request an increase or use another type/region. Quota is per region. |
| `InsufficientInstanceCapacity`, or `Request to service failed.` with **no** log group | `capacity` / `container_never_started` | AWS had no hosts. `--instance-pools` with 2–3 types, or another region. Not an image problem. |
| Log says `[cuda-preflight] … set InferenceAmiVersion to al2023-ami-sagemaker-inference-gpu-4-1` | `ami_driver` | Host driver too old (console-created or unpinned config). Redeploy / `update_endpoint.py --inference-ami-version al2023-ami-sagemaker-inference-gpu-4-1`. |
| Stuck in `Creating` for a long time, then Failed with no logs | `model_download_timeout` | Large bundle. Redeploy with `--model-download-timeout-s 1800`. |
| `Caller is not subscribed to the marketplace offering` | `not_subscribed` | `subscribe.py`, or accept the private offer in each linked account (or License Manager grant). |
| `Environment variable map cannot be specified when using a ModelPackage…` | `env_not_allowed` | Listing not enabled for overrides. Remove `--env`; ask Deepgram support. |
| Instance type "not supported" | `instance_type_not_supported` | Use a type from `resolve_model_package_arn.py`'s supported list (g7/g7e only in recent versions). |
| Voice Agent Failed on the ping health check after ~5 minutes, log shows models still loading | startup budget too short (`ContainerStartupHealthCheckTimeoutInSeconds` left at SageMaker's default, e.g. an endpoint built by hand) | Redeploy with `deploy_endpoint.py --product voice-agent` (sets 2400 s and a 1800 s download), or set both by hand. |
| Log group exists, container died | `container_failed` | Read the log tail; send endpoint name, region and the lines to Deepgram support. |

`/ping` returning 503 while the endpoint is `Creating` is normal (models loading);
`INFO Deepgram Engine is ready` marks the end of it.

## InService but requests fail — almost always the request, not the endpoint

| Symptom | Cause | Fix |
|---|---|---|
| 400 `No such model/language/tier` from `InvokeEndpoint` on a **Streaming** listing | Streaming listings only serve bidirectional streams | Use `InvokeEndpointWithBidirectionalStream`, or deploy the Batch listing. |
| 400 / stream closes ~1 s with no transcript on **multilingual** Nova-3 | request has `language=en` (or any specific code) | `language=multi`. |
| A language the customer needs is not in any version title | monolingual Nova-3 on SageMaker carries a subset of the generally available languages | check whether the multilingual listing covers it ([overview](https://developers.deepgram.com/docs/models-languages-overview)); otherwise request it through a Deepgram representative (https://deepgram.com/contact-us). |
| A multilingual model or TTS voice does not handle a language the [STT](https://developers.deepgram.com/docs/models-languages-overview) / [TTS](https://developers.deepgram.com/docs/tts-models-languages-overview) overview lists as generally available | not expected: those listings should match the overview | collect the request and a sample, and contact a Deepgram representative (https://deepgram.com/contact-us). |
| 400 on Flux with `language=` | Flux has no language param | `model=flux-general-en` or `model=flux-general-multi`. |
| 400 on Flux from a `/v1/listen` client | wrong path | `v2/listen` with the turn-based protocol. |
| 400 `unsupported_parameter` | unknown query param (typo, or a param this product does not carry) | remove it. |
| 404 | no API path in `CustomAttributes` / `ModelInvocationPath` | prefix with `v1/listen`, `v2/listen`, `v1/speak`, `v2/speak`. |
| Streaming client hangs, nothing arrives, `Invocations` metric stays 0 | endpoint URI lacks `:8443` | add the port. |
| Streaming open fails with **HTTP 424 `Failed to establish WebSocket connection`** (raised within seconds, input stream still open) | the container rejected the request before the upgrade (wrong model/language/path); SageMaker does not forward the container's 400 body | read the exact 400 in the container log (`endpoint_status.py`); fix `language=multi` / `model=flux-general-multi` / the path. |
| Streaming client **hangs** on open while `Invocation4XXErrors` / `InvocationModelErrors` rises | `aws-sdk-sagemaker-runtime-http2` **0.4.x** holds the 424 until the input stream is closed (measured 2026-09-16 against the same endpoint where 0.6 and 0.11 raise it in ~0.4 s) | upgrade the client (0.13 is current; the API changed — see `invoke.md`); always bound the open with a timeout; closing the input stream releases the error on old clients. |
| `AccessDeniedException` | operator lacks the invoke action | `sagemaker:InvokeEndpoint` / `InvokeEndpointWithBidirectionalStream` / `InvokeEndpointAsync`. |
| Someone asks for `InvokeEndpointAsync` / scale-to-zero | asynchronous endpoints are temporarily not supported for Marketplace-hosted Deepgram | use a real-time endpoint; reach out to a Deepgram representative for the async use case. |
| Empty / garbage transcripts on Flux, endpoint healthy | running on `ml.g4dn` (T4) | redeploy on g5/g6/g6e/g7. |
| Aura-2 fails to load models | single-GPU instance | `ml.*.12xlarge`. |
| Voice Agent session refused at start (HTTP 424) | a query parameter on `v1/agent/converse` (it takes none), or a wrong path | no query parameters, path `v1/agent/converse`. |
| Voice Agent stream open fails with 400 `ValidationError` | `ModelQueryString` sent as an empty string | omit the field. |
| Voice Agent returns `Error` right after `Settings` and closes | the Settings message is malformed, or names a provider, model or `endpoint` the endpoint cannot serve (only the bundled models; endpoint URLs must be public https/wss and are unreachable under network isolation) | start from the Settings in `voice-agent.md`; test with `invoke_test.py --product voice-agent --settings file.json`. |
| Voice Agent greets, then never answers the caller | the client stopped sending audio after the caller finished; end-of-turn is detected from the audio | keep streaming frames (silence included) for the whole call. |
| Voice Agent session left open keeps billing | sessions bill per second of connection time | close the stream when the call ends. |

## Try a newer model package

Newer model packages carry fixes, and a Failed or misbehaving endpoint often runs an
older one. Run

```bash
uv run scripts/check_model_version.py <endpoint> --region <r> [--json]
```

It reads the endpoint's ModelPackage ARN, maps it to a Marketplace listing and version,
and lists newer versions **with the same language set** in this region, their release notes,
and whether each supports the instance type(s) the endpoint uses. It changes nothing.
If the deployed version has been withdrawn from the listing, it infers the language set and
date from the ARN name and says so (`match: inferred_from_arn_name`); read the release notes
before updating. `status` is `newer_available`, `up_to_date` or `unknown` (exit 1: the ARN could
not be matched at all, for example a private offer; compare by hand with
`resolve_model_package_arn.py <product> --region <r> --list-versions`).

When to run it:

| Situation | Run it? |
|---|---|
| `container_failed`, `unknown`, `composite health check failed`, Failed after the container started | yes, right after reading the log tail |
| InService, request is correct (see the table above), but 4xx/5xx, hangs, bad transcripts or audio | yes |
| Any failure that survived the fix its own row names | yes |
| Before contacting Deepgram support, always | yes; include the version you run and any you tried |
| `quota`, `capacity`, `not_subscribed`, `env_not_allowed`, `instance_type_not_supported`, request mismatches | no: fix the configuration or the request first |

If `newer_available`: show the person the newest version, its release notes and whether
it supports their instance types; get an explicit yes; then

```bash
uv run scripts/update_endpoint.py <endpoint> --region <r> --model-package-arn <arn> --yes
uv run scripts/invoke_test.py <endpoint> --region <r> --product <slug> --json
```

`update_endpoint.py` is a blue/green replacement (quota for both fleets briefly; live
streams finish on the old instances) and also accepts an endpoint in `Failed`. If the
newer version does not fix it, say so and continue with the row for the cause. An update
that worked can be undone with `--rollback-to <previous config name>`. If several newer
versions exist, start with the newest.

## Health and recovery

- Streaming connections have their own liveness ping; an unanswered ping closes
  **that connection only** — clients should reconnect. Connections are capped at
  30 minutes.
- SageMaker replaces an instance when `/ping` fails repeatedly; a degraded
  container reports `sagemaker_endpoint_health{state="degraded"|"critical"}` and
  `sagemaker_time_to_critical_seconds` on `/metrics` (visible with detailed observability).
- `composite health check failed` in the log is never expected — escalate with
  endpoint name, region and surrounding lines.

## Before contacting support, collect

Endpoint name and region · FailureReason · the log tail · the exact request
(path, query, headers) · `check_model_version.py` output (deployed version, newer
versions, and whether you tried one) · `resolve_model_package_arn.py` output (version + ARN) ·
instance type and `InferenceAmiVersion` · whether the same request works on a
Batch endpoint via `InvokeEndpoint`.
