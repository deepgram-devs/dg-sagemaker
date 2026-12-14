# AGENTS.md

Notes for AI agents working in this repo.

## This is an external, customer-facing repository — no internal codenames

Customers read this code. **Never use Deepgram-internal component codenames**
anywhere they can be seen — comments, docstrings, `--help` text, log messages,
scenario names/notes, commit messages, READMEs. Use the external name a
customer would recognise from the public docs:

| internal codename | use instead |
|---|---|
| stem | the API / the API server |
| shim | the container / the Deepgram container |
| impeller | the engine |
| Wilhelmina | the model catalog |

Also **do not cite internal source**: no `listen.rs:2804-2822` line references,
no `inference-shim/src/...` paths, no internal symbol names, no "CLAUDE.md
says …". Keep the substance (what the behavior is, when it was confirmed) and
drop the pointer.

Exception: strings that are real identifiers rather than descriptions — model
and component names a customer actually passes or stages (`nova-3`,
`flux-general-multi`, `semantic_tagger`, `g2p`, and their UUIDs) — stay as they
are. The test is whether renaming it would break something; if it is prose,
rename it.

Check before pushing:

```bash
grep -rniw "stem\|shim\|impeller\|wilhelmina" \
  --include='*.py' --include='*.ts' --include='*.java' --include='*.md' .
```

## Keep the top-level README in sync

[`README.md`](README.md) at the repo root is the index of every script, grouped
by service (STT / TTS / Flux) and language (JavaScript / Python / Java). When
you add, rename, remove, or change the purpose of anything user-facing in a
subfolder, update that index in the **same change** — do not leave it for later.
This includes:

- a new script or CLI subcommand (e.g. a new `*_stress.py` mode),
- a new `e2e/` driver or scenario surface,
- a new component/language subfolder (add a section and a pointer to its README),
- a renamed or deleted file that the README links to.

How to keep it consistent:

- Match the existing entry style: a markdown link to the file, then an em-dash
  one-line description at index altitude. Leave the deep detail (flags,
  pass/fail, parameter matrices) in the subfolder's own README and link to it.
- Every path the README links to must exist — verify after editing.
- Mirror the change in the relevant subfolder README too, and if it's an e2e
  driver with a non-trivial runtime, add a row to the wall-clock table below.

The same rule applies to this file: when an e2e driver's runtime, pass/fail
format, or invocation contract changes, update the relevant section here.

## E2E wall-clock expectations

Pick the right runner. The streaming STT e2e includes a real-time
sustained-load scenario whose floor is the duration of the audio file. Long
scenarios will exceed agent harness time limits in many platforms — run the
streaming STT e2e as a detached background process with an explicit long
timeout; the others fit easily in a single agent turn.

| Script | Total wall-clock | Longest scenario | Notes |
|---|---|---|---|
| `python-stt/e2e/e2e_test_streaming.py` | **~20 min** | `concurrent_10x_15min` ≈ **915 s** | 26 scenarios (the five `configure_*` rows add ~2.5 min; the two `feature_language_hint*` rows run only with `--language multi`). Plays a ~15-min file at real-time across 10 concurrent WS connections. Do not run inside a short-lived agent subprocess — run as a backgrounded shell command with a 40+ min timeout and poll for the `PASSED:.*FAILED:` line in the tail. |
| `python-stt/e2e/e2e_test_batch.py` | ~1 min | summarize/topics scenarios ~4 s | 26 sync scenarios, mostly 1–2 s each (the two `sync_25s_language_hint*` rows run only with `--language multi`). Safe to run inline. |
| `python-tts/e2e/e2e_test_batch.py` | ~1.5 min | speed_duration ~12 s | 21 scenarios (per-language voice rows vary). Safe inline. |
| `python-tts/e2e/e2e_test_streaming.py` | ~1.5 min | multi_phrase_flush ~17 s | 11 scenarios (incl. `teardown_clear_close`, which ends the stream with `Clear`→`Cleared`→`Close`). Safe inline. `speed_fast` (and batch `speed_duration`) SKIP outside en/es — Aura-2 speed is English and Spanish only per the public docs. |
| `python-flux-tts/e2e/e2e_test_batch.py` | ~3.5 min | `speed`, `concurrent_5` | 16 scenarios, including one per output encoding (mp3/opus/flac/aac/mulaw/alaw/linear16 16 kHz). Safe inline. |
| `python-flux-tts/e2e/e2e_test_streaming.py` | ~6 min | `long_turn` ≥ 75 s, `speed` ~60 s | 15 scenarios, including mulaw/alaw/linear16 16 kHz and a negative check that mp3/opus/aac/flac are refused on the WebSocket. `long_turn` is paced: four `Speak` messages 25 s apart, so it takes at least 75 s. `speed` renders the same text at the default rate and at `MAX_SPEED` and compares durations — `SPEED_SAMPLES` (3) paired renders, judged on the MEDIAN, so it costs SIX turns not two. Synthesis is stochastic and a single pair is not a verdict. `speed` SKIPS for a non-English `--voice` (Flux TTS voice controls are English-only per the public docs). Safe inline. |
| `python-voice-agent/e2e/e2e_test_voice_agent.py` | **~2.5 min** (150 s measured) | `multi_turn_3` ≈ 29 s, `keepalive_idle_20s` ≈ 27 s | 15 scenarios; every agent scenario holds a real-time conversation, so wall-clock is set by speech, not compute. `function_call_client_side` SKIPS (not FAILS) when the LLM answers without calling the function. Safe inline. |

Wall-clocks measured against single-GPU (STT, Flux TTS) and multi-GPU (Aura-2
TTS) SageMaker endpoints. Network and instance class shift the numbers, but the
streaming-STT floor is set by real-time playback of the 15-min sample file and
won't change.

## Invocation defaults

All scripts take the endpoint name as the first positional arg and default
`--region us-east-2`. They use boto3 and respect any standard AWS credential
chain (`AWS_PROFILE`, env vars, instance role). Typical invocation:

```bash
cd python-stt
uv run e2e/e2e_test_streaming.py <endpoint-name>
```

`uv sync` is not required up front — `uv run` resolves the project venv on
first call.

### `--fips` routes traffic to the FIPS 140-3 endpoints (OFF by default)

`python-stt`'s `e2e_test_streaming.py`, `e2e_test_batch.py` and
`stt_wav_stress.py` (both `stream` and `batch`) take `--fips`, which moves every
AWS call in the run onto the FIPS endpoints — `runtime-fips.sagemaker.<region>
.amazonaws.com`, `api-fips.…`, `s3-fips.…`. Omit it and nothing changes. Not
every region has them: https://docs.aws.amazon.com/general/latest/gr/rande.html#FIPS-endpoints

Each run prints the resolved URL plus `FIPS: yes|no` in its header, so a log
proves which endpoints were used rather than asserting it.

Two non-obvious things:

- **The bidi stream needs this explicitly — it cannot inherit FIPS from AWS
  config.** The smithy HTTP/2 client takes a literal `endpoint_uri` and performs
  no endpoint resolution, so the streaming URL used to be a hardcoded
  `runtime.sagemaker.<region>.amazonaws.com:8443`. Without the flag the stream
  would silently stay on the non-FIPS host while every boto3 call in the same run
  honored the FIPS setting. `resolve_bidi_endpoint()` now derives it from
  botocore's own `sagemaker-runtime` resolution and appends `:8443`. Verified
  2026-08-20: bidi streaming **does** work on port 8443 of the FIPS host
  (nova-3 monolingual, us-west-2).
- **Do NOT set `AWS_USE_FIPS_ENDPOINT=true` process-wide with an SSO profile.**
  That variable also redirects the IAM Identity Center portal, and
  `portal.sso-fips.<region>.amazonaws.com` does not exist, so the run dies during
  credential resolution with `EndpointConnectionError` naming an SSO URL — before
  it reaches SageMaker at all. `--fips` applies FIPS **per client** instead, which
  leaves the credential chain on its normal endpoints. A warm credential cache
  masks the failure, so it presents as intermittent.

Coverage: `python-stt`, plus **`python-tts`** (aura-2 — `tts_stress.py` and both
e2e drivers) and **`python-flux-tts`** (both e2e drivers + `flux_tts_client.py`)
as of 2026-08-24. Still hardcoding the non-FIPS bidi host: `python-flux` (flux
ASR), the JS clients, and the Java load test — each needs the same one-line
change.

Two shapes, depending on how the driver reaches AWS:

- `python-flux-tts` builds its bidi client directly, so `bidi_endpoint_uri(region,
  fips)` is the single switch.
- `python-tts/e2e/e2e_test_batch.py` builds boto3 clients in five different
  places, so it routes them through a `_client(session, service, region)` helper
  reading a module-level `_FIPS`, activated by `_activate_fips(args.fips)`
  immediately after `parse_args`. **That position matters** — the credential
  probe (`sts`) runs further down `main()`, so activating any later leaves it on
  the standard endpoint while the header already printed `FIPS: yes`.
- `python-tts/e2e/e2e_test_streaming.py` is a wrapper that shells out to
  `tts_stress.py`, so it just appends `--fips` to the subprocess command; the
  real switch lives in `tts_stress.py` (`_boto_cfg()` + the `runtime-fips` host).

### Multilingual endpoints take `--language multi`, not a specific code

A multilingual STT listing (e.g. the **Nova-3 Multilingual STT Streaming**
marketplace product) loads ONE model registered under `language=multi`, not a
per-language model. Invoke it with `--language multi` — the engine then runs
language detection across the bundled languages. Passing a specific
`--language en` (which is the **default**) resolves to `model=general
language=en tier=nova-3`, which a multilingual bundle has no match for: the engine
logs `Could not find a model that matched … language=en`, the API returns 400, and
**every** WS connection closes in ~1 s with `finals=0` / WER 100 %. That looks
like a dead endpoint but is just the wrong param — re-run with `--language
multi` before concluding the listing is broken. (Monolingual listings use the
specific code; Flux multilingual is selected by model name
`--model flux-general-multi`, not a language param.)

## One HTTP/2 client per bidirectional stream

Every driver opens each stream on its own `aws-sdk-sagemaker-runtime-http2`
client (own CRT connection): `_bidi_client(...)` per connection in
`python-stt`, `python-flux`, `python-tts`, `python-stt/stt_microphone_stress.py`,
and `PerStreamClient` in `python-flux-tts`. Do not "optimise" this back to a
shared client. Several streams multiplexed on one connection starve each
other — measured 2026-09-16 on `ramp_10x_step5` (10 conns in two batches):
only 1 of the second batch connected, the first batch stopped flowing and the
server closed them with `INACTIVE_CLIENT` after 60 s, and the flux-tts
`concurrent_5` scenario hung for 25 min. With per-stream clients the same
scenarios pass in ~45 s / 13 s.

Session-start rejections (HTTP 424 `Failed to establish WebSocket connection`,
the container's 400 body is not forwarded) arrive immediately on client 0.5+
but only after the input stream is closed on 0.4.x (same-endpoint A/B,
2026-09-16) — one more reason the drivers pin a current client (>= 0.13). They are recorded on the connection's
`error_messages` rather than allowed to escape `asyncio.gather()`, so negative
scenarios can tolerate them; the e2e runners also keep the driver's
stdout/stderr when a scenario times out.

## Pass/fail parsing

The final block is always:

```
=====...
PASSED: N  FAILED: N  TOTAL: N
```

Grep for `^PASSED:` to get the counts; nothing else in the output uses that
prefix. The scenario table immediately above is the per-scenario record.

**Judge by the `^PASSED:` line, NEVER by the process exit code.** The runner does
exit non-zero on failure, but if you wrap the run with a trailing command — e.g.
`… 2>&1; echo "EXIT=$?"` — the *wrapper's* (echo's) exit code is what a detached
background process / task notification reports, masking a real failure as
"exit 0". A run can show `PASSED: 0  FAILED: 16` yet notify "exit code 0". If you
must log the code, capture and re-raise it (`rc=$?; echo "EXIT=$rc"; exit $rc`);
otherwise drop the trailing echo and read the tail for `^PASSED:` / `FAILED:`.

## Endpoint deletion ordering

If you orchestrate deploy → e2e → cleanup, the cleanup step must wait for the
e2e process to fully exit before calling `delete-endpoint`. The streaming e2e
keeps making invocations until the very end (`concurrent_10x_15min`,
`adversarial_bare_close`). Killing the endpoint mid-run causes the remaining
scenarios to all 5xx and produces a misleading "PASSED: 0" result.

## The onboarding skill (`skills/deepgram-sagemaker/`)

Customer-facing, agent-readable, and installable on its own (`npx skills add
deepgram-devs/dg-sagemaker`, or as a Claude Code plugin via `.claude-plugin/`).
Everything under `skills/` ships to a customer's machine, so the codename rule
above applies to `SKILL.md`, `references/*.md` and every `--help` string.

Contract every script in `skills/deepgram-sagemaker/scripts/` follows (details
in `scripts/_common.py`):

- **Exit codes** — `0` success · `1` negative result (the check ran; the answer
  is "no") · `2` the AWS call itself failed (credentials/IAM/network — says
  nothing about the thing being checked) · `3` needs human confirmation (money
  or destructive action run without `--yes`). Never let a failed call read as a
  negative: no `except Exception: return {}`, no swallowed stderr.
- **Output** — human text on stderr; with `--json` one JSON document on stdout.
- **Region** — `--region` or `AWS_REGION`; no built-in default region.
- **FIPS** — `--fips` per client, never `AWS_USE_FIPS_ENDPOINT` process-wide.
- **Dependencies** — PEP 723 inline metadata (`# /// script`), run with `uv run`;
  no shared venv. Keep `boto3>=1.43.49` (marketplace-discovery service model,
  `MetricsConfig.EnableDetailedObservability`). `invoke_test.py` and every `python-*`
  driver use `aws-sdk-sagemaker-runtime-http2[awscrt]>=0.13,<0.14` (all ported
  2026-11-18). The 0.13 API: the async client and config are imported from
  `aws_sdk_sagemaker_runtime_http2.aio.client` / `.aio.config`; the config can
  only be built with `await ...Config.resolve(...)` (direct construction raises
  `ConfigError`), so the drivers' `_bidi_client` returns a small wrapper that
  resolves it on first use and keeps every call site synchronous; the `[awscrt]`
  extra gives the HTTP/2 transport (the default is aiohttp, which cannot carry
  the bidirectional stream); credentials come from
  `smithy_aws_core.aio.identity.AsyncEnvironmentCredentialsResolver`; typed error
  events (`ResponseStreamEventModelStreamError`) are unchanged and
  `_event_payload` folds them into a Deepgram-style `Error` message. The CRT
  transport now builds its own event loop per client; `stt_wav_stress.py`
  shares one across connections through the transport's private `_init`.
  0.13.0 removed `AsyncSageMakerRuntimeHTTP2Client` from the package root, so a
  driver still on the 0.11 imports fails at import: keep the `<0.14` cap and
  port deliberately when 0.14 lands.
- **Asynchronous endpoints** are temporarily not supported for Marketplace-hosted
  Deepgram: `deploy_endpoint.py` refuses `--async-bucket` and the references say
  to contact a Deepgram representative. Re-enable in `products.json`
  (`async_endpoints.supported`) and the scripts together when that changes.
- **Money/destruction gates** — `subscribe.py --accept`, `deploy_endpoint.py`,
  `update_endpoint.py`, `configure_autoscaling.py`, `check_quota.py --request`,
  `teardown_endpoint.py` all require `--yes`/`--accept`.
- **Offer selection** — `subscribe.py` picks `--offer-id` → an AWS Marketplace
  Field Demonstration Program offer (badge `FIELD_DEMONSTRATION_PROGRAM`, seen
  only by AWS-enrolled accounts; skip with `--no-fdp`) → the standard public
  offer. `offer_kind()` / `list_purchase_options()` in `_common.py` are the one
  place that classifies offers; `list_products.py` uses the same helpers for its
  `offer` column. Keep `references/field-demonstration-program.md` in step.

`references/products.json` is the single source of truth for listings, product
ids, API paths, required parameters and instance-type profiles. When a listing
changes (new product id, new instance family, new recommended type), update it
and bump `catalog_version`; the STT/TTS README tables in this repo and the
public docs must agree with it.

`resolve_model_package_arn.py` uses the read-only Marketplace operation the
console uses (`GetListingView`) because no documented buyer API returns
ModelPackage ARNs (verified 2026-09: ListFulfillmentOptions, GetProduct,
GetListing, SearchListings, GetAgreementEntitlements all omit them). It is
best-effort by design and prints the console procedure when it fails — keep that
fallback.

**No public capacity numbers.** Do not put per-instance concurrency figures,
benchmark tables or "streams per GPU" estimates anywhere in `skills/` (or this
repo's READMEs). The guidance is: measure on your own endpoint with your own
request parameters (the load drivers here), and ask a Deepgram representative
for a planning estimate. Capacity varies several-fold with request features, so
a published number is wrong for most customers and becomes a support burden.

**Capacity guidance the skill gives.** Instance pools are the default
recommendation (`--instance-pools default` → the product's `default_pool`:
five types, SageMaker's maximum, recommended type first — or all supported
types when fewer exist); a single `--instance-type` needs
`--single-type-reason`. `deploy_endpoint.py` drops zero-quota rungs itself.
Rationale and ordering rules live in `references/instance-pools.md`; keep the
scripts, `products.json` and that page in agreement.

**Verification record.** Buyer-side runs in Deepgram dev accounts, 2026-09-16:
subscribe (quote → accept → entitlement PROVISIONED), resolve ARN, quota,
execution role, real-time deploy on a pool (single-type deploys failed on
capacity twice that day), streaming PASS on the 0.11 HTTP/2 client, sync PASS on
a Batch listing, the streaming-listing-vs-sync 400 and wrong-language 424
diagnoses, teardown with post-delete verification. Not exercised:
`configure_autoscaling.py`, `update_endpoint.py`, `--fips`, non-English
versions, TTS products through `invoke_test.py`.

2026-10-28, `flux-tts-multi` (the non-English Flux TTS version, same listing as
`flux-tts`): `resolve_model_package_arn.py` slug defaults and `--language`
against the live listings, `list_products.py`, `check_quota.py`, and
`deploy_endpoint.py` planning with the default pool (no endpoint created). The
endpoint itself was buyer-tested with the `python-flux-tts` e2e drivers, not
through the kit's deploy/invoke scripts.

2026-11-20, Voice Agent through the skill (`voice-agent`, `prod-t7qxk274fxoqm`,
shared-dev as a subscribed buyer, Limited listing): `list_products.py`,
`resolve_model_package_arn.py` and `check_quota.py` on the live listing;
`deploy_endpoint.py --product voice-agent --instance-pools default` InService in
about 12 minutes (1800 s download / 2400 s startup defaults, network isolation
on); `invoke_test.py --product voice-agent` PASS three ways (built-in Settings,
`--think-live`, `--settings` with a client-side function and Conversational
Mode), run from a host with direct HTTP/2 access; `teardown_endpoint.py` clean.
On the same endpoint `v1/think` and `v1/agent/chatty` returned 404 and the
think-models listing 405, each metered at 0 units. An EMPTY `ModelQueryString`
is rejected by SageMaker with 400 `ValidationError`: omit it for
`v1/agent/converse`.

2026-11-18, Voice Agent (`python-voice-agent`, SDK 0.13): the e2e suite passed
15/15 in 150 s against a self-contained Voice Agent endpoint on ml.g7.24xlarge
(Deepgram dev account; no Marketplace listing yet). Not exercised: `--fips`, the
example client's `--wav` path, non-English voices.

One listing can carry versions that need different hardware or voices. Model
that as several `products.json` entries sharing a `product_id`, each with a
`version_language` the resolver uses as its default `--language`; the scripts
dedupe per-listing calls by `product_id`.

When you add, rename or remove a script, update the "Agent-assisted setup"
section of the top-level README and the phase list in `SKILL.md` in the same
change.
