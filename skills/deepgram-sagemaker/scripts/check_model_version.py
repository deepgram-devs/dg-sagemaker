#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3>=1.43.49", "certifi"]
# ///
"""Find out whether a newer Deepgram model package exists for a deployed endpoint.

Newer model packages carry fixes. When an endpoint fails to start, misbehaves or
returns errors that a configuration fix does not explain, the cheapest thing to
try is the newest version of the same product and language set. This script
reads the endpoint's model package ARN, maps it to a Marketplace listing and
version, and lists the newer versions that carry the same languages, with their
release notes and per-region ARN, and whether each supports the instance type(s)
the endpoint uses.

  uv run check_model_version.py my-endpoint --region us-east-2
  uv run check_model_version.py my-endpoint --region us-east-2 --product nova-3-mono-streaming --json

It changes nothing. To apply a newer version, run the `next_step` command it
prints (update_endpoint.py --model-package-arn …, which asks for --yes).

Status in the result:
  newer_available  a newer version with the same languages exists in this region
  up_to_date       the deployed version is the newest one for its language set
  unknown          the ARN could not be matched to a version (listing withdrawn,
                   private offer, or the ARN lookup failed): see the notes

Exit 0 newer_available / up_to_date · 1 unknown · 2 AWS error.
"""
from __future__ import annotations

import re
import sys
import urllib.error
import argparse

from botocore.exceptions import BotoCoreError, ClientError

from _common import (EXIT_NEGATIVE, EXIT_OK, MARKETPLACE_REGION, add_common_args, aws_error_text, client,
                     fail_error, find_product, finish, load_catalog, make_session, product_choices,
                     resolve_region, say)
from endpoint_status import describe
from resolve_model_package_arn import list_versions, listing_view_arns

VERSION_DATE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})")


def version_date(title: str | None) -> str | None:
    m = VERSION_DATE.match(title or "")
    return m.group(1) if m else None


def instance_types_in_use(variant: dict) -> list[str]:
    if variant.get("InstancePools"):
        return [p["InstanceType"] for p in variant["InstancePools"] if p.get("InstanceType")]
    return [variant["InstanceType"]] if variant.get("InstanceType") else []


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", help="endpoint name")
    add_common_args(p)
    p.add_argument("--product", default=None,
                   help="catalog slug or prod-… id of the endpoint's product (skips the search across listings)")
    args = p.parse_args()

    session = make_session(args)
    region = resolve_region(args, session)
    sm = client(session, "sagemaker", region=region, fips=args.fips)
    disc = client(session, "marketplace-discovery", region=MARKETPLACE_REGION, fips=args.fips)

    try:
        info = describe(sm, args.name)
    except (ClientError, BotoCoreError) as e:
        fail_error(f"DescribeEndpoint failed for {args.name} in {region}", e)
    arn = (info.get("model") or {}).get("model_package_arn")
    result: dict = {"endpoint_name": args.name, "region": region, "endpoint_status": info.get("status"),
                    "deployed_model_package_arn": arn, "status": "unknown", "newer_versions": [], "notes": []}
    if not arn:
        result["notes"].append("The endpoint's model has no ModelPackageName (not a Marketplace model package, "
                               f"or DescribeModel failed: {(info.get('model') or {}).get('error')}).")
        say(result["notes"][-1])
        return finish(args, result, EXIT_NEGATIVE)
    say(f"{args.name} ({info.get('status')}) runs {arn}")

    catalog = load_catalog()
    if args.product:
        prod = find_product(catalog, args.product)
        if prod is None:
            fail_error(f"unknown product {args.product!r}. Known: {product_choices(catalog)}")
        products = [prod]
    else:
        seen, products = set(), []
        for q in catalog["products"]:
            if q["product_id"] not in seen:
                seen.add(q["product_id"])
                products.append(q)

    # find the listing + version that owns the deployed ARN -------------------
    match = None
    for prod in products:
        pid = prod["product_id"]
        try:
            versions = list_versions(disc, pid)
            arns = listing_view_arns(session, pid, args.fips)
        except (ClientError, BotoCoreError) as e:
            result["notes"].append(f"{pid}: ListFulfillmentOptions failed: {aws_error_text(e)}")
            continue
        except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
            result["notes"].append(f"{pid}: ARN lookup failed ({type(e).__name__}: {e}); "
                                   "the console shows the same ARNs (resolve_model_package_arn.py prints the steps).")
            continue
        for v in versions:
            v["model_package_arns_by_region"] = arns.get(v["fulfillment_option_id"], {})
        for v in versions:
            if v["model_package_arns_by_region"].get(region) == arn:
                match = (prod, versions, v)
                break
        if match:
            break
    if not match:
        result["notes"].append(
            "The deployed ARN matches no version of the listings searched. It may belong to a withdrawn "
            "version or a private offer, or the ARN lookup failed (see other notes). List the versions with "
            "resolve_model_package_arn.py <product> --region " + region + " --list-versions and compare by hand.")
        for n in result["notes"]:
            say(f"note: {n}")
        return finish(args, result, EXIT_NEGATIVE)

    prod, versions, current = match
    cur_date = version_date(current["version"])
    result.update(product=prod["slug"], product_id=prod["product_id"],
                  deployed_version=current["version"], deployed_version_date=cur_date)
    say(f"deployed version: {current['version']}   ({prod['listing_name']})")

    # newer versions with the same language set --------------------------------
    used = instance_types_in_use(info.get("variant") or {})
    candidates = []
    for v in versions:
        if v is current or v["languages"] != current["languages"]:
            continue
        d = version_date(v["version"])
        if cur_date and d and d <= cur_date:
            continue
        if not (cur_date and d):
            result["notes"].append(f"Could not order {v['version']!r} against the deployed version by date; "
                                   "listed because it has the same languages.")
        new_arn = v["model_package_arns_by_region"].get(region)
        if not new_arn:
            result["notes"].append(f"{v['version']!r} has no ModelPackage in {region}.")
            continue
        entry = {"version": v["version"], "date": d, "languages": v["languages"],
                 "release_notes": v.get("release_notes"), "model_package_arn": new_arn,
                 "recommended_realtime_instance_type": v.get("recommended_realtime_instance_type")}
        try:
            dm = sm.describe_model_package(ModelPackageName=new_arn)
            supported = (dm.get("InferenceSpecification") or {}).get("SupportedRealtimeInferenceInstanceTypes", [])
            entry.update(verified=True, supported_realtime_instance_types=supported,
                         supports_instance_types_in_use=all(t in supported for t in used) if used else None)
        except (ClientError, BotoCoreError) as e:
            entry.update(verified=False, verify_error=aws_error_text(e))
        candidates.append(entry)
    candidates.sort(key=lambda c: c["date"] or "", reverse=True)
    result["newer_versions"] = candidates
    result["instance_types_in_use"] = used

    if not candidates:
        result["status"] = "up_to_date"
        say("up to date: no newer version with the same languages in this region.")
        result["next_step"] = ("The deployed version is the newest for its language set; a newer package is not "
                               "a lever here. Continue with references/troubleshooting.md.")
        for n in result["notes"]:
            say(f"note: {n}")
        return finish(args, result, EXIT_OK)

    result["status"] = "newer_available"
    best = candidates[0]
    for c in candidates:
        flag = ""
        if c.get("supports_instance_types_in_use") is False:
            flag = f"   (does NOT list {', '.join(used)} as supported)"
        say(f"newer: {c['version']}{flag}")
        if c.get("release_notes"):
            say(f"       release notes: {str(c['release_notes'])[:300]}")
    result["next_step"] = (
        f"uv run scripts/update_endpoint.py {args.name} --region {region} "
        f"--model-package-arn {best['model_package_arn']} --yes   # after the person confirms; "
        "blue/green, needs quota for both fleets briefly. Re-test with invoke_test.py afterwards.")
    say(f"next: {result['next_step']}")
    for n in result["notes"]:
        say(f"note: {n}")
    return finish(args, result, EXIT_OK)


if __name__ == "__main__":
    sys.exit(main())
