#!/usr/bin/env python3
"""Verify files without loading any models (standard library only)."""
import argparse
import json
from hallassess.assets import validate_checkpoints, verify_inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--sha256", action="store_true", help="Read all files and verify SHA-256")
    parser.add_argument("--part", choices=["all", "data", "checkpoints"], default="all")
    args = parser.parse_args()
    results = {}
    if args.part in ("all", "checkpoints"):
        validate_checkpoints(args.assets)
        results["checkpoints"] = verify_inventory(args.assets, "CHECKSUMS_CHECKPOINTS.csv", args.sha256)
    if args.part in ("all", "data"):
        results["data"] = verify_inventory(args.assets, "CHECKSUMS_DATA.csv", args.sha256)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
