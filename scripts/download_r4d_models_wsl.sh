#!/usr/bin/env bash
set -euo pipefail
cat >&2 <<'NOTICE'
Kitav Lab: R4d/A1/R3h weights are not publicly released. The official HeOCR
release notes say they are held in private storage; old Zenodo DOIs are
archival references. This script intentionally will not run kraken get.
If you have an authorized local copy, place it in models/r4d; lab.py doctor
will verify file size and SHA-256. Public alternatives are documented in
kitav_engine/public_kraken_baselines.json.
NOTICE
exit 4
