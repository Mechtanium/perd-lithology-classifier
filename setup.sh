#!/usr/bin/env bash
# LightGBM needs the OpenMP runtime, which slim images lack.
set -euo pipefail
apt-get update
apt-get install -y --no-install-recommends libgomp1
rm -rf /var/lib/apt/lists/*
