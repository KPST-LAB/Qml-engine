#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# Starts the web UI server in the foreground. Options: --port N --host H --config FILE --verbose
# --admin-password-file FILE (first start only); --reset-password USER [--password-file FILE] sets a password and exits
cd "$(dirname "$0")" && exec python3 server/app.py "$@"
