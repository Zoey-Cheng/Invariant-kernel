# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CLI entry point for `python -m tools.kernel_sol_opt`."""
from __future__ import annotations

import sys

from tools.kernel_sol_opt.cli import main

if __name__ == "__main__":
    sys.exit(main())
