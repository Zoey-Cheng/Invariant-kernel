# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CLI entrypoint for ``python -m tools.bench_comm_3d``."""

import sys

from tools.bench_comm_3d.runner import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
