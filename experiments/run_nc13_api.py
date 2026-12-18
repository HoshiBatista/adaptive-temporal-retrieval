"""Independent frozen NC12 deployment workload, without the failed external gate."""

import json
import sys
from pathlib import Path

import run_nc12_api as previous


def configure():
    previous.configure()
    bench = previous.bench
    bench.ROOT = Path("artifacts/nc13_api_v1")
    bench.EXPORT = Path("experiments/results/nc13_api_v1.json")
    bench.ENTRYPOINT = Path(__file__)
    bench.PROTOCOL = Path("docs/nc13_protocol.md")
    bench.REQUIRE_EXTERNAL = False
    return bench


if __name__ == "__main__":
    configured = configure()
    if sys.argv[1:] == ["--serve"]:
        configured.serve()
    elif sys.argv[1:] == ["--verify"]:
        print(configured.verify_saved(json.loads(configured.EXPORT.read_text())))
    else:
        configured.main()
        previous.analyze()
