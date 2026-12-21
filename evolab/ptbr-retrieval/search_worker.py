"""python -I search_worker.py CANDIDATE COLLECTIONS_DIR -> prints RESULT {json}

Builds the candidate's Engine on each collection and runs its queries, a few collections at a
time. It is given documents and queries only, never the judgments. Seconds are CPU time.
"""

import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

PROCESSES = max(1, min(3, (os.cpu_count() or 2) // 2))


def run_collection(job: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    candidate, path = job
    spec = importlib.util.spec_from_file_location("candidate", candidate)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {candidate}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    start = time.process_time()
    engine = module.Engine([(title, text) for title, text in data["docs"]])
    built = time.process_time()
    ranked = [[int(d) for d in list(engine.search(q))[:100]] for q in data["queries"]]
    end = time.process_time()
    return Path(path).stem, {"ranked": ranked, "build": built - start, "search": end - built}


def main() -> None:
    candidate, folder = sys.argv[1:3]
    paths = sorted(Path(folder).glob("*.json"), key=lambda p: -p.stat().st_size)
    with ProcessPoolExecutor(PROCESSES) as pool:
        try:
            results = dict(pool.map(run_collection, [(candidate, str(p)) for p in paths]))
        except Exception as exc:
            sys.stderr.write(str(exc.__cause__ or exc).strip().strip('"').strip() + "\n")
            pool.shutdown(cancel_futures=True)
            raise SystemExit(1) from None
    print("RESULT " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
