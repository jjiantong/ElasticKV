"""Aggregate ElasticKV visible-pair counters over server busy intervals."""

import argparse
import json
import re
from pathlib import Path

EXPOSURE_METRIC = "post_fix_global_visible_pair_ratio_v1"
EXPOSURE_RE = re.compile(
    r"\bglobal_base_visible_pairs=(\d+)\s+global_total_visible_pairs=(\d+)(?=\s|$)"
)


def parse_exposure(text: str) -> dict:
    # Never consume legacy ratios or average printed interval ratios.
    raw = [line for line in text.splitlines() if "[ElasticKV][QualityExposure]" in line]
    counts = []
    for line in raw:
        match = EXPOSURE_RE.search(line)
        if match is None:
            raise ValueError("malformed canonical QualityExposure summary")
        base, total = map(int, match.groups())
        if base > total:
            raise ValueError("BASE-visible pairs exceed total-visible pairs")
        counts.append((base, total))
    base, total = sum(c[0] for c in counts), sum(c[1] for c in counts)
    if not counts or total <= 0:
        raise ValueError("missing canonical exposure or nonpositive denominator")
    return {
        "exposure_metric": EXPOSURE_METRIC,
        "base_visible_pairs": base,
        "total_visible_pairs": total,
        "base_ratio": base / total,
        "canonical_base_exposure_pct": 100 * base / total,
        "summary_count": len(counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server_log", type=Path)
    args = parser.parse_args()
    try:
        counts = parse_exposure(args.server_log.read_text(errors="replace"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
