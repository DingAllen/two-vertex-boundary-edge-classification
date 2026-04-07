import csv
import gzip
import json
import sys
from pathlib import Path

import networkx as nx

from reachability import has_new_terminal_edge


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def read_csv_gz(path):
    with gzip.open(path, "rt") as f:
        return list(csv.DictReader(f))


def weighted_totals(rows):
    out = {}
    for row in rows:
        t = int(row["n_terminals"])
        w = int(row.get("global_multiplicity", "1") or "1")
        block = out.setdefault(t, {"motifs": 0, "actual_failures": 0, "predicted_failures": 0, "mismatches": 0})
        block["motifs"] += w
        block["actual_failures"] += w * int(row["actual_obstruction"])
        block["predicted_failures"] += w * int(row["predicted_obstruction"])
        block["mismatches"] += w * (1 - int(row["matches_classification"]))
    return out


def make_graph(edges, n):
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return graph


def verify_examples():
    positive = make_graph(
        [(0, 1), (0, 7), (1, 6), (2, 6), (2, 7), (3, 6), (3, 7), (4, 6), (4, 7), (5, 6), (5, 7)],
        8,
    )
    obstruction = make_graph(
        [(0, 1), (0, 7), (1, 6), (2, 6), (2, 7), (3, 6), (3, 7), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4), (4, 5)],
        8,
    )
    c_layer = make_graph(
        [(0, 1), (0, 6), (1, 5), (2, 5), (2, 6), (0, 2), (1, 2), (2, 3), (2, 4), (0, 3), (1, 3), (0, 4), (1, 4)],
        7,
    )
    return {
        "positive_example_support": has_new_terminal_edge(positive, (0, 1, 2, 3, 4, 5)),
        "obstruction_example_support": has_new_terminal_edge(obstruction, (0, 1, 2, 3, 4, 5)),
        "c_layer_obstruction_support": has_new_terminal_edge(c_layer, (0, 1, 2, 3, 4)),
    }


def main():
    validation = read_csv(DATA / "validation_summary.csv")
    layer_totals = read_csv(DATA / "layer_totals.csv")
    low_base = read_csv(DATA / "low_terminal_base.csv")
    stable = read_csv(DATA / "stable_family_counts.csv")
    reps_6 = read_csv_gz(DATA / "representatives_up_to_6.csv.gz")
    reps_8 = read_csv_gz(DATA / "representatives_8.csv.gz")

    validation_map = {int(row["n_terminals"]): row for row in validation}
    layer_map = {int(row["n_terminals"]): row for row in layer_totals}
    rep_totals = weighted_totals(reps_6)
    rep_totals.update(weighted_totals(reps_8))

    checks = {}
    checks["low_terminal_sum"] = sum(int(row["total"]) for row in low_base)
    checks["low_terminal_sum_matches_layers"] = checks["low_terminal_sum"] == sum(int(layer_map[t]["obstructions"]) for t in [2, 3, 4, 5])
    checks["stable_family_layers"] = {int(row["n_terminals"]): int(row["obstructions"]) for row in stable}
    checks["validation_zero_mismatches"] = all(int(row["mismatches"]) == 0 for row in validation)
    checks["representative_totals"] = {t: rep_totals[t] for t in sorted(rep_totals)}
    checks["representative_totals_match_validation"] = all(
        rep_totals[t]["motifs"] == int(validation_map[t]["motifs"])
        and rep_totals[t]["actual_failures"] == int(validation_map[t]["actual_failures"])
        and rep_totals[t]["predicted_failures"] == int(validation_map[t]["predicted_failures"])
        and rep_totals[t]["mismatches"] == int(validation_map[t]["mismatches"])
        for t in rep_totals
    )
    checks["examples"] = verify_examples()

    ok = (
        checks["low_terminal_sum"] == 1984
        and checks["low_terminal_sum_matches_layers"]
        and checks["validation_zero_mismatches"]
        and checks["representative_totals_match_validation"]
        and checks["stable_family_layers"] == {6: 9960, 7: 338940, 8: 19253696}
        and checks["examples"] == {
            "positive_example_support": True,
            "obstruction_example_support": False,
            "c_layer_obstruction_support": False,
        }
    )

    print(json.dumps(checks, indent=2, sort_keys=True))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
