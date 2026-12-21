#!/usr/bin/env python3
"""CLI tool to validate, query, and render the HSIC + OpenFHE Knowledge Graph."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

GRAPH_PATH = Path(__file__).parent / "knowledge_graph.json"
MERMAID_PATH = Path(__file__).parent / "knowledge_graph.mmd"

TYPE_STYLES = {
    "Goal": ("#e3f2fd", "#0d47a1"),
    "Engine": ("#f3e5f5", "#4a148c"),
    "Method": ("#e8f5e9", "#1b5e20"),
    "Standard": ("#fff3e0", "#e65100"),
    "Pitfall": ("#ffebee", "#b71c1c"),
    "Dataset": ("#e0f7fa", "#006064"),
    "Model": ("#ede7f6", "#311b92"),
    "Infra": ("#eceff1", "#37474f"),
    "Experiment": ("#fffde7", "#f57f17"),
    "Concept": ("#f1f8e9", "#33691e"),
}


def load_graph():
    with open(GRAPH_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_graph(data):
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    allowed_types = set(data.get("node_types", []))
    ids = set()
    errors = []

    for n in nodes:
        nid = n.get("id")
        if not nid:
            errors.append(f"Node missing id: {n}")
            continue
        if nid in ids:
            errors.append(f"Duplicate node id: {nid}")
        ids.add(nid)
        if allowed_types and n.get("type") not in allowed_types:
            errors.append(f"Node {nid} has unknown type: {n.get('type')}")

    connected = set()
    for e in edges:
        src, dst = e.get("source"), e.get("target")
        if src not in ids:
            errors.append(f"Edge references missing source: {src}")
        if dst not in ids:
            errors.append(f"Edge references missing target: {dst}")
        if not e.get("relation"):
            errors.append(f"Edge missing relation: {e}")
        connected.add(src)
        connected.add(dst)

    orphans = sorted(ids - connected)
    return errors, orphans


def render_mermaid(data):
    lines = ["flowchart LR"]
    by_type = defaultdict(list)
    for n in data["nodes"]:
        by_type[n["type"]].append(n)

    for ntype, nlist in by_type.items():
        lines.append(f'    subgraph {ntype}["{ntype}"]')
        for n in nlist:
            safe_label = n["label"].replace('"', "'")
            lines.append(f'        {n["id"]}["{safe_label}"]')
        lines.append("    end")

    lines.append("")
    for e in data["edges"]:
        lines.append(f'    {e["source"]} -->|{e["relation"]}| {e["target"]}')

    lines.append("")
    for n in data["nodes"]:
        fill, stroke = TYPE_STYLES.get(n["type"], ("#ffffff", "#333333"))
        lines.append(f"    style {n['id']} fill:{fill},stroke:{stroke},stroke-width:1.5px")

    MERMAID_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_validate(args):
    data = load_graph()
    errors, orphans = validate_graph(data)
    type_counts = Counter(n["type"] for n in data["nodes"])
    print(f"Nodes: {len(data['nodes'])} | Edges: {len(data['edges'])}")
    print("By type:", dict(type_counts))
    if orphans:
        print("Warning - orphan nodes:", orphans)
    if errors:
        print("ERRORS:")
        for err in errors:
            print(" -", err)
        raise SystemExit(1)
    print("Knowledge Graph validation PASSED.")
    if args.render:
        render_mermaid(data)
        print(f"Rendered Mermaid graph to {MERMAID_PATH}")


def cmd_query(args):
    data = load_graph()
    nodes_by_id = {n["id"]: n for n in data["nodes"]}
    q = args.term.lower()
    matches = [
        n for n in data["nodes"]
        if q in n["id"].lower() or q in n["label"].lower() or q in n.get("summary", "").lower() or q == n["type"].lower()
    ]
    if not matches:
        print(f"No nodes matching '{args.term}'.")
        return
    for n in matches:
        print(f"\n[{n['type']}] {n['id']} — {n['label']} (status={n.get('status')})")
        print(f"  Summary: {n.get('summary')}")
        out_edges = [e for e in data["edges"] if e["source"] == n["id"]]
        in_edges = [e for e in data["edges"] if e["target"] == n["id"]]
        for e in out_edges:
            print(f"  --> ({e['relation']}) {e['target']} [{nodes_by_id[e['target']]['label']}]")
        for e in in_edges:
            print(f"  <-- ({e['relation']}) {e['source']} [{nodes_by_id[e['source']]['label']}]")


def main():
    parser = argparse.ArgumentParser(description="HSIC + OpenFHE Knowledge Graph CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate graph integrity")
    p_val.add_argument("--render", action="store_true", help="Render knowledge_graph.mmd")
    p_val.set_defaults(func=cmd_validate)

    p_q = sub.add_parser("query", help="Search nodes and inspect 1-hop neighborhood")
    p_q.add_argument("term", help="Search term or node type")
    p_q.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
