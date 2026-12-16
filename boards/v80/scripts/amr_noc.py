"""Carry the implemented AMR routes into Vivado's block-design NoC solution."""
import argparse
import json
from pathlib import Path


def path_key(path):
    return path["From"], path["To"], path["Port"], path["Phase"]


def block_names(implemented, block):
    # The implementation adds hierarchy above and below each BD instance.
    names = {path[end] for path in block["Paths"] for end in ("From", "To")}
    result = {}
    for path in implemented["Paths"]:
        for end in ("From", "To"):
            name = path[end]
            if name not in result:
                matches = [short for short in names if f"/{short}/" in f"/{name}/"]
                if len(matches) != 1:
                    raise ValueError(f"{name}: expected one BD endpoint, found {matches}")
                result[name] = matches[0]
    return result


def apply_routes(implemented, block):
    names = block_names(implemented, block)
    block_paths = {path_key(p): p for p in block["Paths"]}
    if len(block_paths) != len(block["Paths"]) or len(block_paths) != len(implemented["Paths"]):
        raise ValueError("AMR routed and block-design paths differ")
    matched = set()
    for p in implemented["Paths"]:
        key = names[p["From"]], names[p["To"]], p["Port"], p["Phase"]
        dest = block_paths[key]
        if key in matched or any(dest[k] != p[k] for k in ("ReadTC", "WriteTC", "ReadBW", "WriteBW")):
            raise ValueError(f"AMR path or traffic mismatch at {key}")
        matched.add(key)
        nets = {n["CommType"]: n for n in p["Nets"]}
        if len(nets) != len(p["Nets"]) or set(nets) != {n["CommType"] for n in dest["Nets"]}:
            raise ValueError(f"AMR transactions differ at {key}")
        dest["Nets"] = [nets[n["CommType"]] for n in dest["Nets"]]
        dest.update(PathLocked=True, FromLocked=True, ToLocked=True)
    block["Components"] = implemented["Components"]
    return block


def verify_routes(reference, candidate):
    # BD exports and routed checkpoints use different instance hierarchies.
    # Vivado records the same design interface name in both.
    def design_paths(solution):
        names = {x["Name"]: x["DesignName"] for x in solution["LogicalInstances"]}
        result = {}
        for p in solution["Paths"]:
            key = names[p["From"]], names[p["To"]], p["Port"], p["Phase"]
            if key in result:
                raise ValueError(f"duplicate NoC path {key}")
            result[key] = p
        return result

    initial = design_paths(reference)
    current = design_paths(candidate)
    if {k for k, p in initial.items() if p["InitialBoot"]} != {k for k, p in current.items() if p["InitialBoot"]}:
        raise ValueError("initial boot path sets differ")
    endpoints = set()
    count = 0
    for key, p in initial.items():
        q = current[key]
        nets = {n["CommType"]: n for n in q["Nets"]}
        if set(nets) != {n["CommType"] for n in p["Nets"]}:
            raise ValueError(f"{key}: NoC transactions differ from AMR")
        for n in p["Nets"]:
            other = nets[n["CommType"]]
            if any(n[k] != other[k] for k in ("PhyInstanceStart", "PhyInstanceEnd", "VC", "Connections")):
                raise ValueError(f"{key} {n['CommType']}: physical route differs from AMR")
            endpoints.update((n["PhyInstanceStart"], n["PhyInstanceEnd"]))
            count += 1
    old, new = ({c["Name"]: c["DestId"] for c in d["Components"]} for d in (reference, candidate))
    for endpoint in endpoints:
        if old[endpoint] != new[endpoint]:
            raise ValueError(f"{endpoint}: destination ID differs from AMR")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("seed", "verify"))
    parser.add_argument("reference", type=Path)
    parser.add_argument("solution", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    solution = json.loads(args.solution.read_text())
    if args.operation == "seed":
        if args.output is None:
            parser.error("seed needs an output path")
        args.output.write_text(json.dumps(apply_routes(reference, solution)))
    else:
        print(f"Verified {verify_routes(reference, solution)} AMR NoC routes and their endpoint IDs")
