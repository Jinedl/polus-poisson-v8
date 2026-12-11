import glob
import json
import os
import sys


def parse_file(path):
    result = None
    decomp = None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("RESULT"):
                result = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
            elif line.startswith("DECOMP"):
                decomp = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
    return result, decomp


def add(groups, key, result, decomp, path):
    g = groups.setdefault(key, {"times": [], "iters": set(), "rnorm": None, "J": None, "decomp": None, "files": []})
    g["times"].append(float(result["time"]))
    g["iters"].add(int(result["iters"]))
    g["rnorm"] = float(result["rnorm"])
    g["J"] = float(result["J"])
    g["decomp"] = decomp or g["decomp"]
    g["files"].append(path)


def main():
    args = sys.argv[1:]
    out = os.path.join("out", "results.json")
    if args and args[-1].endswith(".json"):
        out = args.pop()
    dirs = args or ["logs"]
    groups = {}
    owner = {}
    bad = []
    for prio, logs in enumerate(dirs):
        for path in sorted(glob.glob(os.path.join(logs, "*.out"))):
            result, decomp = parse_file(path)
            if result is None:
                bad.append(path)
                continue
            key = (result["code"], int(result["M"]), int(result["N"]), int(result["procs"]), int(result["threads"]))
            if owner.get(key, prio) < prio:
                groups.pop(key, None)
            owner[key] = prio
            add(groups, key, result, decomp, path)
    records = []
    for (code, M, N, P, T), g in sorted(groups.items()):
        times = sorted(g["times"])
        if len(g["iters"]) != 1:
            print(f"warning: different iteration counts for {code} {M}x{N} P={P} T={T}: {sorted(g['iters'])}")
        records.append({
            "code": code, "M": M, "N": N, "procs": P, "threads": T,
            "iters": max(g["iters"]), "times": g["times"], "tmin": times[0], "tmed": times[len(times) // 2],
            "rnorm": g["rnorm"], "J": g["J"], "decomp": g["decomp"],
        })
        d = g["decomp"]
        if d and (d.get("diff_ok") != "1" or d.get("ratio_ok") != "1"):
            print(f"warning: decomposition conditions not met for {code} {M}x{N} P={P}: {d}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(records, f, indent=1)
    print(f"{len(records)} configurations from {sum(len(g['files']) for g in groups.values())} log files -> {out}")
    for p in bad:
        print(f"warning: no RESULT line in {p} (job failed or not finished yet)")
    by_grid = {}
    for r in records:
        by_grid.setdefault((r["M"], r["N"]), set()).add(r["iters"])
    for grid, its in sorted(by_grid.items()):
        if len(its) != 1:
            print(f"warning: grid {grid[0]}x{grid[1]} has different iteration counts across versions: {sorted(its)}")


if __name__ == "__main__":
    main()
