"""Recalculate the score audit and the illustrative pair. Python standard library."""

import json
from pathlib import Path
from statistics import mean


def load():
    page = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    start = '<script id="evidence" type="application/json">'
    return json.loads(page.split(start, 1)[1].split("</script>", 1)[0])


def headroom(row):
    """The ratio of differences in tier totals equals the ratio using tier means."""
    gap = row["oracle"] - row["idle"]
    if gap <= 0:
        raise ValueError("No positive reference gap")
    return (row["blind"] - row["idle"]) / gap


def evaluate(example, choices, inspect):
    """Return healthy services at the deadline and total illustrative cost."""
    times = [world[choice] for world, choice in zip(example["worlds"], choices, strict=True)]
    healthy = sum(t <= example["horizon"] for t in times)
    return healthy, sum(times) + len(times) * example["check"] * inspect


def main():
    data = load()
    replay = data["replay"]
    print(f"Score ties {replay['ties']}/{replay['cases']}, "
          f"changed action sequences {replay['different_actions']}/{replay['cases']}")
    for row in data["tiers"]:
        print(f"{row['name']:6}  gap captured {headroom(row):.2%}  "
              f"resolved {row['resolved']}/{row['cases']}")
    print(f"Equal-tier mean across {sum(r['cases'] for r in data['tiers'])} cases: "
          f"{mean(map(headroom, data['tiers'])):.2%}")

    example = data["example"]
    informed = ["rollback" if w["current"] > w["previous"] else "wait"
                for w in example["worlds"]]
    for label, decisions, inspect in [("Roll back both", ["rollback"] * 2, False),
                                      ("Wait on both", ["wait"] * 2, False),
                                      ("Check versions", informed, True)]:
        healthy, cost = evaluate(example, decisions, inspect)
        print(f"Illustration | {label:14}  healthy {healthy}/2  cost {cost}")


if __name__ == "__main__":
    main()
