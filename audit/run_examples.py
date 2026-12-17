"""Exercise the public simulator and grader. Run from the root with -m audit.run_examples."""

from server.grader import grade_episode
from server.scenarios import generate_scenario
from server.simulator import Simulator


TIERS = ("easy", "medium", "hard")
# A memorable public example chosen before running any of the three cases.
EXAMPLE = int.from_bytes(b"SevZero", "big")


def blind(services, menu, tried):
    """Pick a repair using visible status, error rates and the legal action menu."""
    allowed = {item["action_type"]: item["valid_targets"] for item in menu}
    for target in allowed.get("rollback_service", []):
        if ("rollback_service", target) not in tried:
            return "rollback_service", {"service_id": target}

    for svc in sorted(services, key=lambda item: -item["error_rate"]):
        if svc["status"] == "healthy":
            continue
        target = svc["id"]
        for action in ("clear_cache", "tune_config", "restart_service"):
            if target not in allowed.get(action, []) or (action, target) in tried:
                continue
            if action == "clear_cache":
                return action, {"cache_name": target}
            if action == "tune_config":
                # Deliberately generic values. An attempted change can fail.
                return action, {"service_id": target, "key": "", "value": "x"}
            return action, {"service_id": target}
    return "noop", {}


def run(tier, policy):
    if policy not in ("idle", "blind"):
        raise ValueError(policy)
    scenario = generate_scenario(EXAMPLE, tier)
    sim = Simulator()
    sim.reset(EXAMPLE, tier, scenario.failure_specs, scenario.max_steps)
    tried, trace = set(), []
    while not sim.terminated:
        action, params = "noop", {}
        if policy == "blind":
            action, params = blind(sim.get_service_observations(), sim.get_legal_actions(), tried)
        if action != "noop":
            target = params.get("service_id", params.get("cache_name"))
            tried.add((action, target))
        trace.append((action, params))
        sim.step(action, params)

    grade = grade_episode(sim.get_slo_score(), sim.tick, sim.max_steps, sim.actions_taken,
                          sim.terminated, sim.termination_reason)
    return grade, trace


def main():
    print("Three public examples only | full action history")
    print("Tier    Policy   Grade    End       Steps  Repair attempts")
    for tier in TIERS:
        for policy in ("idle", "blind"):
            grade, trace = run(tier, policy)
            attempts = sum(action != "noop" for action, _ in trace)
            reason = grade.details["termination_reason"]
            print(f"{tier:7} {policy:7}  {grade.score:.4f}   {reason:8}  {len(trace):5}  {attempts:3}")


if __name__ == "__main__":
    main()
