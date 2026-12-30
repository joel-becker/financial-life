import threading

import numpy as np
import squigglepy as sq

from models.personal_finance import PersonalFinanceModel

# Upper ends of the app's sliders, so advice stays within what they offer
MAX_CONSUMPTION_FRACTION = 2.0
MAX_RETIREMENT_CONTRIBUTION_RATE = 0.5

# The model draws from global random generators that every browser session
# shares. Without the lock, two sessions running at once mix up their draws.
_simulation_lock = threading.Lock()


class PlanRunsOutOfMoneyError(Exception):
    pass


def run_simulation(params, seed=0):
    """The same params always give the same paths, and different plans share their
    random draws, so differences come from the plan and not from sampling noise."""
    with _simulation_lock:
        np.random.seed(seed)
        sq.set_seed(seed)
        model = PersonalFinanceModel(params)
        model.simulate()
    return model.get_results()


def certainty_equivalent(consumption, risk_aversion):
    """The steady yearly spending worth as much as these uncertain paths, where
    risk_aversion is the CRRA parameter (0 is linear utility, 1 is log)."""
    if risk_aversion > 0 and np.any(consumption <= 0):
        return 0.0
    if risk_aversion == 1:
        return np.exp(np.mean(np.log(consumption)))
    return np.mean(consumption ** (1.0 - risk_aversion)) ** (1 / (1 - risk_aversion))


def tilt_towards_asset(weights, asset):
    """Give one asset 0.1 more, taken evenly from the others."""
    tilted = np.array(weights, dtype=float)
    others = np.arange(len(tilted)) != asset
    tilted[asset] += 0.1
    tilted[others] -= 0.1 / max(others.sum(), 1)
    tilted = np.maximum(tilted, 0)
    return tilted / tilted.sum()


def small_changes(plan):
    """List (parameter, changed params) for each small change to test."""
    changes = []
    for parameter, step, upper_limit in [
        ("wealth_fraction_consumed_before_retirement", 0.1, MAX_CONSUMPTION_FRACTION),
        ("wealth_fraction_consumed_after_retirement", 0.1, MAX_CONSUMPTION_FRACTION),
        ("retirement_contribution_rate", 0.05, MAX_RETIREMENT_CONTRIBUTION_RATE),
    ]:
        for new_value in (plan[parameter] - step, plan[parameter] + step):
            new_value = float(np.clip(new_value, 0, upper_limit))
            changes.append((parameter, {parameter: new_value}))

    for asset in range(len(plan["portfolio_weights"])):
        new_weights = tilt_towards_asset(plan["portfolio_weights"], asset)
        changes.append(("portfolio_weights", {"portfolio_weights": new_weights}))

    # The app's retirement age sets both when work stops and when benefits are
    # claimed. Someone already retired (a negative number) can't change it.
    years_until_retirement = plan["years_until_retirement"]
    if years_until_retirement >= 0:
        for step in (-2, 2):
            new_years = max(years_until_retirement + step, 0)
            new_claim_age = plan["claim_age"] + new_years - years_until_retirement
            changes.append((
                "claim_age",
                {"claim_age": new_claim_age, "years_until_retirement": new_years},
            ))
    return changes


def marginal_change_analysis(plan, risk_aversion):
    """How much better or worse off each small change leaves you, as a % change in
    certainty-equivalent spending. Changes that make no difference are left out."""
    def value_of(params):
        return certainty_equivalent(run_simulation(params)["consumption"], risk_aversion)

    current_value = value_of(plan)
    if current_value == 0:
        raise PlanRunsOutOfMoneyError

    results = []
    for parameter, changed_params in small_changes(plan):
        new_value = value_of({**plan, **changed_params})
        if new_value != current_value:
            results.append({
                "parameter": parameter,
                "old_value": plan[parameter],
                "new_value": changed_params[parameter],
                "percent_improvement": (new_value / current_value - 1) * 100,
            })
    return sorted(results, key=lambda x: abs(x["percent_improvement"]), reverse=True)


def describe_change(change, asset_names):
    parameter, old, new = change["parameter"], change["old_value"], change["new_value"]
    if parameter == "portfolio_weights":
        mix = ", ".join(f"{name} {w:.1%}" for name, w in zip(asset_names, new, strict=True))
        return f"Change your portfolio to {mix}."

    direction = "Increase" if new > old else "Decrease"
    if parameter == "claim_age":
        return f"{direction} your retirement age from {old} to {new}."
    if parameter == "retirement_contribution_rate":
        return f"{direction} your retirement contribution rate from {old:.0%} to {new:.0%}."
    period = parameter.removeprefix("wealth_fraction_consumed_").replace("_", " ")
    return (
        f"{direction} the fraction of annualized wealth you consume "
        f"{period} from {old:.2f} to {new:.2f}."
    )


# Helper function to convert risk aversion option to numerical value
def get_risk_aversion(option):
    if option == 'Low':
        return 0  # Linear utility (risk-neutral)
    elif option == 'Medium':
        return 1  # Log utility
    elif option == 'High':
        return 3  # High risk aversion
    else:
        raise ValueError("Invalid risk aversion option. Choose 'Low', 'Medium', or 'High'.")
