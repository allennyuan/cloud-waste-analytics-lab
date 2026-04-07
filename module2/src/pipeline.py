"""
End-to-end analytics pipeline for INDENG 243 Module 2.

Story:
1) Define "cloud waste" as extra active machine time caused by poor packing.
2) Predict VM lifetime from request-time features.
3) Use that lifetime score to reorder short arrival windows before packing.
4) Translate machine-time savings into energy, emissions, and cost scenarios.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split


DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "packing_trace_zone_a_v1.sqlite"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
RANDOM_STATE = 42
RESOURCE_KEYS = ("core", "memory", "ssd", "nic")

FEATURE_COLS = [
    "priority",
    "core_avg",
    "memory_avg",
    "ssd_avg",
    "nic_avg",
    "start_hour",
    "start_dayofweek",
    "tenant_vm_count_log",
    "vmtype_popularity_log",
]


@dataclass(frozen=True)
class ImpactScenario:
    name: str
    idle_power_w: float
    peak_power_w: float
    pue: float
    grid_kgco2e_per_kwh: float
    electricity_usd_per_kwh: float


IMPACT_SCENARIOS = {
    "low": ImpactScenario(
        name="low",
        idle_power_w=180.0,
        peak_power_w=420.0,
        pue=1.15,
        grid_kgco2e_per_kwh=0.20,
        electricity_usd_per_kwh=0.07,
    ),
    "base": ImpactScenario(
        name="base",
        idle_power_w=220.0,
        peak_power_w=500.0,
        pue=1.30,
        grid_kgco2e_per_kwh=0.38,
        electricity_usd_per_kwh=0.12,
    ),
    "high": ImpactScenario(
        name="high",
        idle_power_w=260.0,
        peak_power_w=650.0,
        pue=1.50,
        grid_kgco2e_per_kwh=0.55,
        electricity_usd_per_kwh=0.18,
    ),
}


def _summary(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "std": np.nan, "n": 0}
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "std": float(arr.std(ddof=0)),
        "n": int(arr.size),
    }


def _to_native(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    return _to_native(value)


def _write_json(path: Path, payload: Dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(payload), f, indent=2)


def connect_sqlite(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(str(db_path))


def build_dataset_summary(
    conn: sqlite3.Connection,
    db_path: Path,
    burst_threshold_days: float,
) -> Dict:
    total_vms = int(pd.read_sql_query("SELECT COUNT(*) AS n FROM vm", conn)["n"].iat[0])
    vmtype_rows = int(pd.read_sql_query("SELECT COUNT(*) AS n FROM vmType", conn)["n"].iat[0])
    unique_vmtypes = int(
        pd.read_sql_query("SELECT COUNT(DISTINCT vmTypeId) AS n FROM vm", conn)["n"].iat[0]
    )
    unique_tenants = int(
        pd.read_sql_query("SELECT COUNT(DISTINCT tenantId) AS n FROM vm", conn)["n"].iat[0]
    )
    valid_vms = int(
        pd.read_sql_query(
            """
            SELECT COUNT(*) AS n
            FROM vm
            WHERE endtime IS NOT NULL
              AND starttime >= 0
              AND (endtime - starttime) > 0
            """,
            conn,
        )["n"].iat[0]
    )
    censored_vms = int(
        pd.read_sql_query("SELECT COUNT(*) AS n FROM vm WHERE endtime IS NULL", conn)["n"].iat[0]
    )

    lifetime_stats = pd.read_sql_query(
        """
        WITH valid AS (
            SELECT (endtime - starttime) AS lifetime_days
            FROM vm
            WHERE endtime IS NOT NULL
              AND starttime >= 0
              AND (endtime - starttime) > 0
        )
        SELECT
            MIN(lifetime_days) AS min_lifetime,
            AVG(lifetime_days) AS mean_lifetime,
            MAX(lifetime_days) AS max_lifetime,
            SUM(CASE WHEN lifetime_days <= ? THEN 1 ELSE 0 END) AS under_1h,
            SUM(CASE WHEN lifetime_days > ? AND lifetime_days <= 1 THEN 1 ELSE 0 END) AS hour_to_day,
            SUM(CASE WHEN lifetime_days > 1 THEN 1 ELSE 0 END) AS over_1d
        FROM valid
        """,
        conn,
        params=[burst_threshold_days, burst_threshold_days],
    ).iloc[0]

    priority_burst = pd.read_sql_query(
        """
        WITH valid AS (
            SELECT priority, (endtime - starttime) AS lifetime_days
            FROM vm
            WHERE endtime IS NOT NULL
              AND starttime >= 0
              AND (endtime - starttime) > 0
        )
        SELECT priority, AVG(CASE WHEN lifetime_days <= ? THEN 1.0 ELSE 0.0 END) AS burst_share
        FROM valid
        GROUP BY priority
        ORDER BY priority
        """,
        conn,
        params=[burst_threshold_days],
    )

    priority_distribution = pd.read_sql_query(
        """
        SELECT priority, COUNT(*) AS n
        FROM vm
        GROUP BY priority
        ORDER BY priority
        """,
        conn,
    )

    under_1h = int(lifetime_stats["under_1h"])
    hour_to_day = int(lifetime_stats["hour_to_day"])
    over_1d = int(lifetime_stats["over_1d"])

    summary = {
        "source": {
            "dataset_name": "Azure Packing Trace V1 (zone_a)",
            "db_path": str(db_path),
            "reference": "AzureTracesForPacking2020.md",
        },
        "bursty_definition": {
            "threshold_days": float(burst_threshold_days),
            "threshold_hours": float(burst_threshold_days * 24.0),
            "label": "bursty if observed lifetime <= 1 hour",
        },
        "counts": {
            "total_vms": total_vms,
            "valid_vms_for_modeling": valid_vms,
            "censored_vms": censored_vms,
            "censored_share_pct": round(100.0 * censored_vms / total_vms, 2),
            "unique_vmtypes": unique_vmtypes,
            "unique_tenants": unique_tenants,
            "vmtype_rows": vmtype_rows,
        },
        "priority_distribution": {
            str(int(row["priority"])): int(row["n"])
            for _, row in priority_distribution.dropna(subset=["priority"]).iterrows()
        },
        "priority_burst_share_pct": {
            str(int(row["priority"])): round(100.0 * float(row["burst_share"]), 2)
            for _, row in priority_burst.dropna(subset=["priority"]).iterrows()
        },
        "lifetime_range_days": {
            "min": float(lifetime_stats["min_lifetime"]),
            "mean": float(lifetime_stats["mean_lifetime"]),
            "max": float(lifetime_stats["max_lifetime"]),
        },
        "lifetime_bands": {
            "under_1_hour": under_1h,
            "under_1_hour_share_pct": round(100.0 * under_1h / valid_vms, 2),
            "one_hour_to_one_day": hour_to_day,
            "one_hour_to_one_day_share_pct": round(100.0 * hour_to_day / valid_vms, 2),
            "over_one_day": over_1d,
            "over_one_day_share_pct": round(100.0 * over_1d / valid_vms, 2),
        },
        "limitations": [
            "No direct observed CPU or memory usage; only requested resource fractions.",
            "Rows with NULL endtime are censored because the VM outlived the observation cap.",
            "The trace is from one Azure zone, so external validity is limited.",
            "Low-priority VM lifetime can reflect eviction behavior, not only user intent.",
        ],
    }
    return summary


def load_modeling_frame(
    conn: sqlite3.Connection,
    sample_size: int,
    random_state: int,
    burst_threshold_days: float,
) -> pd.DataFrame:
    vm = pd.read_sql_query(
        """
        SELECT
            vmId,
            tenantId,
            vmTypeId,
            priority,
            starttime,
            endtime,
            (endtime - starttime) AS lifetime_days
        FROM vm
        WHERE endtime IS NOT NULL
          AND starttime >= 0
          AND (endtime - starttime) > 0
        """,
        conn,
    )

    if sample_size > 0 and len(vm) > sample_size:
        sampled, _ = train_test_split(
            vm,
            train_size=sample_size,
            stratify=vm["priority"],
            random_state=random_state,
        )
        vm = sampled.copy()

    vmtype_agg = pd.read_sql_query(
        """
        SELECT
            vmTypeId,
            AVG(core) AS core_avg,
            AVG(memory) AS memory_avg,
            AVG(ssd) AS ssd_avg,
            AVG(nic) AS nic_avg
        FROM vmType
        GROUP BY vmTypeId
        """,
        conn,
    )

    vmtype_popularity = pd.read_sql_query(
        """
        SELECT vmTypeId, COUNT(*) AS vmtype_popularity
        FROM vm
        GROUP BY vmTypeId
        """,
        conn,
    )

    tenant_counts = pd.read_sql_query(
        """
        SELECT tenantId, COUNT(*) AS tenant_vm_count
        FROM vm
        GROUP BY tenantId
        """,
        conn,
    )

    df = vm.merge(vmtype_agg, on="vmTypeId", how="left")
    df = df.merge(vmtype_popularity, on="vmTypeId", how="left")
    df = df.merge(tenant_counts, on="tenantId", how="left")

    df["start_hour"] = ((df["starttime"] % 1) * 24).astype(int).clip(0, 23)
    df["start_dayofweek"] = (df["starttime"].astype(int) % 7).astype(int)
    df["tenant_vm_count_log"] = np.log1p(df["tenant_vm_count"].fillna(0))
    df["vmtype_popularity_log"] = np.log1p(df["vmtype_popularity"].fillna(0))
    df["is_bursty"] = (df["lifetime_days"] <= burst_threshold_days).astype(int)
    df["log_lifetime"] = np.log1p(df["lifetime_days"])
    df["resource_request_mean"] = df[["core_avg", "memory_avg", "ssd_avg", "nic_avg"]].mean(axis=1)

    df = df.dropna(subset=FEATURE_COLS + ["lifetime_days", "log_lifetime", "is_bursty"]).copy()
    return df


def fit_models(df: pd.DataFrame, random_state: int) -> Dict:
    X = df[FEATURE_COLS].copy()
    y = df["log_lifetime"].copy()
    y_bursty = df["is_bursty"].astype(int).copy()
    priorities = df["priority"].copy()

    X_train, X_test, y_train, y_test, burst_train, burst_test, _, _ = train_test_split(
        X,
        y,
        y_bursty,
        priorities,
        test_size=0.2,
        random_state=random_state,
        stratify=priorities,
    )

    models = {}
    predictions = {}
    rows = []

    linear = LinearRegression()
    linear.fit(X_train, y_train)
    linear_pred = linear.predict(X_test)
    models["Linear Regression"] = linear
    predictions["Linear Regression"] = linear_pred
    rows.append(
        {
            "model": "Linear Regression",
            "rmse": float(np.sqrt(mean_squared_error(y_test, linear_pred))),
            "mae": float(mean_absolute_error(y_test, linear_pred)),
            "r2": float(r2_score(y_test, linear_pred)),
            "burst_auc": float(roc_auc_score(burst_test, -linear_pred)),
            "tuning_notes": "No tuning; interpretability baseline.",
        }
    )

    search = RandomizedSearchCV(
        estimator=HistGradientBoostingRegressor(random_state=random_state),
        param_distributions={
            "max_iter": [200, 300, 400, 500],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "max_depth": [4, 6, 8, None],
            "min_samples_leaf": [20, 40, 60, 80],
            "l2_regularization": [0.0, 0.1, 0.5, 1.0],
        },
        n_iter=12,
        cv=3,
        random_state=random_state,
        n_jobs=-1,
        scoring="neg_root_mean_squared_error",
        verbose=0,
    )
    search.fit(X_train, y_train)
    tuned_hgb = search.best_estimator_
    hgb_pred = tuned_hgb.predict(X_test)
    models["HistGradientBoosting"] = tuned_hgb
    predictions["HistGradientBoosting"] = hgb_pred
    rows.append(
        {
            "model": "HistGradientBoosting",
            "rmse": float(np.sqrt(mean_squared_error(y_test, hgb_pred))),
            "mae": float(mean_absolute_error(y_test, hgb_pred)),
            "r2": float(r2_score(y_test, hgb_pred)),
            "burst_auc": float(roc_auc_score(burst_test, -hgb_pred)),
            "tuning_notes": json.dumps(search.best_params_, sort_keys=True),
        }
    )

    results = pd.DataFrame(rows).sort_values(["rmse", "mae"], ascending=True).reset_index(drop=True)
    best_name = str(results.iloc[0]["model"])

    return {
        "model_results": results,
        "best_model_name": best_name,
        "best_model": models[best_name],
        "best_test_predictions": predictions[best_name],
        "y_test": y_test.to_numpy(),
        "burst_test": burst_test.to_numpy(),
    }


class Machine:
    def __init__(self, machine_id: int):
        self.machine_id = machine_id
        self.remaining = {resource: 1.0 for resource in RESOURCE_KEYS}
        self.vm_count = 0

    def can_fit(self, vm: Dict[str, float]) -> bool:
        for resource in RESOURCE_KEYS:
            if vm[resource] > self.remaining[resource] + 1e-9:
                return False
        return True

    def allocate(self, vm: Dict[str, float]) -> None:
        for resource in RESOURCE_KEYS:
            self.remaining[resource] -= vm[resource]
        self.vm_count += 1

    def deallocate(self, vm: Dict[str, float]) -> None:
        for resource in RESOURCE_KEYS:
            self.remaining[resource] += vm[resource]
        self.vm_count -= 1

    def is_empty(self) -> bool:
        return self.vm_count == 0

    def utilization(self) -> float:
        return float(np.mean([1.0 - self.remaining[r] for r in RESOURCE_KEYS]))

    def tight_fit_score(self, vm: Dict[str, float]) -> float:
        return float(sum(self.remaining[r] - vm[r] for r in RESOURCE_KEYS))


def prepare_simulation_vms(df: pd.DataFrame, model, sim_vms: int, random_state: int) -> List[Dict]:
    sim_df = df.copy()
    if len(sim_df) > sim_vms:
        sim_df = sim_df.sample(n=sim_vms, random_state=random_state).copy()

    predicted_log_lifetime = model.predict(sim_df[FEATURE_COLS])
    sim_df["predicted_lifetime"] = np.expm1(predicted_log_lifetime).clip(min=0.001)
    sim_df = sim_df.sort_values("starttime")

    vms = []
    for _, row in sim_df.iterrows():
        resource_values = {
            "core": float(np.clip(row["core_avg"], 0.0, 1.0)),
            "memory": float(np.clip(row["memory_avg"], 0.0, 1.0)),
            "ssd": float(np.clip(row["ssd_avg"], 0.0, 1.0)),
            "nic": float(np.clip(row["nic_avg"], 0.0, 1.0)),
        }
        vms.append(
            {
                **resource_values,
                "starttime": float(row["starttime"]),
                "lifetime_days": float(row["lifetime_days"]),
                "predicted_lifetime": float(row["predicted_lifetime"]),
                "is_bursty_actual": int(row["is_bursty"]),
                "resource_request_mean": float(np.mean(list(resource_values.values()))),
            }
        )
    return vms


def _first_fit(vm: Dict[str, float], machines: List[Machine]) -> int:
    for i, machine in enumerate(machines):
        if machine.can_fit(vm):
            return i
    return -1


def _best_fit(vm: Dict[str, float], machines: List[Machine]) -> int:
    best_index = -1
    best_score = float("inf")
    for i, machine in enumerate(machines):
        if machine.can_fit(vm):
            score = machine.tight_fit_score(vm)
            if score < best_score:
                best_score = score
                best_index = i
    return best_index


def _simulate(vms: List[Dict[str, float]], placement_fn) -> Dict[str, float]:
    if not vms:
        return {
            "peak_machines": 0,
            "total_machines_created": 0,
            "total_machine_days": 0.0,
            "avg_sampled_utilization": 0.0,
        }

    import heapq

    machines: List[Machine] = []
    departures = []
    active_machines = 0
    peak_machines = 0
    total_machine_days = 0.0
    utilization_samples = []
    last_time = float(vms[0]["starttime"])

    for idx, vm in enumerate(vms):
        arrival = float(vm["starttime"])
        departure = arrival + float(vm["lifetime_days"])

        while departures and departures[0][0] <= arrival:
            dep_time, _, dep_vm, dep_machine = heapq.heappop(departures)
            total_machine_days += active_machines * (dep_time - last_time)
            last_time = dep_time
            machines[dep_machine].deallocate(dep_vm)
            if machines[dep_machine].is_empty():
                active_machines -= 1

        total_machine_days += active_machines * (arrival - last_time)
        last_time = arrival

        machine_index = placement_fn(vm, machines)
        if machine_index == -1:
            machine_index = len(machines)
            machines.append(Machine(machine_index))
            active_machines += 1
        elif machines[machine_index].is_empty():
            active_machines += 1

        machines[machine_index].allocate(vm)
        peak_machines = max(peak_machines, active_machines)
        heapq.heappush(departures, (departure, idx, vm, machine_index))

        if idx % 250 == 0:
            live = [machine.utilization() for machine in machines if not machine.is_empty()]
            if live:
                utilization_samples.append(float(np.mean(live)))

    while departures:
        dep_time, _, dep_vm, dep_machine = heapq.heappop(departures)
        total_machine_days += active_machines * (dep_time - last_time)
        last_time = dep_time
        machines[dep_machine].deallocate(dep_vm)
        if machines[dep_machine].is_empty():
            active_machines -= 1

    return {
        "peak_machines": int(peak_machines),
        "total_machines_created": int(len(machines)),
        "total_machine_days": float(total_machine_days),
        "avg_sampled_utilization": float(np.mean(utilization_samples)) if utilization_samples else 0.0,
    }


def _lifetime_aware(vms: List[Dict[str, float]], window_size_days: float) -> List[Dict[str, float]]:
    if not vms:
        return []

    reordered = []
    window = []
    window_start = float(vms[0]["starttime"])

    for vm in vms:
        if float(vm["starttime"]) - window_start > window_size_days and window:
            window.sort(
                key=lambda row: (
                    -row["predicted_lifetime"],
                    row["starttime"],
                )
            )
            reordered.extend(window)
            window = []
            window_start = float(vm["starttime"])
        window.append(vm)

    if window:
        window.sort(
            key=lambda row: (
                -row["predicted_lifetime"],
                row["starttime"],
            )
        )
        reordered.extend(window)

    return reordered


def run_simulation(vms: List[Dict[str, float]], burst_window_days: float) -> pd.DataFrame:
    sim_rows = []
    strategies = {
        "First-Fit": lambda arr: _simulate(arr, _first_fit),
        "Best-Fit": lambda arr: _simulate(arr, _best_fit),
        "Lifetime-Aware": lambda arr: _simulate(
            _lifetime_aware(arr, window_size_days=burst_window_days),
            _best_fit,
        ),
    }
    for name, runner in strategies.items():
        metrics = runner(vms)
        metrics["strategy"] = name
        sim_rows.append(metrics)
    return pd.DataFrame(sim_rows)


def bootstrap_strategies(
    vms: List[Dict[str, float]],
    iters: int,
    sample_size: int,
    random_state: int,
    burst_window_days: float,
) -> Dict:
    rng = np.random.default_rng(random_state)
    strategies = ["First-Fit", "Best-Fit", "Lifetime-Aware"]
    raw = {name: {"peak_machines": [], "total_machine_days": []} for name in strategies}

    for _ in range(iters):
        idx = rng.integers(0, len(vms), size=min(sample_size, len(vms)))
        batch = [vms[i] for i in idx]
        batch = sorted(batch, key=lambda row: row["starttime"])

        ff = _simulate(batch, _first_fit)
        bf = _simulate(batch, _best_fit)
        la = _simulate(_lifetime_aware(batch, window_size_days=burst_window_days), _best_fit)

        for name, metrics in (("First-Fit", ff), ("Best-Fit", bf), ("Lifetime-Aware", la)):
            raw[name]["peak_machines"].append(float(metrics["peak_machines"]))
            raw[name]["total_machine_days"].append(float(metrics["total_machine_days"]))

    summary = {}
    for strategy, metrics in raw.items():
        summary[strategy] = {
            "peak_machines": _summary(metrics["peak_machines"]),
            "total_machine_days": _summary(metrics["total_machine_days"]),
        }

    return {"summary": summary, "raw": raw}


def build_impact_summary(sim_results: pd.DataFrame, bootstrap_payload: Dict, sim_vms: int) -> Dict:
    sim_idx = sim_results.set_index("strategy")
    baseline = "Best-Fit"
    treatment = "Lifetime-Aware"

    md_delta = (
        np.asarray(bootstrap_payload["raw"][baseline]["total_machine_days"], dtype=float)
        - np.asarray(bootstrap_payload["raw"][treatment]["total_machine_days"], dtype=float)
    )
    peak_delta = (
        np.asarray(bootstrap_payload["raw"][baseline]["peak_machines"], dtype=float)
        - np.asarray(bootstrap_payload["raw"][treatment]["peak_machines"], dtype=float)
    )

    md_stats = _summary(md_delta)
    peak_stats = _summary(peak_delta)

    baseline_util = float(sim_idx.loc[baseline, "avg_sampled_utilization"])
    single_run_machine_days_saved = float(
        sim_idx.loc[baseline, "total_machine_days"] - sim_idx.loc[treatment, "total_machine_days"]
    )
    single_run_peak_saved = int(
        sim_idx.loc[baseline, "peak_machines"] - sim_idx.loc[treatment, "peak_machines"]
    )

    scenario_rows = []
    for scenario in IMPACT_SCENARIOS.values():
        it_power = scenario.idle_power_w + (scenario.peak_power_w - scenario.idle_power_w) * baseline_util
        kwh_per_machine_day = (it_power * scenario.pue * 24.0) / 1000.0

        machine_days = md_stats["mean"]
        machine_days_low = md_stats["ci_low"]
        machine_days_high = md_stats["ci_high"]

        energy = machine_days * kwh_per_machine_day
        energy_low = machine_days_low * kwh_per_machine_day
        energy_high = machine_days_high * kwh_per_machine_day

        emissions = energy * scenario.grid_kgco2e_per_kwh
        emissions_low = energy_low * scenario.grid_kgco2e_per_kwh
        emissions_high = energy_high * scenario.grid_kgco2e_per_kwh

        cost = energy * scenario.electricity_usd_per_kwh
        cost_low = energy_low * scenario.electricity_usd_per_kwh
        cost_high = energy_high * scenario.electricity_usd_per_kwh

        scenario_rows.append(
            {
                "scenario": scenario.name,
                "machine_days_saved": float(machine_days),
                "machine_days_saved_ci_low": float(machine_days_low),
                "machine_days_saved_ci_high": float(machine_days_high),
                "energy_kwh_saved": float(energy),
                "energy_kwh_saved_ci_low": float(energy_low),
                "energy_kwh_saved_ci_high": float(energy_high),
                "emissions_kgco2e_saved": float(emissions),
                "emissions_kgco2e_saved_ci_low": float(emissions_low),
                "emissions_kgco2e_saved_ci_high": float(emissions_high),
                "cost_usd_saved": float(cost),
                "cost_usd_saved_ci_low": float(cost_low),
                "cost_usd_saved_ci_high": float(cost_high),
                "kwh_per_machine_day": float(kwh_per_machine_day),
            }
        )

    scenario_df = pd.DataFrame(scenario_rows)
    base = scenario_df[scenario_df["scenario"] == "base"].iloc[0]
    headline = (
        f"{base['machine_days_saved']:.2f} machine-days -> "
        f"{base['energy_kwh_saved']:.1f} kWh -> "
        f"{base['emissions_kgco2e_saved']:.1f} kgCO2e -> "
        f"${base['cost_usd_saved']:.2f}"
    )

    summary = {
        "baseline_strategy": baseline,
        "treatment_strategy": treatment,
        "simulated_vm_count": int(sim_vms),
        "single_run_delta_vs_best_fit": {
            "peak_machines_saved": single_run_peak_saved,
            "machine_days_saved": single_run_machine_days_saved,
            "machine_day_reduction_pct": float(
                100.0 * single_run_machine_days_saved / sim_idx.loc[baseline, "total_machine_days"]
            ),
        },
        "peak_machine_delta_vs_best_fit": {k: _to_native(v) for k, v in peak_stats.items()},
        "machine_day_delta_vs_best_fit": {k: _to_native(v) for k, v in md_stats.items()},
        "assumptions": {
            name: {
                "idle_power_w": scenario.idle_power_w,
                "peak_power_w": scenario.peak_power_w,
                "pue": scenario.pue,
                "grid_kgco2e_per_kwh": scenario.grid_kgco2e_per_kwh,
                "electricity_usd_per_kwh": scenario.electricity_usd_per_kwh,
            }
            for name, scenario in IMPACT_SCENARIOS.items()
        },
        "scenario_table": scenario_rows,
        "headline_claim": headline,
        "limitations": [
            "Impact conversion is assumption-driven and should be recalibrated for a real fleet.",
            "Simulation captures placement efficiency, not user-facing SLA outcomes.",
            "Confidence intervals still overlap zero, so the sustainability claim is directional rather than guaranteed.",
        ],
    }
    return summary


def _set_plot_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 11


def _label_bars(ax, bars, fmt: str, offset: float = 0.0) -> None:
    for bar in bars:
        height = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def create_data_overview_plot(df: pd.DataFrame, dataset_summary: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    bands = dataset_summary["lifetime_bands"]
    band_labels = ["<= 1 hour", "1 hour to 1 day", "> 1 day"]
    band_values = [
        bands["under_1_hour_share_pct"],
        bands["one_hour_to_one_day_share_pct"],
        bands["over_one_day_share_pct"],
    ]
    bars = axes[0].bar(band_labels, band_values, color=["#2a9d8f", "#f4a261", "#577590"])
    axes[0].set_title("Most observed VMs are bursty")
    axes[0].set_ylabel("Share of observed VMs (%)")
    axes[0].set_ylim(0, 100)
    _label_bars(axes[0], bars, "{:.1f}%", offset=1.2)

    priority_labels = ["High priority", "Low priority"]
    priority_values = [
        dataset_summary["priority_burst_share_pct"].get("0", 0.0),
        dataset_summary["priority_burst_share_pct"].get("1", 0.0),
    ]
    bars = axes[1].bar(priority_labels, priority_values, color=["#577590", "#bc4749"])
    axes[1].set_title("Priority helps, but does not explain everything")
    axes[1].set_ylabel("Share bursty within 1 hour (%)")
    axes[1].set_ylim(0, 100)
    _label_bars(axes[1], bars, "{:.1f}%", offset=1.2)

    grouped = (
        df.groupby("is_bursty")[["core_avg", "memory_avg", "ssd_avg", "nic_avg"]]
        .mean()
        .rename(index={0: "Steady (> 1h)", 1: "Bursty (<= 1h)"})
    )
    x = np.arange(4)
    width = 0.36
    bars1 = axes[2].bar(
        x - width / 2,
        grouped.loc["Bursty (<= 1h)"].to_numpy(),
        width=width,
        label="Bursty",
        color="#2a9d8f",
    )
    bars2 = axes[2].bar(
        x + width / 2,
        grouped.loc["Steady (> 1h)"].to_numpy(),
        width=width,
        label="Steady",
        color="#577590",
    )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["CPU", "Memory", "SSD", "NIC"])
    axes[2].set_title("Bursty and steady jobs request different shapes", pad=10)
    axes[2].set_ylabel("Average requested machine fraction")
    grouped_max = float(grouped.to_numpy().max())
    axes[2].set_ylim(0, grouped_max * 1.28)
    axes[2].legend(loc="upper right")
    label_offset = grouped_max * 0.03
    _label_bars(axes[2], bars1, "{:.2f}", offset=label_offset)
    _label_bars(axes[2], bars2, "{:.2f}", offset=label_offset)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def create_model_plot(
    model_results: pd.DataFrame,
    best_model_name: str,
    burst_test: np.ndarray,
    best_predictions: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    metric_labels = ["RMSE", "MAE", "Burst AUC"]
    metric_cols = ["rmse", "mae", "burst_auc"]
    x = np.arange(len(metric_cols))
    width = 0.36
    colors = ["#adb5bd", "#2a9d8f"]

    for idx, (_, row) in enumerate(model_results.iterrows()):
        bars = axes[0].bar(
            x + (idx - 0.5) * width,
            [row[col] for col in metric_cols],
            width=width,
            label=row["model"],
            color=colors[idx % len(colors)],
        )
        _label_bars(axes[0], bars, "{:.2f}", offset=0.015)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels)
    axes[0].set_title("Holdout regression metrics")
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="best")

    predicted_hours = np.expm1(best_predictions) * 24.0
    box_data = [
        predicted_hours[burst_test == 1],
        predicted_hours[burst_test == 0],
    ]
    bp = axes[1].boxplot(
        box_data,
        patch_artist=True,
        labels=["Actual bursty\n(<= 1h)", "Actual steady\n(> 1h)"],
        showfliers=False,
    )
    for patch, color in zip(bp["boxes"], ["#2a9d8f", "#577590"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    axes[1].set_yscale("log")
    axes[1].set_title(f"{best_model_name} ranks short and long jobs differently")
    axes[1].set_ylabel("Predicted lifetime (hours, log scale)")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def create_simulation_plot(sim_results: pd.DataFrame, out_path: Path) -> None:
    ordered = sim_results.set_index("strategy").loc[["First-Fit", "Best-Fit", "Lifetime-Aware"]]
    colors = ["#bc4749", "#577590", "#2a9d8f"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    bars = axes[0].bar(ordered.index, ordered["peak_machines"], color=colors)
    axes[0].set_title("Peak machines")
    axes[0].set_ylabel("Machines")
    _label_bars(axes[0], bars, "{:.0f}", offset=0.35)

    bars = axes[1].bar(ordered.index, ordered["total_machine_days"], color=colors)
    axes[1].set_title("Active machine-days")
    axes[1].set_ylabel("Machine-days")
    _label_bars(axes[1], bars, "{:.1f}", offset=6.0)

    util_pct = ordered["avg_sampled_utilization"] * 100.0
    bars = axes[2].bar(ordered.index, util_pct, color=colors)
    axes[2].set_title("Average live-machine utilization")
    axes[2].set_ylabel("Utilization (%)")
    _label_bars(axes[2], bars, "{:.1f}%", offset=0.8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def create_bootstrap_plot(bootstrap_summary: Dict, out_path: Path) -> None:
    strategies = ["First-Fit", "Best-Fit", "Lifetime-Aware"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    for ax, metric, title, ylabel in [
        (axes[0], "peak_machines", "Bootstrap mean peak machines", "Machines"),
        (axes[1], "total_machine_days", "Bootstrap mean machine-days", "Machine-days"),
    ]:
        means = [bootstrap_summary[s][metric]["mean"] for s in strategies]
        lower = [means[i] - bootstrap_summary[s][metric]["ci_low"] for i, s in enumerate(strategies)]
        upper = [bootstrap_summary[s][metric]["ci_high"] - means[i] for i, s in enumerate(strategies)]
        x = np.arange(len(strategies))
        ax.errorbar(
            x,
            means,
            yerr=[lower, upper],
            fmt="o",
            capsize=7,
            linewidth=2,
            color="#264653",
        )
        ax.scatter(x, means, s=90, color=["#bc4749", "#577590", "#2a9d8f"])
        ax.set_xticks(x)
        ax.set_xticklabels(strategies)
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def create_impact_plot(impact_summary: Dict, out_path: Path) -> None:
    scenario_df = pd.DataFrame(impact_summary["scenario_table"])
    scenario_labels = scenario_df["scenario"].str.title()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    panels = [
        (
            "energy_kwh_saved",
            "energy_kwh_saved_ci_low",
            "energy_kwh_saved_ci_high",
            "Energy saved (kWh)",
            "#577590",
        ),
        (
            "emissions_kgco2e_saved",
            "emissions_kgco2e_saved_ci_low",
            "emissions_kgco2e_saved_ci_high",
            "Emissions avoided (kgCO2e)",
            "#2a9d8f",
        ),
        (
            "cost_usd_saved",
            "cost_usd_saved_ci_low",
            "cost_usd_saved_ci_high",
            "Electricity cost avoided (USD)",
            "#f4a261",
        ),
    ]

    for ax, (value_col, low_col, high_col, title, color) in zip(axes, panels):
        values = scenario_df[value_col].to_numpy()
        lower = values - scenario_df[low_col].to_numpy()
        upper = scenario_df[high_col].to_numpy() - values
        bars = ax.bar(scenario_labels, values, color=color, yerr=[lower, upper], capsize=6)
        ax.set_title(title)
        _label_bars(ax, bars, "{:.1f}", offset=max(values.max() * 0.03, 0.5))

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def create_storyboard_plot(
    dataset_summary: Dict,
    model_results: pd.DataFrame,
    sim_results: pd.DataFrame,
    impact_summary: Dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))

    burst_share = dataset_summary["lifetime_bands"]["under_1_hour_share_pct"]
    axes[0, 0].axis("off")
    axes[0, 0].text(0.02, 0.85, "Workload", fontsize=12, weight="bold")
    axes[0, 0].text(0.02, 0.50, f"{burst_share:.1f}%", fontsize=34, weight="bold", color="#2a9d8f")
    axes[0, 0].text(0.02, 0.25, "of observed VMs end within 1 hour", fontsize=13)
    axes[0, 0].text(
        0.02,
        0.05,
        f"Censored share in full trace: {dataset_summary['counts']['censored_share_pct']:.2f}%",
        fontsize=11,
    )

    best_row = model_results.iloc[0]
    axes[0, 1].axis("off")
    axes[0, 1].text(0.02, 0.85, "Model", fontsize=12, weight="bold")
    axes[0, 1].text(
        0.02,
        0.56,
        best_row["model"],
        fontsize=20,
        weight="bold",
        color="#264653",
    )
    axes[0, 1].text(0.02, 0.33, f"RMSE {best_row['rmse']:.3f}", fontsize=18)
    axes[0, 1].text(0.02, 0.14, f"Burst AUC {best_row['burst_auc']:.3f}", fontsize=18)

    ordered = sim_results.set_index("strategy").loc[["Best-Fit", "Lifetime-Aware"]]
    bars = axes[1, 0].bar(
        ordered.index,
        ordered["total_machine_days"],
        color=["#577590", "#2a9d8f"],
    )
    axes[1, 0].set_title("System")
    axes[1, 0].set_ylabel("Active machine-days")
    _label_bars(axes[1, 0], bars, "{:.1f}", offset=6.0)

    base_row = next(row for row in impact_summary["scenario_table"] if row["scenario"] == "base")
    axes[1, 1].axis("off")
    axes[1, 1].text(0.02, 0.85, "Environmental translation", fontsize=12, weight="bold")
    axes[1, 1].text(0.02, 0.58, f"{base_row['energy_kwh_saved']:.1f} kWh", fontsize=22, weight="bold")
    axes[1, 1].text(0.02, 0.38, f"{base_row['emissions_kgco2e_saved']:.1f} kgCO2e", fontsize=22, weight="bold")
    axes[1, 1].text(0.02, 0.18, f"${base_row['cost_usd_saved']:.2f} avoided", fontsize=22, weight="bold")

    fig.suptitle(
        "Final Storyboard: Predict VM lifetime, pack long jobs first, cut avoidable machine time",
        fontsize=14,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(args: argparse.Namespace) -> Dict:
    output_dir = Path(args.output_dir).resolve()
    plots_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    db_path = Path(args.db_path).resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    burst_threshold_days = float(args.burst_threshold_hours) / 24.0
    burst_window_days = float(args.packing_window_hours) / 24.0

    print("[1/6] Loading source data and building modeling frame...")
    with connect_sqlite(db_path) as conn:
        dataset_summary = build_dataset_summary(
            conn,
            db_path=db_path,
            burst_threshold_days=burst_threshold_days,
        )
        modeling_df = load_modeling_frame(
            conn,
            sample_size=args.sample_size,
            random_state=args.random_state,
            burst_threshold_days=burst_threshold_days,
        )

    print("[2/6] Training and validating lifetime models...")
    model_bundle = fit_models(modeling_df, random_state=args.random_state)
    model_results = model_bundle["model_results"]
    best_model = model_bundle["best_model"]
    best_model_name = model_bundle["best_model_name"]

    print("[3/6] Running packing simulation...")
    vms = prepare_simulation_vms(
        modeling_df,
        model=best_model,
        sim_vms=args.sim_vms,
        random_state=args.random_state,
    )
    sim_results = run_simulation(vms, burst_window_days=burst_window_days)

    print("[4/6] Running bootstrap validation...")
    bootstrap_payload = bootstrap_strategies(
        vms=vms,
        iters=args.bootstrap_iters,
        sample_size=args.bootstrap_sample_size,
        random_state=args.random_state,
        burst_window_days=burst_window_days,
    )

    print("[5/6] Converting machine-time savings into sustainability metrics...")
    impact_summary = build_impact_summary(sim_results, bootstrap_payload, sim_vms=len(vms))

    print("[6/6] Writing outputs and figures...")
    _set_plot_style()
    model_results.to_csv(output_dir / "model_results.csv", index=False)
    sim_results.to_csv(output_dir / "simulation_results.csv", index=False)
    _write_json(output_dir / "dataset_summary.json", dataset_summary)
    _write_json(output_dir / "bootstrap_summary.json", bootstrap_payload["summary"])
    _write_json(output_dir / "bootstrap_raw.json", bootstrap_payload["raw"])
    _write_json(output_dir / "impact_summary.json", impact_summary)

    create_data_overview_plot(modeling_df, dataset_summary, plots_dir / "data_overview.png")
    create_model_plot(
        model_results,
        best_model_name=best_model_name,
        burst_test=model_bundle["burst_test"],
        best_predictions=model_bundle["best_test_predictions"],
        out_path=plots_dir / "model_performance.png",
    )
    create_simulation_plot(sim_results, plots_dir / "simulation_comparison.png")
    create_bootstrap_plot(bootstrap_payload["summary"], plots_dir / "bootstrap_peak_ci.png")
    create_impact_plot(impact_summary, plots_dir / "impact_scenarios.png")
    create_storyboard_plot(
        dataset_summary,
        model_results,
        sim_results,
        impact_summary,
        plots_dir / "final_storyboard.png",
    )

    best_metrics = model_results.iloc[0].to_dict()
    summary = {
        "db_path": str(db_path),
        "sample_size": int(args.sample_size),
        "simulation_vm_count": int(len(vms)),
        "bursty_definition": f"Observed lifetime <= {args.burst_threshold_hours:.1f} hour(s)",
        "packing_window_hours": float(args.packing_window_hours),
        "best_model": best_model_name,
        "best_model_metrics": best_metrics,
        "headline_findings": {
            "workload": f"{dataset_summary['lifetime_bands']['under_1_hour_share_pct']:.1f}% of observed VMs end within 1 hour.",
            "model": (
                f"{best_model_name} reduces RMSE to {best_metrics['rmse']:.3f} "
                f"and reaches burst AUC {best_metrics['burst_auc']:.3f}."
            ),
            "system": (
                f"Lifetime-Aware saves "
                f"{impact_summary['single_run_delta_vs_best_fit']['machine_days_saved']:.2f} machine-days "
                f"vs Best-Fit in the main simulation."
            ),
            "impact": impact_summary["headline_claim"],
        },
        "impact_headline": impact_summary["headline_claim"],
        "core_outputs": {
            "dataset_summary_json": str(output_dir / "dataset_summary.json"),
            "model_results_csv": str(output_dir / "model_results.csv"),
            "simulation_results_csv": str(output_dir / "simulation_results.csv"),
            "bootstrap_summary_json": str(output_dir / "bootstrap_summary.json"),
            "impact_summary_json": str(output_dir / "impact_summary.json"),
            "impact_plot_png": str(plots_dir / "impact_scenarios.png"),
            "final_storyboard_png": str(plots_dir / "final_storyboard.png"),
        },
    }
    _write_json(output_dir / "summary.json", summary)

    print(json.dumps(_jsonable(summary), indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the lifetime-aware cloud waste analytics pipeline for INDENG 243 Module 2."
    )
    parser.add_argument("--db-path", type=str, default=str(DEFAULT_DB_PATH))
    parser.add_argument("--sample-size", type=int, default=180000)
    parser.add_argument("--sim-vms", type=int, default=12000)
    parser.add_argument("--bootstrap-iters", type=int, default=120)
    parser.add_argument("--bootstrap-sample-size", type=int, default=5000)
    parser.add_argument("--burst-threshold-hours", type=float, default=1.0)
    parser.add_argument("--packing-window-hours", type=float, default=1.2)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
