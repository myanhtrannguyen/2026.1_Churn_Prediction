"""Generate the synthetic tables described in docs/generate_data_plan/generate_plan.md."""

import argparse
import calendar
import csv
import hashlib
import json
import math
import os
import random
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLAN = "docs/generate_data_plan/generate_plan.md"
SOURCE = "Bank Customer Churn Prediction.csv"
VERSION = "1.0.0"
T0 = date(2025, 7, 1)
T1 = date(2025, 8, 1)
CHANNELS = ("mobile", "branch", "ATM")
PROFILE_TYPES = {
    "customer_id": int,
    "credit_score": int,
    "country": str,
    "gender": str,
    "age": int,
    "tenure": int,
    "balance": Decimal,
    "products_number": int,
    "credit_card": int,
    "active_member": int,
    "estimated_salary": Decimal,
}
CHANNEL_COLUMNS = {channel: f"{channel.lower()}_share_90d" for channel in CHANNELS}
BEHAVIOR_COLUMNS = (
    "recency_days", "has_txn_6m", "frequency_90d", "monetary_90d_cents",
    "has_txn_90d", *CHANNEL_COLUMNS.values(), "txn_delta_3m", "login_delta_3m",
    "logins_last_month", "logins_3m", "complaints_3m",
)
MODEL_INPUT_COLUMNS = tuple(PROFILE_TYPES)[1:] + BEHAVIOR_COLUMNS


@dataclass(frozen=True)
class Config:
    seed: int = 202501
    split_seed: int = 202502
    holdout_fraction: float = 0.20
    monitoring_size: int = 1000
    gamma_shape: float = 2.0
    gamma_scale: float = 4.0
    active_multiplier: float = 1.15
    inactive_multiplier: float = 0.85
    trend_sd: float = 0.08
    trend_limit: float = 0.20
    monthly_autocorrelation: float = 0.5
    innovation_sd: float = 0.15
    app_preference_alpha: float = 2.0
    app_preference_beta: float = 2.0
    login_baseline: float = 12.0
    login_reference_rate: float = 8.0
    login_rate_exponent: float = 0.65
    login_preference_offset: float = 0.5
    complaint_rate: float = 0.025
    incident_probability: float = 0.02
    incident_rate_increase: float = 0.40
    transaction_types: tuple = ("bill_payment", "transfer_out", "cash_withdrawal")
    transaction_weights: tuple = (0.45, 0.35, 0.20)
    median_amounts_eur: tuple = (45.0, 100.0, 60.0)
    mobile_base_probability: float = 0.45
    mobile_preference_weight: float = 0.45
    atm_probability: float = 0.85
    amount_log_sd: float = 0.7
    min_amount_cents: int = 100
    max_amount_cents: int = 500_000
    login_retention: float = 0.70


class Transaction(NamedTuple):
    transaction_id: int
    customer_id: int
    transaction_date: date
    amount_eur_cents: int
    transaction_type: str
    channel: str


class Activity(NamedTuple):
    customer_id: int
    month_start: date
    app_login_count: int
    complaint_count: int


@dataclass
class CustomerState:
    baseline: float
    trend: float
    app_preference: float
    monthly_noise: float = 0.0


def shift_month(month_start, offset):
    year, month = divmod(month_start.year * 12 + month_start.month - 1 + offset, 12)
    return date(year, month + 1, 1)


def load_profiles(path):
    profiles = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = set(PROFILE_TYPES).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing input columns: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                profile = {name: cast(row[name]) for name, cast in PROFILE_TYPES.items()}
            except (ArithmeticError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid profile on CSV line {reader.line_num}") from error
            customer_id = profile["customer_id"]
            if customer_id <= 0 or customer_id in profiles:
                raise ValueError(f"Expected a unique positive customer ID on line {reader.line_num}")
            if (
                profile["active_member"] not in (0, 1)
                or profile["credit_card"] not in (0, 1)
                or not profile["country"].strip()
                or not profile["gender"].strip()
                or not profile["balance"].is_finite()
                or not profile["estimated_salary"].is_finite()
            ):
                raise ValueError(f"Invalid profile on CSV line {reader.line_num}")
            profiles[customer_id] = profile
    if not profiles:
        raise ValueError("The input CSV has no customer profiles.")
    return profiles


def poisson(rng, rate):
    """Count arrivals of a unit-rate Poisson process within an interval of length rate."""
    count = 0
    arrival = rng.expovariate(1.0)
    while arrival <= rate:
        count += 1
        arrival += rng.expovariate(1.0)
    return count


class Simulator:
    def __init__(self, profiles, config):
        self.config = config
        master = random.Random(config.seed)
        self.seeds = {
            name: master.getrandbits(64)
            for name in ("behavior", "counts", "transactions", "amounts", "app", "complaints", "drift")
        }
        self.rng = {name: random.Random(seed) for name, seed in self.seeds.items()}
        self.states = {}
        self.incidents = []
        self.amount_draws = Counter()
        self.rejected_amount_draws = Counter()
        self.next_transaction_id = 1
        behavior = self.rng["behavior"]
        for customer_id, profile in profiles.items():
            multiplier = (
                config.active_multiplier if profile["active_member"] else config.inactive_multiplier
            )
            trend = behavior.gauss(0.0, config.trend_sd)
            self.states[customer_id] = CustomerState(
                baseline=behavior.gammavariate(config.gamma_shape, config.gamma_scale) * multiplier,
                trend=max(-config.trend_limit, min(config.trend_limit, trend)),
                app_preference=behavior.betavariate(
                    config.app_preference_alpha, config.app_preference_beta
                ),
            )

    def draw_amount(self, transaction_type, log_median):
        config = self.config
        for _ in range(10_000):
            self.amount_draws[transaction_type] += 1
            amount = round(self.rng["amounts"].lognormvariate(log_median, config.amount_log_sd) * 100)
            if config.min_amount_cents <= amount <= config.max_amount_cents:
                return amount
            self.rejected_amount_draws[transaction_type] += 1
        raise ValueError(f"Could not sample an amount for {transaction_type}. Widen the amount bounds.")

    def generate_month(self, customer_ids, month, month_index):
        config = self.config
        days = calendar.monthrange(month.year, month.month)[1]
        month_scale = days / 30
        activities = []
        transactions = []
        complaint_rng = self.rng["complaints"]
        transaction_rng = self.rng["transactions"]
        log_medians = tuple(math.log(amount) for amount in config.median_amounts_eur)

        for customer_id in customer_ids:
            state = self.states[customer_id]
            state.monthly_noise = (
                config.monthly_autocorrelation * state.monthly_noise
                + self.rng["behavior"].gauss(0.0, config.innovation_sd)
            )
            rate = state.baseline * math.exp(state.trend * month_index + state.monthly_noise)
            transaction_count = poisson(self.rng["counts"], rate * month_scale)
            login_rate = (
                config.login_baseline
                * (rate / config.login_reference_rate) ** config.login_rate_exponent
                * (config.login_preference_offset + state.app_preference)
                * month_scale
            )
            logins = poisson(self.rng["app"], login_rate)
            complaint_rate = config.complaint_rate
            if complaint_rng.random() < config.incident_probability:
                complaint_rate += config.incident_rate_increase
                self.incidents.append({"customer_id": customer_id, "month_start": month.isoformat()})
            complaints = poisson(complaint_rng, complaint_rate)
            activities.append(Activity(customer_id, month, logins, complaints))

            type_indices = transaction_rng.choices(
                range(len(config.transaction_types)),
                weights=config.transaction_weights,
                k=transaction_count,
            )
            mobile_probability = (
                config.mobile_base_probability + config.mobile_preference_weight * state.app_preference
                if logins > 0 else 0.0
            )
            for type_index in type_indices:
                transaction_type = config.transaction_types[type_index]
                channel_draw = transaction_rng.random()
                channel = "branch"
                if transaction_type == "cash_withdrawal":
                    if channel_draw < config.atm_probability:
                        channel = "ATM"
                elif channel_draw < mobile_probability:
                    channel = "mobile"
                transactions.append(Transaction(
                    self.next_transaction_id,
                    customer_id,
                    month + timedelta(days=transaction_rng.randrange(days)),
                    self.draw_amount(transaction_type, log_medians[type_index]),
                    transaction_type,
                    channel,
                ))
                self.next_transaction_id += 1

        return transactions, activities

    def apply_login_drift(self, transactions, activities):
        lowered_to_zero = set()
        drift_activities = []
        for activity in activities:
            retained = sum(
                self.rng["drift"].random() < self.config.login_retention
                for _ in range(activity.app_login_count)
            )
            if activity.app_login_count > 0 and retained == 0:
                lowered_to_zero.add(activity.customer_id)
            drift_activities.append(activity._replace(app_login_count=retained))

        drift_transactions = []
        switches = 0
        for transaction in transactions:
            if transaction.channel == "mobile" and transaction.customer_id in lowered_to_zero:
                transaction = transaction._replace(channel="branch")
                switches += 1
            drift_transactions.append(transaction)
        return drift_transactions, drift_activities, switches


def build_features(profiles, as_of, transactions, activities):
    window_start = shift_month(as_of, -6)
    recent_quarter = shift_month(as_of, -3)
    last_month = shift_month(as_of, -1)
    recent_90d = as_of - timedelta(days=90)
    features = {
        customer_id: {
            **profile, "as_of_date": as_of, "recency_days": None, "has_txn_6m": 0,
            "frequency_90d": 0, "monetary_90d_cents": 0, "has_txn_90d": 0,
            **dict.fromkeys(CHANNEL_COLUMNS.values(), 0),
            "txn_delta_3m": 0, "login_delta_3m": 0, "logins_last_month": 0,
            "logins_3m": 0, "complaints_3m": 0,
        }
        for customer_id, profile in profiles.items()
    }
    for transaction in transactions:
        row = features.get(transaction.customer_id)
        day = transaction.transaction_date
        if row is None or not window_start <= day < as_of:
            continue
        recency = (as_of - day).days
        if row["recency_days"] is None or recency < row["recency_days"]:
            row["recency_days"] = recency
        row["has_txn_6m"] = 1
        row["txn_delta_3m"] += 1 if day >= recent_quarter else -1
        if day >= recent_90d:
            row["has_txn_90d"] = 1
            row["frequency_90d"] += 1
            row["monetary_90d_cents"] += transaction.amount_eur_cents
            row[CHANNEL_COLUMNS[transaction.channel]] += 1

    for activity in activities:
        row = features.get(activity.customer_id)
        if row is None or not window_start <= activity.month_start < as_of:
            continue
        if activity.month_start >= recent_quarter:
            row["login_delta_3m"] += activity.app_login_count
            row["logins_3m"] += activity.app_login_count
            row["complaints_3m"] += activity.complaint_count
        else:
            row["login_delta_3m"] -= activity.app_login_count
        if activity.month_start == last_month:
            row["logins_last_month"] = activity.app_login_count

    for row in features.values():
        for column in CHANNEL_COLUMNS.values():
            row[column] /= row["frequency_90d"] or 1
    return list(features.values())


def generate(profiles, config):
    simulator = Simulator(profiles, config)
    split_rng = random.Random(config.split_seed)
    holdout_ids = sorted(split_rng.sample(
        sorted(profiles), math.ceil(len(profiles) * config.holdout_fraction)
    ))
    if config.monitoring_size > len(holdout_ids):
        raise ValueError(
            f"Monitoring needs {config.monitoring_size} holdout customers, "
            f"but the split contains {len(holdout_ids)}. Reduce --monitoring-size for a sample run."
        )
    monitoring_ids = sorted(split_rng.sample(holdout_ids, config.monitoring_size))
    monitoring_profiles = {customer_id: profiles[customer_id] for customer_id in monitoring_ids}

    transactions = []
    activities = []
    for index in range(6):
        month = shift_month(T0, index - 6)
        month_transactions, month_activities = simulator.generate_month(profiles, month, index)
        transactions.extend(month_transactions)
        activities.extend(month_activities)
    features = build_features(profiles, T0, transactions, activities)

    july_transactions, july_activities = simulator.generate_month(monitoring_ids, T0, 6)
    drift_transactions, drift_activities, switches = simulator.apply_login_drift(
        july_transactions, july_activities
    )
    monitoring = []
    for batch_id, (batch_transactions, batch_activities) in (
        ("stable", (july_transactions, july_activities)),
        ("login_drift", (drift_transactions, drift_activities)),
    ):
        for row in build_features(
            monitoring_profiles, T1, transactions + batch_transactions, activities + batch_activities
        ):
            monitoring.append({"batch_id": batch_id, **row})

    amounts_by_type = {name: [] for name in config.transaction_types}
    for transaction in transactions:
        amounts_by_type[transaction.transaction_type].append(transaction.amount_eur_cents)
    return {
        "transactions": (Transaction._fields, transactions),
        "customer_monthly_activity": (Activity._fields, activities),
        "customer_features": (("customer_id", "as_of_date", *MODEL_INPUT_COLUMNS), features),
        "monitoring_batches": (("batch_id", "customer_id", "as_of_date", *MODEL_INPUT_COLUMNS), monitoring),
    }, {
        "stream_seeds": simulator.seeds,
        "holdout_customer_ids": holdout_ids,
        "monitoring_customer_ids": monitoring_ids,
        "service_incidents": simulator.incidents,
        "july_monitoring": {
            "stable_logins": sum(activity.app_login_count for activity in july_activities),
            "drift_logins": sum(activity.app_login_count for activity in drift_activities),
            "mobile_to_branch_switches": switches,
        },
        "transaction_amounts": {
            name: {
                "main_window_p90_cents": (
                    sorted(amounts)[math.ceil(0.9 * len(amounts)) - 1] if amounts else None
                ),
                "draws_including_july": simulator.amount_draws[name],
                "rejected_draws_including_july": simulator.rejected_amount_draws[name],
                "resampling_rate_including_july": (
                    simulator.rejected_amount_draws[name] / simulator.amount_draws[name]
                    if simulator.amount_draws[name] else None
                ),
            }
            for name, amounts in amounts_by_type.items()
        },
    }


def data_dictionary(tables, config):
    def field(kind, unit, domain, definition, missing="Forbidden", source=PLAN):
        return {
            "type": kind, "unit": unit, "valid_values": domain,
            "missing": missing, "definition": definition, "source": source,
        }

    fields = {
        "customer_id": field("integer", "ID", "Positive unique Kaggle ID", "Customer key.", source=SOURCE),
        "credit_score": field("integer", "points", "Kaggle source values", "Customer credit score.", source=SOURCE),
        "country": field("string", "category", "Kaggle source values", "Recorded country.", source=SOURCE),
        "gender": field("string", "category", "Kaggle source values", "Recorded gender.", source=SOURCE),
        "age": field("integer", "years", "Kaggle source values", "Customer age.", source=SOURCE),
        "tenure": field("integer", "years", "Kaggle source values", "Customer tenure.", source=SOURCE),
        "balance": field("decimal", "Kaggle source units", "Kaggle source values", "Balance snapshot.", source=SOURCE),
        "products_number": field("integer", "products", "Kaggle source values", "Product count.", source=SOURCE),
        "credit_card": field("integer", "flag", [0, 1], "Credit card ownership flag.", source=SOURCE),
        "active_member": field("integer", "flag", [0, 1], "Active membership flag.", source=SOURCE),
        "estimated_salary": field("decimal", "Kaggle source units", "Kaggle source values", "Estimated salary.", source=SOURCE),
        "transaction_id": field("integer", "ID", "Unique positive integer in transactions", "Sequential transaction key."),
        "transaction_date": field("date", "day", "[2025-01-01, 2025-07-01)", "Uniformly sampled calendar day of the transaction month, serialized as ISO 8601."),
        "amount_eur_cents": field(
            "integer", "EUR cents", [config.min_amount_cents, config.max_amount_cents],
            "Rounded log-normal draw by transaction type. Draws outside the bounds are resampled.",
        ),
        "transaction_type": field("string", "category", list(config.transaction_types), "Categorical draw using the configured type probabilities."),
        "channel": field("string", "category", list(CHANNELS), "Draw from the channel rules for the transaction type and the customer's monthly login activity."),
        "month_start": field("date", "month", "First day of January through June 2025", "First calendar day of the activity month, serialized as ISO 8601."),
        "app_login_count": field("integer", "logins", "Nonnegative", "Poisson draw using customer activity, app preference, and the number of days in the month."),
        "complaint_count": field("integer", "complaints", "Nonnegative", "Poisson draw with a baseline rate and an increase during a simulated incident."),
        "as_of_date": field("date", "day", [T0.isoformat(), T1.isoformat()], "Exclusive cutoff for the feature window."),
        "recency_days": field("integer", "days", "1 through the length of the six-month window", "Cutoff date minus the latest transaction date within six months.", "Blank when there are zero transactions within six months."),
        "has_txn_6m": field("integer", "flag", [0, 1], "Whether the customer transacted in the six-month window."),
        "frequency_90d": field("integer", "transactions", "Nonnegative", "Transaction count in the 90 days before the cutoff."),
        "monetary_90d_cents": field("integer", "EUR cents", "Nonnegative", "Sum of transaction amounts in the 90 days before the cutoff."),
        "has_txn_90d": field("integer", "flag", [0, 1], "Whether the customer transacted in the 90-day window."),
        "txn_delta_3m": field("integer", "transactions", "Signed integer", "Latest three calendar months' transaction count minus the preceding three months' count."),
        "login_delta_3m": field("integer", "logins", "Signed integer", "Latest three calendar months' login count minus the preceding three months' count."),
        "logins_last_month": field("integer", "logins", "Nonnegative", "Login count in the latest calendar month."),
        "logins_3m": field("integer", "logins", "Nonnegative", "Total logins in the latest three calendar months."),
        "complaints_3m": field("integer", "complaints", "Nonnegative", "Total complaints in the latest three calendar months."),
        "batch_id": field("string", "category", ["stable", "login_drift"], "Monitoring scenario. Both batches contain the same holdout customers."),
    }
    for channel, column in CHANNEL_COLUMNS.items():
        fields[column] = field(
            "float", "proportion", [0, 1],
            f"Number of {channel} transactions divided by frequency_90d. Zero when the denominator is zero.",
        )
    keys = {
        "transactions": ["transaction_id"],
        "customer_monthly_activity": ["customer_id", "month_start"],
        "customer_features": ["customer_id", "as_of_date"],
        "monitoring_batches": ["batch_id", "customer_id", "as_of_date"],
    }
    return {
        name: {
            "key": keys[name],
            "columns": {column: fields[column] for column in columns},
        }
        for name, (columns, _) in tables.items()
    }


def write_run(output_dir, tables, config, metadata):
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"run-{uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=output_dir) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        for name, (columns, rows) in tables.items():
            with (staging / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(columns)
                writer.writerows(
                    tuple(row[column] for column in columns) if isinstance(row, dict) else row
                    for row in rows
                )
        files = {
            "data_dictionary.json": data_dictionary(tables, config),
            "run_metadata.json": metadata,
        }
        for name, contents in files.items():
            (staging / name).write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
        os.rename(staging, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "raw" / SOURCE)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "generate")
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--split-seed", type=int, default=Config.split_seed)
    parser.add_argument("--sample-size", type=int, help="Use a fixed random subset for a trial run.")
    parser.add_argument("--monitoring-size", type=int, default=Config.monitoring_size)
    parser.add_argument("--active-multiplier", type=float, default=Config.active_multiplier)
    parser.add_argument("--inactive-multiplier", type=float, default=Config.inactive_multiplier)
    parser.add_argument("--monthly-autocorrelation", type=float, default=Config.monthly_autocorrelation)
    parser.add_argument("--login-retention", type=float, default=Config.login_retention)
    parser.add_argument("--min-amount-cents", type=int, default=Config.min_amount_cents)
    parser.add_argument("--max-amount-cents", type=int, default=Config.max_amount_cents)
    args = parser.parse_args()
    config = Config(
        seed=args.seed, split_seed=args.split_seed, monitoring_size=args.monitoring_size,
        active_multiplier=args.active_multiplier, inactive_multiplier=args.inactive_multiplier,
        monthly_autocorrelation=args.monthly_autocorrelation, login_retention=args.login_retention,
        min_amount_cents=args.min_amount_cents, max_amount_cents=args.max_amount_cents,
    )
    if config.monitoring_size <= 0:
        parser.error("--monitoring-size must be positive.")
    if not 0 <= config.login_retention <= 1:
        parser.error("--login-retention must be between 0 and 1.")
    if not -1 < config.monthly_autocorrelation < 1:
        parser.error("--monthly-autocorrelation must be strictly between -1 and 1.")
    if any(
        not math.isfinite(multiplier) or multiplier <= 0
        for multiplier in (config.active_multiplier, config.inactive_multiplier)
    ):
        parser.error("Activity multipliers must be positive and finite.")
    if not 0 < config.min_amount_cents < config.max_amount_cents:
        parser.error("Amount bounds must be positive and increasing.")

    try:
        profiles = load_profiles(args.input)
        customer_ids = sorted(profiles)
        if args.sample_size is not None:
            if not 1 <= args.sample_size <= len(customer_ids):
                parser.error("--sample-size must be between one and the number of input profiles.")
            customer_ids = sorted(random.Random(config.split_seed).sample(customer_ids, args.sample_size))
        profiles = {customer_id: profiles[customer_id] for customer_id in customer_ids}
        tables, details = generate(profiles, config)
        metadata = {
            "generator_version": VERSION,
            "parameter_source": PLAN,
            "parameter_status": "Initial scenario assumptions",
            "input_file": args.input.name,
            "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "config": asdict(config),
            "sample_size": args.sample_size,
            "main_window_start": shift_month(T0, -6).isoformat(),
            "t0": T0.isoformat(),
            "monitoring_window_start": shift_month(T1, -6).isoformat(),
            "t1": T1.isoformat(),
            "model_input_columns": MODEL_INPUT_COLUMNS,
            "row_counts": {name: len(rows) for name, (_, rows) in tables.items()},
            **details,
        }
        destination = write_run(args.output_dir, tables, config, metadata)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for name, count in metadata["row_counts"].items():
        print(f"{name}: {count:,} rows")
    print(f"Output: {destination}")


if __name__ == "__main__":
    main()
