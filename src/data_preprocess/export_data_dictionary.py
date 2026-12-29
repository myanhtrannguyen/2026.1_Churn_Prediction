"""Export the two JSON data dictionaries to one Markdown file and one Excel workbook.

The JSON files stay the single source; this script only changes the format.

Usage (from the repository root):
    python src/data_preprocess/export_data_dictionary.py
Writes docs/data_dictionary.md and docs/data_dictionary.xlsx.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_JSON = ROOT / "data" / "raw" / "data_dictionary.json"
GENERATED_JSON = ROOT / "data" / "generate" / "data_dictionary.json"
METADATA_JSON = ROOT / "data" / "generate" / "run_metadata.json"
MD_PATH = ROOT / "docs" / "data_dictionary.md"
XLSX_PATH = ROOT / "docs" / "data_dictionary.xlsx"

# config key -> (what it controls, fields it affects). Values are read from run_metadata.json.
PARAMETERS = {
    "gamma_shape": ("Shape of the Gamma distribution of customers' base transaction rate", "transactions"),
    "gamma_scale": ("Scale of that distribution; shape x scale = 8 transactions per 30 days", "transactions"),
    "active_multiplier": ("Rate multiplier for active members", "transactions, logins"),
    "inactive_multiplier": ("Rate multiplier for inactive members", "transactions, logins"),
    "trend_sd": ("Standard deviation of each customer's monthly trend (log scale)", "transactions, logins"),
    "trend_limit": ("Largest allowed monthly trend, up or down (log scale)", "transactions, logins"),
    "monthly_autocorrelation": ("How much one month's deviation carries into the next (AR(1))", "transactions, logins"),
    "innovation_sd": ("Standard deviation of the new monthly noise", "transactions, logins"),
    "app_preference_alpha": ("Alpha of the Beta distribution of app preference p", "app_login_count, channel"),
    "app_preference_beta": ("Beta of that distribution", "app_login_count, channel"),
    "login_baseline": ("Mean logins per 30 days for a customer at the reference rate, before the preference term", "app_login_count"),
    "login_reference_rate": ("Transaction rate at which the login baseline applies", "app_login_count"),
    "login_rate_exponent": ("How strongly logins follow the transaction rate", "app_login_count"),
    "login_preference_offset": ("Constant added to the app preference p", "app_login_count"),
    "complaint_rate": ("Mean complaints per customer-month (Poisson)", "complaint_count"),
    "incident_probability": ("Chance of a service incident per customer-month", "complaint_count"),
    "incident_rate_increase": ("Rise in the complaint rate during an incident", "complaint_count"),
    "transaction_types": ("Transaction types", "transaction_type"),
    "transaction_weights": ("Probability of each type, in the order above", "transaction_type"),
    "median_amounts_eur": ("Median amount in EUR for each type, in the order above", "amount_eur_cents"),
    "amount_log_sd": ("Log-scale standard deviation of amounts (log-normal)", "amount_eur_cents"),
    "min_amount_cents": ("Smallest allowed amount, in cents", "amount_eur_cents"),
    "max_amount_cents": ("Largest allowed amount, in cents", "amount_eur_cents"),
    "mobile_base_probability": ("Mobile share of payments and transfers when p = 0", "channel"),
    "mobile_preference_weight": ("Extra mobile share as p goes from 0 to 1", "channel"),
    "atm_probability": ("ATM share of cash withdrawals", "channel"),
    "login_retention": ("Share of July logins kept in the login-drift batch", "monitoring_batches"),
    "monitoring_size": ("Customers per monitoring batch", "monitoring_batches"),
    "holdout_fraction": ("Share of customers held out for testing", "data split"),
    "seed": ("Random seed of the simulation", "all generated tables"),
    "split_seed": ("Random seed of the data split", "data split"),
}
NUMERIC = ("integer", "float", "decimal")
PARAMETER_COLUMNS = ["Parameter", "Value", "What it controls", "Used for"]

# table -> (file it describes, origin, what one row is)
TABLES = {
    "bank_customer_churn": (
        "data/raw/Bank Customer Churn Prediction.csv",
        "Observed (Kaggle)",
        "One bank customer",
    ),
    "transactions": (
        "data/generate/transactions.csv",
        "Synthetic",
        "One completed transaction, January to June 2025",
    ),
    "customer_monthly_activity": (
        "data/generate/customer_monthly_activity.csv",
        "Synthetic",
        "One customer in one calendar month",
    ),
    "customer_features": (
        "data/generate/customer_features.csv",
        "Kaggle profile columns plus synthetic behaviour columns",
        "One customer at the cutoff date 2025-07-01",
    ),
    "monitoring_batches": (
        "data/generate/monitoring_batches.csv",
        "Kaggle profile columns plus synthetic behaviour columns",
        "One customer in one monitoring batch at 2025-08-01",
    ),
}
COLUMNS = [
    "Column",
    "Type",
    "Unit",
    "Valid values or range",
    "Missing values",
    "Generation logic, definition or assumption",
    "Source",
]


def _valid(field: dict[str, Any]) -> str:
    valid = field["valid_values"]
    labels = field.get("value_labels")
    if labels:
        text = ", ".join(f"{k} = {v}" for k, v in labels.items())
    elif isinstance(valid, list) and len(valid) == 2 and field["unit"] != "flag" and field["type"] in NUMERIC:
        text = f"{valid[0]} to {valid[1]}"
    else:
        text = ", ".join(map(str, valid)) if isinstance(valid, list) else str(valid)
    observed = field.get("observed_range")
    if observed is not None:
        text += f" (observed: {observed['min']} to {observed['max']})"
    return text


def load_tables() -> dict[str, pd.DataFrame]:
    """One tidy frame per table, in the order of TABLES."""
    merged: dict[str, Any] = {}
    for path in (RAW_JSON, GENERATED_JSON):
        merged.update(json.loads(path.read_text(encoding="utf-8")))
    out = {}
    for table in TABLES:
        columns = merged[table]["columns"]
        out[table] = pd.DataFrame(
            [
                [
                    name,
                    f["type"],
                    f["unit"],
                    _valid(f),
                    f["missing"],
                    f["definition"],
                    f["source"],
                ]
                for name, f in columns.items()
            ],
            columns=COLUMNS,
        )
    return out


def load_parameters() -> pd.DataFrame:
    """Every simulation parameter with the value used in the delivered run."""
    config = json.loads(METADATA_JSON.read_text(encoding="utf-8"))["config"]
    if set(config) != set(PARAMETERS):
        raise ValueError(f"Undocumented parameters: {set(config) ^ set(PARAMETERS)}")
    rows = []
    for key, (meaning, used_for) in PARAMETERS.items():
        value = config[key]
        text = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
        rows.append([key, text, meaning, used_for])
    return pd.DataFrame(rows, columns=PARAMETER_COLUMNS)


def _markdown_table(frame: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    for row in frame.itertuples(index=False, name=None):
        cells = [str(c).replace("|", "\\|").replace("\n", " ") for c in row]
        cells[0] = f"`{cells[0]}`"
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def to_markdown(tables: dict[str, pd.DataFrame], parameters: pd.DataFrame) -> str:
    total = sum(len(t) for t in tables.values())
    lines = [
        "# Data dictionary",
        "",
        f"{len(tables)} tables, {total} documented columns. Exported from `data/raw/data_dictionary.json` and "
        "`data/generate/data_dictionary.json` by `src/data_preprocess/export_data_dictionary.py`; "
        "the same content is in `docs/data_dictionary.xlsx`.",
        "",
        "All tables join on `customer_id`. Every simulated parameter and its reasoning is in "
        "[generate_plan.md](generate_data_plan/generate_plan.md).",
        "",
        "| Table | File | Origin | One row is | Columns |",
        "|---|---|---|---|---:|",
    ]
    for name, frame in tables.items():
        file, origin, row = TABLES[name]
        lines.append(f"| [{name}](#{name}) | `{file}` | {origin} | {row} | {len(frame)} |")
    for name, frame in tables.items():
        lines += ["", f"## {name}", "", *_markdown_table(frame)]
    lines += [
        "",
        "## Simulation parameters",
        "",
        "Values used for the delivered run (`data/generate/run_metadata.json`, generator version 1.0.0). They are "
        "scenario assumptions chosen by the team, not estimates from real customer data. No churn information is "
        "used by the generator. How they compare with the generated data and with published figures is in "
        "[synthetic_data_realism.md](synthetic_data_realism.md).",
        "",
        *_markdown_table(parameters),
    ]
    return "\n".join(lines) + "\n"


def write_excel(tables: dict[str, pd.DataFrame], parameters: pd.DataFrame, path: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill

    overview = pd.DataFrame(
        [[n, *TABLES[n], len(f)] for n, f in tables.items()],
        columns=["Table", "File", "Origin", "One row is", "Columns"],
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        overview.to_excel(writer, sheet_name="Overview", index=False)
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
        parameters.to_excel(writer, sheet_name="Simulation parameters", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="257DE0")
            for column in sheet.columns:
                longest = max(len(str(c.value or "")) for c in column)
                sheet.column_dimensions[column[0].column_letter].width = min(max(longest + 2, 12), 60)
                for cell in column:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")


def main() -> None:
    tables = load_tables()
    parameters = load_parameters()
    MD_PATH.write_text(to_markdown(tables, parameters), encoding="utf-8")
    write_excel(tables, parameters, XLSX_PATH)
    print(f"Wrote {MD_PATH.relative_to(ROOT)} and {XLSX_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
