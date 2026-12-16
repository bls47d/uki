"""Train an offline salary model and package it with normalized E5 vectors."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from uki.market.semantic import fit_ridge, predict


MIN_MONTHLY_KZT = 65_000

NON_MONTHLY = re.compile(
    r"hourly|daily|weekly|annual(?:ly)?|per (?:hour|day|week|year|project|task|shift)"
    r"|в (?:час|день|неделю|год)|за (?:\d+\s+)?(?:час|день|неделю|год|проект|смену|задание)",
    re.I,
)
FOREIGN_CURRENCY = re.compile(
    r"[$€₽£¥]|\b(?:USD|EUR|RUB|GBP|CNY|UZS|USDT|доллар\w*|евро|рубл\w*)\b", re.I
)
SALARY_ESTIMATE = re.compile(
    r"\b(?:salary estimate|estimated salary|оценка (?:зарплаты|оклада|оплаты))\b", re.I
)

VACANCY_OWNERSHIP = re.compile(
    r"\b(?:own (?:the |our )?(?:technical |product )?(?:roadmap|architecture|delivery|strategy|production)|"
    r"lead (?:a |the |our |cross[- ]functional )?(?:team|engineering team|technical team)|"
    r"technical direction|technical strategy|team leadership|end[- ]to[- ]end ownership|"
    r"drive (?:delivery|strategy|architecture)|set technical direction|"
    r"управлен\w* команд\w*|руковод\w* команд\w*|отвечать за архитектур\w*|"
    r"отвечать за результат\w*|стратег\w+ развити\w+)\b",
    re.I,
)
INTERNSHIP_TITLE = re.compile(r"\b(?:intern(?:ships?)?|trainee|стаж[её]р\w*|стажировк\w*)\b", re.I)



def comparable_offer(row):
    evidence = row.get("salary_raw") or ""
    return (
        row["market"] == "domestic"
        and row.get("employment") != "part_time"
        and not row.get("flag")
        and row.get("currency") in (None, "KZT")
        and row.get("period") in (None, "month")
        and not (NON_MONTHLY.search(evidence) or SALARY_ESTIMATE.search(evidence)
                 or FOREIGN_CURRENCY.search(evidence))
    )


def regression_candidate(row):
    return row["range_type"] == "undisclosed" and comparable_offer(row)


def monthly_pay(row):
    """Normalize advertised domestic pay and convert ranges to midpoints."""
    if not comparable_offer(row):
        return np.nan
    low, high = row.get("salary_low"), row.get("salary_high")
    # Apply the floor to stated amounts before inventing an endpoint.
    if row.get("currency") is None and any(
        amount is not None and amount < MIN_MONTHLY_KZT for amount in (low, high)
    ):
        return np.nan
    kind = row["range_type"]
    if kind == "lower_only" and low is not None and low > 0:
        high = low + 200_000
    elif kind == "upper_only" and high is not None and high > 0:
        low = max(0, high - 300_000)
    elif kind in {"closed", "exact"}:
        if low is None or high is None or low <= 0 or high > 6 * low:
            return np.nan
    else:
        return np.nan
    if low > high:
        return np.nan
    amount = (low + high) / 2
    return amount if MIN_MONTHLY_KZT <= amount <= 12_000_000 else np.nan


def build_index(rows, vectors, output, validation_start, validation_end, matching_scope=None):
    if not rows or vectors.shape != (len(rows), 384):
        raise ValueError("Expected one 384-value E5 Small vector per vacancy")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Vacancy vectors must be normalized")
    pay = np.array([monthly_pay(row) for row in rows])
    undisclosed = np.array([regression_candidate(row) for row in rows], dtype=bool)
    eligible = np.isfinite(pay) | undisclosed
    if not eligible.any():
        raise ValueError("No vacancies eligible for the pay index")
    rows = [row for row, keep in zip(rows, eligible, strict=True) if keep]
    vectors, pay, undisclosed = vectors[eligible], pay[eligible], undisclosed[eligible]
    dates = np.array([row["date"] for row in rows])
    train = np.flatnonzero(dates < validation_start)
    validation = np.flatnonzero(
        (dates >= validation_start) & (dates < validation_end) & np.isfinite(pay)
    )
    features = vectors.astype(float)
    center, coef, pay_mean, penalty = fit_ridge(features, pay, train, validation, refit=True)
    forecasts = predict(features, center, coef, pay_mean)
    matching_scope = matching_scope or {}
    scope_rows = [matching_scope.get(str(row.get("id")), {}) for row in rows]
    scope_labels = [scope.get("level", "") if isinstance(scope, dict) else scope for scope in scope_rows]
    minimum_years = [scope.get("minimum_experience_years") if isinstance(scope, dict) else None
                     for scope in scope_rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        np.savez_compressed(
            file, vectors=vectors.astype(np.float32), pay=pay,
            family=np.array([row["family"] for row in rows]), matching_scope=np.array(scope_labels),
            minimum_experience_years=np.array(minimum_years, dtype=float),
            vacancy_ownership=np.array([
                isinstance(scope, dict) and (
                    bool(scope.get("ownership")) or bool(VACANCY_OWNERSHIP.search(scope.get("description") or ""))
                ) for scope in scope_rows
            ]),
            vacancy_internship=np.array([
                isinstance(scope, dict) and (
                    bool(scope.get("internship")) or bool(INTERNSHIP_TITLE.search(scope.get("title") or ""))
                ) for scope in scope_rows
            ]),
            undisclosed=undisclosed,
            predictions=forecasts, penalty=penalty, coefficients=coef,
            feature_center=center, training_pay_mean=pay_mean,
        )
    return penalty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matching-scope", type=Path)
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--validation-end", required=True)
    args = parser.parse_args()
    rows = json.loads(args.rows.read_text())
    vectors = np.load(args.vectors, allow_pickle=False)
    matching_scope = json.loads(args.matching_scope.read_text()) if args.matching_scope else None
    penalty = build_index(rows, vectors, args.output, args.validation_start,
                          args.validation_end, matching_scope)
    with np.load(args.output, allow_pickle=False) as index:
        indexed = len(index["pay"])
    print(f"Saved {indexed} of {len(rows)} vacancies with ridge penalty {penalty:g} to {args.output}")


if __name__ == "__main__":
    main()
