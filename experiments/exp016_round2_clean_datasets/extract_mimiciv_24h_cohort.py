#!/usr/bin/env python3
"""
Leak-Free 24-Hour Adult First-ICU-Stay Cohort Extractor for Official PhysioNet MIMIC-IV v2.2.

Cohort inclusion criteria (standard MIMIC-IV mortality benchmark, zero terminal leakage):
  1. Official MIMIC-IV v2.2 tables (hosp/patients, hosp/admissions, icu/icustays,
     hosp/labevents, icu/chartevents).
  2. Adult patients: anchor_age >= 18.
  3. First ICU stay per unique subject_id (ordered by earliest intime) -> 1 row = 1 patient.
  4. Minimum ICU stay >= 24 hours (los >= 1.0 day and outtime >= intime + 24h) AND
     patient strictly alive past the 24h observation window (deathtime is NaT or
     deathtime > intime + 24h) -> eliminates agonal/terminal vital-sign leakage.
  5. Strict observation window [intime, intime + 24h] for both blood labs and ICU vitals,
     with physiological plausibility filtering to remove charting artifacts.
  6. Target: admissions.hospital_expire_flag (in-hospital mortality).
  7. Exact 39 raw clinical predictors: 3 demographics + 7 blood labs x 3 (Mean, Min, Max)
     + 5 ICU vitals x 3 (Mean, Min, Max). Missing cells are preserved as NaN for
     train-only median imputation during modeling (no pre-split imputation).
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

MIMIC_DIR = Path("/tmp/mimiciv_2_2")
OUT_CSV = Path("/tmp/mimiciv_2_2/mimiciv_2_2_icu24h_cohort.csv")
OUT_SUMMARY = Path(
    "/home/antigravity/hsic-he-research/experiments/exp016_round2_clean_datasets/mimiciv_2_2_cohort_summary.json"
)
OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

# Official MIT-LCP MIMIC-IV v2.2 itemid mappings & physiological bounds
LAB_SPEC = {
    "BUN": ({51006, 52647}, (1.0, 300.0)),
    "Creatinine": ({50912, 52546}, (0.1, 30.0)),
    "Glucose": ({50931, 50809, 52569}, (20.0, 1000.0)),
    "Hemoglobin": ({51222, 50811}, (3.0, 25.0)),
    "Potassium": ({50971, 50822, 52610}, (1.5, 12.0)),
    "Sodium": ({50983, 50824, 52623}, (100.0, 190.0)),
    "WBC": ({51301, 51300, 51755}, (0.1, 300.0)),
}

VITAL_SPEC = {
    "HeartRate": ({220045}, (20.0, 260.0)),
    "RespRate": ({220210, 224690}, (4.0, 70.0)),
    "SpO2": ({220277}, (50.0, 100.0)),
    "SysBP": ({220050, 220179}, (30.0, 280.0)),
    "DiasBP": ({220051, 220180}, (10.0, 200.0)),
}


def map_race(val: str) -> str:
    s = str(val).upper()
    if "WHITE" in s:
        return "White"
    if "BLACK" in s:
        return "Black"
    if "HISPANIC" in s or "LATINO" in s:
        return "Hispanic"
    if "ASIAN" in s:
        return "Asian"
    return "Other"


def stream_aggregate(
    gz_path: Path,
    id_col: str,
    cohort_times: pd.DataFrame,
    spec: dict,
    chunksize: int = 2_000_000,
) -> pd.DataFrame:
    """Stream a large MIMIC-IV events table and compute exact Mean/Min/Max in [intime, intime+24h]."""
    itemid_to_var = {}
    lo_map = {}
    hi_map = {}
    for var, (ids, bounds) in spec.items():
        lo_map[var] = bounds[0]
        hi_map[var] = bounds[1]
        for iid in ids:
            itemid_to_var[iid] = var
    valid_itemids = set(itemid_to_var.keys())

    # Map id_col -> intime for vectorized window check
    id_set = set(cohort_times[id_col].values)
    intime_map = cohort_times.set_index(id_col)["intime"]

    # Accumulators keyed by (id_val, var_name) -> [sum, count, min, max]
    sums = {}
    cnts = {}
    mins = {}
    maxs = {}

    usecols = [id_col, "itemid", "charttime", "valuenum"]
    t0 = time.time()
    n_chunks = 0
    n_kept = 0

    for chunk in pd.read_csv(
        gz_path,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
    ):
        n_chunks += 1
        chunk = chunk[chunk["itemid"].isin(valid_itemids)]
        if chunk.empty:
            continue
        chunk = chunk.dropna(subset=[id_col, "valuenum", "charttime"])
        if chunk.empty:
            continue
        chunk[id_col] = chunk[id_col].astype(np.int64)
        chunk = chunk[chunk[id_col].isin(id_set)]
        if chunk.empty:
            continue

        chunk["var"] = chunk["itemid"].map(itemid_to_var)
        # Physiological bounds filter (vectorized dict map)
        lo = chunk["var"].map(lo_map)
        hi = chunk["var"].map(hi_map)
        chunk = chunk[(chunk["valuenum"] >= lo) & (chunk["valuenum"] <= hi)]
        if chunk.empty:
            continue

        ct = pd.to_datetime(chunk["charttime"], errors="coerce")
        it = chunk[id_col].map(intime_map)
        dt_ns = (ct - it).dt.total_seconds()
        mask = (dt_ns >= 0.0) & (dt_ns <= 86400.0)
        chunk = chunk[mask]
        if chunk.empty:
            continue

        n_kept += len(chunk)
        g = chunk.groupby([id_col, "var"])["valuenum"].agg(["sum", "count", "min", "max"])
        for (eid, var), row in g.iterrows():
            key = (eid, var)
            if key not in cnts:
                sums[key] = float(row["sum"])
                cnts[key] = int(row["count"])
                mins[key] = float(row["min"])
                maxs[key] = float(row["max"])
            else:
                sums[key] += float(row["sum"])
                cnts[key] += int(row["count"])
                if row["min"] < mins[key]:
                    mins[key] = float(row["min"])
                if row["max"] > maxs[key]:
                    maxs[key] = float(row["max"])

        if n_chunks % 25 == 0:
            print(f"  [{gz_path.name}] chunk {n_chunks}, kept={n_kept:,} ({time.time()-t0:.1f}s)", flush=True)

    print(f"  [{gz_path.name}] DONE: {n_chunks} chunks, kept={n_kept:,} events in {time.time()-t0:.1f}s", flush=True)

    # Assemble wide table indexed by cohort_times[id_col]
    eids = cohort_times[id_col].values
    out = pd.DataFrame({id_col: eids})
    for var in spec.keys():
        m_arr = np.full(len(eids), np.nan, dtype=np.float64)
        lo_arr = np.full(len(eids), np.nan, dtype=np.float64)
        hi_arr = np.full(len(eids), np.nan, dtype=np.float64)
        for idx, eid in enumerate(eids):
            k = (eid, var)
            if k in cnts:
                m_arr[idx] = sums[k] / cnts[k]
                lo_arr[idx] = mins[k]
                hi_arr[idx] = maxs[k]
        out[f"{var}_Mean"] = m_arr
        out[f"{var}_Min"] = lo_arr
        out[f"{var}_Max"] = hi_arr
    return out


def main():
    t_start = time.time()
    print("=== Step 1: Building leak-free adult first-ICU-stay cohort (MIMIC-IV v2.2) ===", flush=True)
    pat = pd.read_csv(
        MIMIC_DIR / "hosp/patients.csv.gz",
        usecols=["subject_id", "gender", "anchor_age"],
    )
    adm = pd.read_csv(
        MIMIC_DIR / "hosp/admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "admittime", "deathtime", "race", "hospital_expire_flag"],
    )
    icu = pd.read_csv(
        MIMIC_DIR / "icu/icustays.csv.gz",
        usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime", "los"],
    )
    n_total_stays = len(icu)
    n_unique_icu_subjects = int(icu["subject_id"].nunique())

    icu["intime"] = pd.to_datetime(icu["intime"])
    icu["outtime"] = pd.to_datetime(icu["outtime"])
    adm["deathtime"] = pd.to_datetime(adm["deathtime"])

    # Deduplicate to FIRST ICU stay per unique subject_id
    icu_first = icu.sort_values(["subject_id", "intime"]).drop_duplicates(subset=["subject_id"], keep="first")
    df = icu_first.merge(pat, on="subject_id", how="inner").merge(adm, on=["subject_id", "hadm_id"], how="inner")
    n_first_stays = len(df)

    # Inclusion 1: Adult (anchor_age >= 18)
    df = df[df["anchor_age"] >= 18].copy()
    n_adults = len(df)

    # Inclusion 2: ICU stay >= 24 hours AND alive beyond 24h observation window
    stay_hours = (df["outtime"] - df["intime"]).dt.total_seconds() / 3600.0
    alive_past_24h = df["deathtime"].isna() | ((df["deathtime"] - df["intime"]).dt.total_seconds() > 86400.0)
    df = df[(df["los"] >= 1.0) & (stay_hours >= 24.0) & alive_past_24h].copy().reset_index(drop=True)
    n_eligible_24h = len(df)

    df["race_group"] = df["race"].apply(map_race)
    df["Target_Mortality"] = df["hospital_expire_flag"].astype(int)

    print(
        f"Cohort funnel: {n_total_stays:,} total stays -> {n_first_stays:,} first stays "
        f"-> {n_adults:,} adults -> {n_eligible_24h:,} eligible >=24h & alive@24h "
        f"(mortality={df['Target_Mortality'].mean()*100:.2f}%)",
        flush=True,
    )

    print("\n=== Step 2: Streaming hosp/labevents.csv.gz [intime, intime+24h] ===", flush=True)
    lab_df = stream_aggregate(
        MIMIC_DIR / "hosp/labevents.csv.gz",
        id_col="hadm_id",
        cohort_times=df[["hadm_id", "intime"]].drop_duplicates(subset=["hadm_id"]),
        spec=LAB_SPEC,
    )

    print("\n=== Step 3: Streaming icu/chartevents.csv.gz [intime, intime+24h] ===", flush=True)
    vital_df = stream_aggregate(
        MIMIC_DIR / "icu/chartevents.csv.gz",
        id_col="stay_id",
        cohort_times=df[["stay_id", "intime"]],
        spec=VITAL_SPEC,
    )

    full = df[["subject_id", "hadm_id", "stay_id", "Target_Mortality", "anchor_age", "gender", "race_group"]].merge(
        lab_df, on="hadm_id", how="left"
    ).merge(vital_df, on="stay_id", how="left")

    # Require at least one vital sign AND at least one lab in the first 24h (eliminates unmonitored/empty stays)
    vital_means = [f"{v}_Mean" for v in VITAL_SPEC.keys()]
    lab_means = [f"{v}_Mean" for v in LAB_SPEC.keys()]
    has_vital = full[vital_means].notna().any(axis=1)
    has_lab = full[lab_means].notna().any(axis=1)
    full = full[has_vital & has_lab].copy().reset_index(drop=True)
    n_final = len(full)

    # Sanity-check zero agonal leakage (no HR=0, no SpO2<50, mortality realistic)
    vital_check = {}
    for col in ["SpO2_Min", "HeartRate_Min", "SysBP_Min", "RespRate_Min", "BUN_Mean", "Creatinine_Mean"]:
        d1 = full.loc[full["Target_Mortality"] == 1, col].dropna()
        d0 = full.loc[full["Target_Mortality"] == 0, col].dropna()
        vital_check[col] = {
            "dead_mean": round(float(d1.mean()), 2),
            "dead_q05": round(float(d1.quantile(0.05)), 2),
            "dead_min": round(float(d1.min()), 2),
            "alive_mean": round(float(d0.mean()), 2),
            "alive_q05": round(float(d0.quantile(0.05)), 2),
        }

    # Exact feature list (39 raw predictors)
    raw_predictors = (
        ["anchor_age", "gender", "race_group"]
        + [f"{v}_{s}" for v in LAB_SPEC.keys() for s in ["Mean", "Min", "Max"]]
        + [f"{v}_{s}" for v in VITAL_SPEC.keys() for s in ["Mean", "Min", "Max"]]
    )
    assert len(raw_predictors) == 39, f"Expected 39 predictors, got {len(raw_predictors)}"
    missing_pct = {c: round(float(full[c].isna().mean() * 100.0), 2) for c in raw_predictors}

    full.to_csv(OUT_CSV, index=False)

    summary = {
        "source": "PhysioNet MIMIC-IV v2.2",
        "window": "[intime, intime + 24h]",
        "funnel": {
            "total_icustays": n_total_stays,
            "unique_icu_subjects": n_unique_icu_subjects,
            "first_icu_stays": n_first_stays,
            "adult_first_stays": n_adults,
            "eligible_ge24h_alive_at_24h": n_eligible_24h,
            "final_with_ge1_vital_and_ge1_lab": n_final,
        },
        "unique_subjects": int(full["subject_id"].nunique()),
        "positive_count": int(full["Target_Mortality"].sum()),
        "positive_rate_pct": round(float(full["Target_Mortality"].mean() * 100.0), 2),
        "n_raw_predictors": len(raw_predictors),
        "raw_predictors": raw_predictors,
        "missing_pct_before_train_imputation": missing_pct,
        "complete_case_count": int(full[raw_predictors].notna().all(axis=1).sum()),
        "vital_leakage_check": vital_check,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print("\n=== EXTRACTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
