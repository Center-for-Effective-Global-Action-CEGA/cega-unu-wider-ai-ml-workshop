"""Builds the derived, non-identifying household extract committed to this repo
(e.g. ng_2018_households.csv) from a country's raw DHS Household Recode (HR) and
Person Recode (PR) files.

This script is NOT run by any workshop notebook and is not meant to be run by
participants -- DHS microdata is not redistributed in raw form. It documents how
the committed CSV was produced, for anyone who wants to regenerate it, audit it,
or add another country: point RAW_HR/RAW_PR at your own registered DHS download
(e.g. the HR/PR .DTA files from https://dhsprogram.com/data/, standard recode
format) and run this file; everything downstream only ever sees the CSV output,
which carries no household ID, cluster ID, or geographic coordinate of any kind.

Variable codes below were verified directly against the .dta files' own embedded
value labels (via pyreadstat), not guessed from a codebook. hv206-hv212 (binary
asset ownership), hv101/hv108 (PR head-of-household/education), hv270/hv271
(wealth quintile/index), and the leading-digit grouping of hv205/hv215
(toilet/roof) all check out identically across Nigeria's 2018 DHS-7 recode and
Ghana's 2022 DHS-8 recode. hv226 (cooking fuel) does NOT: DHS-8 inserted "solar
energy" as its own code and renumbered everything after it, shifting charcoal
from 7->10 and wood from 8->11, so FUEL_GROUPS below is Ghana-specific --
spot-check a new country's value labels the same way before trusting it blindly.
"""
import pandas as pd
import pyreadstat

# Point these at your own registered DHS download before running.
COUNTRY = "gh"
YEAR = 2022
RAW_HR = "/Users/mustafazahid/Downloads/GH_2022_DHS_12292026_1656_244513/GHHR8CDT/GHHR8CFL.DTA"
RAW_PR = "/Users/mustafazahid/Downloads/GH_2022_DHS_12292026_1656_244513/GHPR8CDT/GHPR8CFL.DTA"

HR_COLS = ["hv001", "hv002", "hv009", "hv025", "hv205", "hv206", "hv207", "hv208",
           "hv209", "hv210", "hv211", "hv212", "hv215", "hv226", "hv270", "hv271"]
PR_COLS = ["hv001", "hv002", "hv101", "hv108"]

# DHS groups roof/toilet codes by leading digit: 1x = natural/none, 2x = rudimentary,
# 3x = finished/flush (see hv215/hv205 value labels) -- reused directly rather than
# inventing a new grouping.
ROOF_GROUPS = {1: "natural", 2: "rudimentary", 3: "finished"}
TOILET_GROUPS = {1: "flush", 2: "pit_latrine", 3: "no_facility", 4: "other"}
# hv226 type of cooking fuel, Ghana 2022 (DHS-8) codes: 1 electricity, 2 solar
# energy, 3 LPG, 4 piped natural gas, 5 biogas -> "gas" (clean fuels); 10
# charcoal -> "charcoal"; 11 wood -> "firewood"; everything else (alcohol,
# gasoline/diesel, kerosene, coal, straw, crop residue, dung, processed
# biomass, garbage, sawdust, none, other) -> "other".
FUEL_GROUPS = {
    1: "gas", 2: "gas", 3: "gas", 4: "gas", 5: "gas",
    6: "other", 7: "other", 8: "other", 9: "other",
    10: "charcoal",
    11: "firewood",
    12: "other", 13: "other", 14: "other", 15: "other", 16: "other", 17: "other",
    95: "other", 96: "other",
}


def build():
    hr, _ = pyreadstat.read_dta(RAW_HR, usecols=HR_COLS)
    pr, _ = pyreadstat.read_dta(RAW_PR, usecols=PR_COLS)

    head = pr[pr["hv101"] == 1][["hv001", "hv002", "hv108"]].rename(
        columns={"hv108": "years_education_head"}
    )
    head["years_education_head"] = head["years_education_head"].where(
        head["years_education_head"] <= 30  # drops DHS's 98 = "don't know" sentinel
    )

    df = hr.merge(head, on=["hv001", "hv002"], how="left")

    out = pd.DataFrame({
        "household_size": df["hv009"],
        "years_education_head": df["years_education_head"],
        "has_electricity": df["hv206"],
        "owns_radio": df["hv207"],
        "owns_tv": df["hv208"],
        "owns_fridge": df["hv209"],
        "owns_bicycle": df["hv210"],
        "owns_motorbike": df["hv211"],
        "owns_car": df["hv212"],
        "roof_material": (df["hv215"] // 10).map(ROOF_GROUPS),
        "toilet_type": (df["hv205"] // 10).map(TOILET_GROUPS),
        "cooking_fuel": df["hv226"].map(FUEL_GROUPS),
        "urban": (df["hv025"] == 1).astype(int),
        "wealth_quintile": df["hv270"],
        "wealth_index": df["hv271"] / 100000,  # DHS stores this scaled by 10^5
    })
    out["assets_owned"] = out[
        ["owns_radio", "owns_tv", "owns_fridge", "owns_bicycle", "owns_motorbike", "owns_car"]
    ].sum(axis=1)
    out["poor"] = out["wealth_quintile"].isin([1, 2]).astype(int)

    # No household ID, cluster ID, or coordinate of any kind is carried into the
    # extract -- rows are an anonymous, unordered sample of households.
    out = out.sample(frac=1, random_state=42).reset_index(drop=True)

    out_path = f"{COUNTRY}_{YEAR}_households.csv"
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path}: {out.shape}")
    return out


if __name__ == "__main__":
    build()
