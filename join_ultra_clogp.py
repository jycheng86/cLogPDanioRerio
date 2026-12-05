# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas>=2.2"]
# ///
"""Join the ULTRA compound descriptor table to the cLogP screen table on CAS.

The screen table is well-level (several wells per compound); the descriptor
table is compound-level. A left join from the screen onto the descriptors
therefore preserves one row per well and repeats each compound's descriptors
across its wells.

Everything is read as str so CAS numbers keep their exact formatting and are
never coerced to floats.

usage:  uv run join_ultra_clogp.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DESCRIPTORS_CSV = Path("uploads/ULTRA_compounds.csv")
SCREEN_CSV = Path(
    "attachments/ffe9be69-b4c5-51f9-84d1-5aaad92ac56a/"
    "0bc53a2e-df_clogp_with_descriptors.csv"
)
OUTPUT_CSV = Path("/home/claude/out/clogp_descriptors_joined_ULTRA.csv")

DESCRIPTOR_CAS_COLUMN = "cas"     # compound-level table
SCREEN_CAS_COLUMN = "CAS#"        # well-level table


def load_table(path: Path, cas_column: str) -> pd.DataFrame:
    """Read a CSV as strings and normalise whitespace in its CAS column."""
    table = pd.read_csv(path, dtype=str, low_memory=False)
    table[cas_column] = table[cas_column].str.strip()
    return table


def report_cas_overlap(descriptors: pd.DataFrame, screen: pd.DataFrame) -> None:
    """Print how many CAS numbers the two tables share before joining."""
    descriptor_cas = set(descriptors[DESCRIPTOR_CAS_COLUMN])
    screen_cas = set(screen[SCREEN_CAS_COLUMN])
    print(
        f"CAS in both tables:        {len(descriptor_cas & screen_cas):,}\n"
        f"CAS only in descriptors:   {len(descriptor_cas - screen_cas):,}\n"
        f"CAS only in screen:        {len(screen_cas - descriptor_cas):,}"
    )


def join_on_cas(descriptors: pd.DataFrame, screen: pd.DataFrame) -> pd.DataFrame:
    """Left-join descriptors onto the screen, one output row per screen well.

    validate="many_to_one" makes pandas raise if the descriptor table turns out
    to hold duplicate CAS numbers, which would silently multiply screen rows.
    The merge indicator is used for the match report, then dropped.
    """
    joined = screen.merge(
        descriptors,
        left_on=SCREEN_CAS_COLUMN,
        right_on=DESCRIPTOR_CAS_COLUMN,
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    counts = joined["_merge"].value_counts()
    print(
        f"\njoined: {joined.shape[0]:,} rows x {joined.shape[1]:,} columns\n"
        f"  wells matched to a compound: {counts.get('both', 0):,}\n"
        f"  wells with no match:         {counts.get('left_only', 0):,}"
    )
    return joined.drop(columns="_merge")


def main() -> None:
    descriptors = load_table(DESCRIPTORS_CSV, DESCRIPTOR_CAS_COLUMN)
    screen = load_table(SCREEN_CSV, SCREEN_CAS_COLUMN)

    report_cas_overlap(descriptors, screen)
    joined = join_on_cas(descriptors, screen)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(OUTPUT_CSV, index=False)
    print(f"\nwrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
