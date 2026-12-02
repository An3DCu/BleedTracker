"""The frozen rule. A hand-written score and a reason code for every page.

action_score = severity × log1p(impressions) × (1 + underclick) × (1 + 0.5 × reachable)

Severity is how far the second half of the month fell below 0.8 of the first
half. It runs from 0 (not sliding) to 1 (no second-half impressions). Underclick
is 1 when the page's CTR is below the median CTR of its position band. Reachable
is 1 when the average position is between 1 and 20.

The score has no fitted weights. Its one fitted quantity is the median CTR per
position band, learned on training clients only.
"""

import numpy as np
import pandas as pd

POSITION_EDGES = [0, 3, 10, 20, np.inf]
POSITION_BANDS = ["up to 3", "3 to 10", "10 to 20", "over 20"]
SLIP_GATE = 0.8

# Rule v2's lines, picked on the training clients of the four open month pairs by
# python -m bleedtracker pick-lines. See reports/v2_lines.json.
V2_SLIDE_LINE = 0.65
V2_RISER_GATE = 1.2
REACHABLE_POSITION = 20
UNDERCLICK_WEIGHT = 1.0
REACHABLE_WEIGHT = 0.5


def position_band(pos: pd.Series) -> pd.Series:
    """Band of each average position. Edges are (0, 3], (3, 10], (10, 20] and above 20."""
    return pd.cut(pos, POSITION_EDGES, labels=POSITION_BANDS)


def band_median_ctr(train: pd.DataFrame) -> pd.Series:
    """Median CTR of each position band, learned on the rows given (training clients only)."""
    return train.groupby(position_band(train.position), observed=True)["ctr"].median()


def signals(frame: pd.DataFrame, medians: pd.Series, slide_line: float = SLIP_GATE):
    """The rule's three signals for every page.

    A page whose band has no learned median is never marked as underclicking.
    `slide_line` is the momentum below which a page counts as sliding.
    """
    band_median = position_band(frame.position).astype(object).map(medians.to_dict())
    return pd.DataFrame(
        {
            "severity": (1 - frame.momentum / slide_line).clip(0, 1),
            "underclick": (frame.ctr < band_median.astype(float)).astype(int),
            "reachable": frame.position.between(1, REACHABLE_POSITION).astype(int),
        },
        index=frame.index,
    )


def action_score(frame: pd.DataFrame, medians: pd.Series, slide_line: float = SLIP_GATE):
    """The rule's score. Zero for every page that isn't sliding."""
    s = signals(frame, medians, slide_line)
    return (
        s.severity
        * np.log1p(frame.imp)
        * (1 + UNDERCLICK_WEIGHT * s.underclick)
        * (1 + REACHABLE_WEIGHT * s.reachable)
    )


def reason_code(frame: pd.DataFrame, medians: pd.Series, slide_line: float = SLIP_GATE):
    """The reason an editor reads next to each page."""
    s = signals(frame, medians, slide_line)
    codes = np.select(
        [
            s.severity == 0,
            (s.underclick == 1) & (s.reachable == 1),
            s.reachable == 1,
        ],
        ["holding_steady", "slipping_and_underclicking", "slipping_reachable_page"],
        default="slipping_deep_page",
    )
    return pd.Series(codes, index=frame.index)
