"""Every judgment call in the project lives here. Be ready to defend each one."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Default: 90+ days past due, foreclosure or a loss sale within 24 payments.
# Lateness during an agreed payment pause (forbearance) does not count.
DEFAULT_STATUS = 3
WINDOW_MONTHS = 24
# After a pause the missed payments stay on the books until they are deferred or the loan is
# modified. In the 2013-2017 loans that took a median of 4 months, and 6 or fewer for 75%.
SETTLEMENT_MONTHS = 6
LOSS_CODES = ["02", "03", "09"]  # third-party sale, short sale or charge-off, REO sale

# Learn from calm years, choose the model on 2017, then test on years with new conditions.
TRAIN = [2013, 2014, 2015, 2016]
VALID = [2017]
TEST = {
    "transition": [2018],
    "covid": [2019],
    "low rates": [2021],
    "high rates": [2022, 2023],
    "2008 crisis (backcast)": [2006, 2007],
}

# Scorecard scale: 600 points means 50 good loans per bad one; 20 points doubles the odds.
BASE_SCORE, BASE_ODDS, POINTS_TO_DOUBLE = 600, 50, 20
