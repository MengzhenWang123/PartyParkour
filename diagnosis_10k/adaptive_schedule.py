"""Decide on complete, paired validation runs only. Counts refer to the 888 validation slots."""
from dataclasses import dataclass

# Paired, autonomous student 5500 results: phase_ab/dual_6000_cases.csv.
BASE = ((86, 94, 90), (55, 56, 55), (56, 58, 57), (0, 0, 0), (28, 26, 25))
TOTALS = (300, 168, 180, 120, 120)
PROTECTED = (0, 1, 2, 4)
SKILLS = ('locomotion', 'low-step', 'high-step', 'low-climb-76', 'high-climb-76')


def pace_for(y, variants, before):
    # Exact percentage-point comparisons: 6/120 is exactly 5%, not more than 5%.
    mild, large, persistent, broad = [], [], [], []
    for k in PROTECTED:
        baseline = sum(BASE[k])
        drop = 100 * (baseline - y[k])
        if drop > 3 * TOTALS[k]:
            mild.append(SKILLS[k])
        if drop > 5 * TOTALS[k]:
            large.append(SKILLS[k])
            if 100 * (baseline - before[k]) > 5 * TOTALS[k] and y[k] <= before[k]:
                persistent.append(SKILLS[k])
        if drop > 10 * TOTALS[k] and sum(a < b for a, b in zip(variants[k], BASE[k])) >= 2:
            broad.append(SKILLS[k])
    if len(mild) >= 3 or persistent or broad:
        pace = 0
    elif len(mild) >= 2 or large:
        pace = 1
    else:
        pace = 2
    return pace, dict(over3=mild, over5=large, persistent=persistent, over10_multi_layout=broad)


@dataclass
class Schedule:
    last: int = 5500
    tenths: int = 8
    ppo: float = .55
    previous: int = 8
    pace: int = 2  # 0: hold, 1: half rate, 2: full rate
    counts: tuple = tuple(map(sum, BASE))

    def advance(self):
        # One tick = 0.00005. A held interval never causes a later catch-up jump.
        self.ppo = min(18000, round(self.ppo * 20000) + self.pace) / 20000

    def update(self, row):
        i, y, score = row['iteration'], row['successes'], row['score']
        low = row['low']
        variants = row['successes_by_variant']
        if (i <= self.last or i % 500 or len(y) != 5 or not 0 <= score <= 1
                or row['autonomous'] is not True or tuple(row['skills']) != SKILLS
                or tuple(row['totals']) != TOTALS or len(variants) != 5
                or any(type(n) is not int or len(v) != 3 or sum(v) != n
                       or any(type(a) is not int or not 0 <= a <= size//3 for a in v)
                       for n, v, size in zip(y, variants, TOTALS))
                or not 0 <= y[3] == low['passed'] <= low['mid'] <= 120
                or not 0 <= low['advance20'] <= 110):
            raise ValueError('Invalid or out-of-order validation result')
        # Small plateaus cannot release the teacher: require progressively harder milestones.
        target = 8
        if score >= .08 and low['advance20'] >= 11:
            target = 6
        if score >= .20 and low['mid'] >= 12:
            target = 4
        if score >= .45 and low['mid'] >= 60 and y[3] >= 24:
            target = 2
        if score >= .70 and y[3] >= 84:
            target = 0
        consecutive = i == self.last + 500
        if consecutive and max(target, self.previous) < self.tenths:
            self.tenths -= 1
        elif consecutive and min(target, self.previous) > self.tenths:
            self.tenths += 1
        # Low-climb progression controls takeover only, never the other skills' PPO ramp.
        before = self.counts if consecutive else tuple(map(sum, BASE))
        self.pace, reason = pace_for(y, variants, before)
        self.counts = tuple(y)
        self.previous, self.last = target, i
        return reason
