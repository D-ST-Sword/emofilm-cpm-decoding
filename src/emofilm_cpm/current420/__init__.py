"""Scientific runtime and reference checks for the 420-run submission."""

SEEDS = (0, 1, 2, 3, 4, 5, 42, 123, 456, 789)
SUBJECTS = tuple(f'sub-S{i:02d}' for i in range(1, 33) if i not in (12, 18))
