# Viva Q&A — VeriNews Pro
**Q1. Why calibrate LinearSVC?** `LinearSVC` outputs raw margins, not probabilities. `CalibratedClassifierCV` applies Platt scaling so we can show calibrated confidence percentages.
**Q2. What is Passive-Aggressive learning?** An online margin-based algorithm that leaves the weights unchanged when a prediction is correct with sufficient margin and aggressively updates otherwise.
