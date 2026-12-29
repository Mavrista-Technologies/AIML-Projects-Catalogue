# Viva Q&A — Resume Screening System
**Q1. Why Cosine Similarity instead of Euclidean Distance?** Cosine measures angle/direction rather than magnitude, so longer resumes are not unfairly penalized.
**Q2. How do you compute the final match score?** `0.45 * TF-IDF Similarity + 0.55 * Required Skill Coverage`.
