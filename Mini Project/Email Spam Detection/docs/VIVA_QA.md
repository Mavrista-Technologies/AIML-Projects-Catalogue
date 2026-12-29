# Viva Q&A — Email Spam Detection
**Q1. What is TF-IDF?** Term Frequency–Inverse Document Frequency weights words higher when frequent in one email but rare across the whole corpus.
**Q2. Why Multinomial Naive Bayes?** Fast, probabilistic, works excellently on sparse word-count/TF-IDF matrices even with modest datasets.
**Q3. Why include bigrams `(1, 2)`?** Phrases like `"act fast"` or `"bank details"` carry stronger spam signals than isolated tokens.
**Q4. What is Laplace smoothing (`alpha`)?** Prevents zero probability when an unseen word appears during inference.
