# Viva Q&A — EstateIQ Pro
**Q1. Why standardize features before Cosine Similarity?** Without scaling, `area_sqft` (~2000) dominates `bedrooms` (~3) and `metro_km` (~2). `StandardScaler` gives every attribute balanced influence.
**Q2. How are deal tags assigned?** Comparing each listing's asking price to the ML-predicted fair value (±3% band).
