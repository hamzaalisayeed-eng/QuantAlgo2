"""Meta-labeling core -- the star of the system.

Modules:
  triple_barrier  -- ATR-scaled triple-barrier labeling (target for the meta-model)
  sample_weights  -- uniqueness/overlap weighting for concurrent labels
  feature_builder -- shared, namespaced, lookahead-safe feature assembly
  validation      -- purged + embargoed walk-forward CV (leakage-safe)
  model           -- LightGBM meta-model + probability calibration
  registry        -- model version tracking / artifact persistence
"""
