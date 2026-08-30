"""Primary strategies: rule-based, side-only signal emitters.

They NEVER place trades -- they emit SignalEvents the meta-model later scores.
See base_strategy.py for the interface and registry.py for discovery.
"""
