"""Execution engine (Phase 5).

Wires primary signal -> meta-model -> risk manager -> order manager. PAPER
trading by default; real order placement is hard-gated (see exchange_client and
the golden rule in CLAUDE.md -- never wire real funds without explicit,
separate confirmation).
"""
