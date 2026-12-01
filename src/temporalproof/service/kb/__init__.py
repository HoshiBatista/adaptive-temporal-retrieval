"""Versioned knowledge base: user documents, revisions, as-of search and ChangeImpact.

Revisions are append-only; a saved answer stores a snapshot hash of every cited passage so
later revisions can be checked against what the answer actually relied on.
"""
