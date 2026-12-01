"""Local demo service: FastAPI over the frozen research retrieval pipeline.

`engine` holds the pure, model-agnostic ranking logic; `loader` wires real models and data;
`api` exposes HTTP endpoints. See `docs/service.md`.
"""
