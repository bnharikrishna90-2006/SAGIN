# Security Policy

## Reporting a Vulnerability
If you discover a security issue in the message-authentication layer, RBAC matrix, failover protocol, or model registry, please open a private security advisory on GitHub or contact the maintainer listed in `pyproject.toml`.

## Key Hygiene
- Never commit secret keys or certificates to this repository.
- Demo scripts generate ephemeral random keys at runtime via `secrets.token_bytes`.
- For production or hardware prototype deployments, provision per-node keys out-of-band via environment variables or a protected secret store.
