# ADR-0006: Policy is data in Postgres, validated on write

Status: accepted

## Context
Different advertisers and placements need different rules, changeable without a redeploy.

## Decision
`PolicyConfig` (pydantic, `extra=forbid`) = defaults < placement overrides < advertiser overrides. Stored in Postgres with a monotonically increasing version and a history table; seeded from `policies/*.yaml` only when absent. `PUT /v1/policies/{id}` (admin token) validates every placement x advertiser combination before saving. The analyzer reads the policy per request (no cache), so a PUT changes the next verdict immediately; each verdict stores `policy_id` and `policy_version`.

## Consequences
One extra DB read per check (cheap; add a short TTL cache if it shows in profiles). A bad-but-valid policy can still make everything reject; version history allows rollback by re-PUT.
