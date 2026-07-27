# ADR-0001: Postgres for state, Redis for the queue

Status: accepted

## Context
Verdicts, policies, perceptual hashes and reviews must survive restarts and be queryable (audit, label export). Bulk jobs need a queue that decouples HTTP from inference.

## Decision
Postgres (SQLAlchemy Core; SQLite in tests) stores policies, policy history, batches, verdicts, reviews. Redis lists are the queue. Workers use BLMOVE queue -> processing list and ack after the DB write, so a crashed worker's items are re-queued by `recover()` at start (at-least-once; the verdict write is idempotent per batch item).

## Consequences
At-least-once delivery means a rare duplicate verdict row after a crash. Redis is not durable by default; a lost queue is recoverable because `batch_items` rows with status `queued` stay in Postgres. Near-dup lookup is a linear scan over recent hashes (bounded window); a BK-tree or pg index is the upgrade if the table grows.
