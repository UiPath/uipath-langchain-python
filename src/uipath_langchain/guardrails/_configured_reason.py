"""Marks an action that reports only the reason it was configured with."""


class ConfiguredReason:
    """An action that reports the reason it was configured with, never the check's.

    For a PII check the check's reason holds the detected value, so neither the
    action's span nor the error a rejected escalation raises falls back to it.
    """

    configured_reason: str | None = None
