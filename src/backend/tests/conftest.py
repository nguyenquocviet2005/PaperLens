import pytest


@pytest.fixture(autouse=True)
def _fresh_rate_limits():
    """Rate-limit counters are process-wide; each test starts from zero."""
    from app.infrastructure.ratelimit import LIMITER

    LIMITER.reset()
    yield
    LIMITER.reset()
