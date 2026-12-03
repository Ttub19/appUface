from app.services.login_limiter import LoginLimiter


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_blocks_email_after_limit_and_recovers_after_window():
    c = Clock()
    lim = LoginLimiter(window=60, per_email=3, per_ip=100, clock=c)
    for _ in range(3):
        assert lim.retry_after("A@x.com", "1.1.1.1") == 0
        lim.failed("a@x.com", "1.1.1.1")
    assert lim.retry_after("a@X.com", "2.2.2.2") > 0      # same email from another IP is still blocked
    c.t += 61
    assert lim.retry_after("a@x.com", "1.1.1.1") == 0


def test_ip_limit_and_success_reset():
    c = Clock()
    lim = LoginLimiter(window=60, per_email=3, per_ip=4, clock=c)
    for i in range(4):
        lim.failed(f"u{i}@x.com", "9.9.9.9")
    assert lim.retry_after("new@x.com", "9.9.9.9") > 0     # spraying many emails from one IP
    lim.failed("b@x.com", "8.8.8.8")
    lim.failed("b@x.com", "8.8.8.8")
    lim.succeeded("b@x.com")
    assert lim.retry_after("b@x.com", "8.8.8.8") == 0
