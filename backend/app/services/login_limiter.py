"""
In-memory brake on password guessing for POST /auth/login.

Failed attempts are counted per email and per client IP in a sliding window; once either key
reaches its limit, further attempts are refused with 429 until the window passes. A successful
login clears the email's counter. State is per process (fine for the single uvicorn worker this
app runs); behind several workers each one keeps its own counts.
"""
import threading
import time
from collections import defaultdict, deque

WINDOW_SECONDS = 15 * 60
MAX_FAILURES_PER_EMAIL = 8
MAX_FAILURES_PER_IP = 30


class LoginLimiter:
    def __init__(self, window=WINDOW_SECONDS, per_email=MAX_FAILURES_PER_EMAIL, per_ip=MAX_FAILURES_PER_IP,
                 clock=time.monotonic):
        self.window, self.per_email, self.per_ip, self.clock = window, per_email, per_ip, clock
        self._fails = defaultdict(deque)
        self._lock = threading.Lock()

    def _recent(self, key):
        q, cutoff = self._fails[key], self.clock() - self.window
        while q and q[0] <= cutoff:
            q.popleft()
        if not q:
            self._fails.pop(key, None)
        return len(q)

    def retry_after(self, email, ip):
        """Seconds the caller must wait, or 0 when the attempt may go ahead."""
        with self._lock:
            waits = []
            for key, limit in ((("email", email.lower()), self.per_email), (("ip", ip), self.per_ip)):
                if self._recent(key) >= limit:
                    waits.append(self._fails[key][0] + self.window - self.clock())
            return max(1, int(max(waits)) + 1) if waits else 0

    def failed(self, email, ip):
        with self._lock:
            now = self.clock()
            self._fails[("email", email.lower())].append(now)
            self._fails[("ip", ip)].append(now)

    def succeeded(self, email):
        with self._lock:
            self._fails.pop(("email", email.lower()), None)


limiter = LoginLimiter()
