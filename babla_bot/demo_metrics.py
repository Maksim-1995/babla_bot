"""Only structured SDK metadata may cross the Demo diagnostic boundary."""
import time
from collections import Counter

from .exchange import ExchangeError


class DemoMetrics:
    def __init__(self, emit):
        self.emit = emit
        self.reset()

    def reset(self):
        self.operations = Counter()
        self.retries = 0

    def request(self, method, request, params, *, write, before_post):
        attempts = 1 if write else 2
        for attempt in range(attempts):
            if before_post:
                before_post()
            started = time.monotonic()
            self.operations[method] += 1
            self.retries += attempt
            error, code = None, None
            try:
                response = request(**params)
                code = response.get("retCode")
                if type(code) is int and code == 0:
                    return response
                error = "Rejected"
            except Exception as exc:
                error = type(exc).__name__
                code = getattr(exc, "status_code", None)
            finally:
                if type(code) is not int:
                    code = None
                self.emit(operation=method, code=code, exception=error,
                          duration_ms=int(1000 * (time.monotonic() - started)), retries=attempt)
            if attempt + 1 == attempts or (code is not None and code not in (408, 500, 502, 503, 504)):
                break
            time.sleep(1)
        raise ExchangeError(f"Запрос {method} не подтверждён; код={code}, класс={error}") from None
