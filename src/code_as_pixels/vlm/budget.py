"""Thread-safe hard USD budget guard for VLM API calls."""

from __future__ import annotations

import json
import os
import threading

# Approximate USD per 1M tokens (input, output). Unknown models fall back to DEFAULT_PRICE.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-6-astra": (10.0, 50.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-5": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.5, 10.0),
    "claude-fable-5-2": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
}
DEFAULT_PRICE: tuple[float, float] = (2.5, 10.0)


class BudgetExceeded(RuntimeError):
    """Raised when a VLM call would exceed the configured USD spend cap."""


class Budget:
    """Persistent, thread-safe USD spend tracker that reserves worst-case cost before every call."""

    def __init__(self, path: str, limit_usd: float = 20.0):
        self.path, self.limit = path, float(limit_usd)
        self.lock = threading.Lock()
        self._inflight: dict[int, float] = {}
        self.state = {
            "limit_usd": self.limit,
            "spent_usd": 0.0,
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        if os.path.exists(path):
            with open(path) as f:
                self.state.update(json.load(f))
            self.state["limit_usd"] = self.limit

    def cost(self, model: str, tin: int, tout: int) -> float:
        pi, po = PRICES.get(model, DEFAULT_PRICE)
        return tin * pi / 1e6 + tout * po / 1e6

    def reserve(self, model: str, est_input_tokens: int, max_output_tokens: int) -> float:
        worst = self.cost(model, est_input_tokens, max_output_tokens)
        tid = threading.get_ident()
        with self.lock:
            inflight = sum(v for k, v in self._inflight.items() if k != tid)
            if self.state["spent_usd"] + inflight + worst > self.limit:
                raise BudgetExceeded(
                    f"spent ${self.state['spent_usd']:.3f} + in-flight ${inflight:.3f} "
                    f"+ worst-case ${worst:.3f} > limit ${self.limit:.2f}"
                )
            self._inflight[tid] = worst
        return worst

    def release(self) -> None:
        tid = threading.get_ident()
        with self.lock:
            self._inflight.pop(tid, None)

    def charge(self, model: str, tin: int, tout: int) -> float:
        c = self.cost(model, tin, tout)
        tid = threading.get_ident()
        with self.lock:
            self._inflight.pop(tid, None)
            s = self.state
            s["spent_usd"] += c
            s["calls"] += 1
            s["input_tokens"] += int(tin)
            s["output_tokens"] += int(tout)
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = f"{self.path}.tmp{os.getpid()}.{tid}"
            with open(tmp, "w") as f:
                json.dump(s, f, indent=2)
            os.replace(tmp, self.path)
        return c
