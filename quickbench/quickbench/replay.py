"""Replay track: greedy requests that overlap the way an agent and its side requests do.

Each scenario isolates one scheduler behaviour, so a change shows in one row:

- alone: one reply on an idle server, the reference for the others.
- queued: the same reply while a second request waits or runs beside it.
- side: the same reply, with a 16-token request arriving after its first token.
- turns: two conversations taking turns, each resending its whole history.
- arrival: the same reply, with a long prompt arriving after its first token.
"""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

from . import client, quality

TASK = ("Write a Python function that merges overlapping time intervals given as (start, end) "
        "pairs, with type hints, a docstring and a few pytest tests.")
FOLLOW_UPS = ("Now add a function that subtracts one list of intervals from another.",
              "Now write a short README section that documents both functions.")
SCENARIOS = ("alone", "queued", "side", "turns", "arrival")


def filler(tokens: int, seed: int) -> str:
    """About `tokens` tokens of generated records that differ from the first line per seed."""
    messages, _ = quality.long_messages(tokens, 5000 + seed)
    return f"Record set {seed}.\n\n{messages[0]['content']}"


class Replay:
    def __init__(self, base: str, model: str, context: int, reply: int):
        self.base, self.model, self.context, self.reply = base, model, context, reply
        self.records = []
        self.lock = threading.Lock()

    def send(self, scenario: str, role: str, messages: list[dict], max_tokens: int,
             on_first=None) -> dict:
        reply = client.chat(self.base, {"model": self.model, "messages": messages,
                                        "max_tokens": max_tokens, "temperature": 0},
                            on_first=on_first)
        n = reply["completion_tokens"] or 0
        text = reply["reasoning"] + "\0" + reply["content"]
        record = {"scenario": scenario, "role": role, "error": reply["error"],
                  "prompt_tokens": reply["prompt_tokens"], "cached_tokens": reply["cached_tokens"],
                  "completion_tokens": n, "ttft": round(reply["ttft"], 4),
                  "max_gap": round(reply["max_gap"], 4),
                  "decode_tok_s": round((n - 1) / reply["decode_s"], 1)
                  if n > 1 and reply["decode_s"] > 0 else None,
                  "reply_hash": hashlib.sha256(text.encode()).hexdigest()[:16]}
        with self.lock:
            self.records.append(record)
        return reply

    def main(self, scenario: str, on_first=None) -> dict:
        return self.send(scenario, "main", [{"role": "user", "content": TASK}], self.reply,
                         on_first)

    def beside(self, scenario: str, role: str, messages: list[dict], max_tokens: int) -> None:
        """Runs the main reply, and the given request from the main reply's first token on."""
        first = threading.Event()
        with ThreadPoolExecutor(1) as pool:
            main = pool.submit(self.main, scenario, first.set)
            first.wait(600)
            self.send(scenario, role, messages, max_tokens)
            main.result()

    def alone(self) -> None:
        self.main("alone")

    def queued(self) -> None:
        self.beside("queued", "second", [{"role": "user", "content": "Tell a story about a "
                    "lighthouse keeper."}], self.reply)

    def side(self) -> None:
        self.beside("side", "side", [{"role": "user", "content": "Give a title of at most five "
                    "words for a chat about merging time intervals."}], 16)

    def arrival(self) -> None:
        self.beside("arrival", "long", [{"role": "user", "content": filler(self.context, 9)}], 16)

    def turns(self) -> None:
        chats = {name: [{"role": "user", "content": f"{filler(self.context, seed)}\n\n{TASK}"}]
                 for seed, name in enumerate(("A", "B"), 1)}
        for turn in range(1 + len(FOLLOW_UPS)):
            for name, messages in chats.items():
                reply = self.send("turns", f"{name}{turn + 1}", messages, 64)
                if turn < len(FOLLOW_UPS):
                    messages += [{"role": "assistant", "content": reply["content"] or "Done."},
                                 {"role": "user", "content": FOLLOW_UPS[turn]}]


def run(base: str, model: str, scenarios, context: int, reply: int) -> list[dict]:
    replay = Replay(base, model, context, reply)
    # The first request after a start pays for lazy setup; keep it out of the records.
    replay.send("warmup", "warmup", [{"role": "user", "content": "Say hello."}], 16)
    replay.records.clear()
    for name in scenarios:
        getattr(replay, name)()
    return replay.records


def render(runs: dict[str, list[dict]]) -> str:
    """One row per request, with the runs side by side and whether the replies are identical."""
    names = list(runs)
    keyed = {n: {(r["scenario"], r["role"]): r for r in rows} for n, rows in runs.items()}
    head = ["scenario", "request", "prompt"]
    for metric in ("tok/s", "TTFT s", "max gap s", "cached"):
        head += [f"{metric} {n}" if len(names) > 1 else metric for n in names]
    if len(names) > 1:
        head.append("same reply")
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for key, first in keyed[names[0]].items():
        rows = [keyed[n].get(key) for n in names]
        cells = [*key, str(first["prompt_tokens"])]
        for metric in ("decode_tok_s", "ttft", "max_gap", "cached_tokens"):
            cells += ["-" if r is None else r["error"] or str(r[metric]) for r in rows]
        if len(names) > 1:
            cells.append("yes" if len({r and r["reply_hash"] for r in rows}) == 1 else "NO")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
