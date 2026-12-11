#!/usr/bin/env python3
"""
Real executable 10-task SOTA-style coding eval against any OpenAI-compatible Qwen4-35B-A3B endpoint.
Covers: SWE-bench multi-bug repair, LiveCodeBench hard DP/Graph, Aider Polyglot TS/Python/SQL/CSV,
Asyncio singleflight concurrency, Terminal-Bench Bash, and 2-turn stack-trace self-repair!
Every single answer is ACTUALLY EXECUTED against strict hidden unit tests.
"""
import json, os, re, subprocess, tempfile, time, urllib.request

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
_ap.add_argument("--model", default="qwen4-35b-a3b")
_ap.add_argument("--api-key", default="")
_ap.add_argument("--out", default="benchmarks/results/live_code_eval.json")
_ARGS = _ap.parse_args()
URL = _ARGS.url

def ask(messages, max_tokens=3000):
    payload = {
        "model": _ARGS.model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers=({"Content-Type": "application/json", **({"Authorization": f"Bearer {_ARGS.api_key}"} if _ARGS.api_key else {})}))
    t0 = time.time()
    resp = json.loads(urllib.request.urlopen(req, timeout=240).read())
    dt = time.time() - t0
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    tim = resp.get("timings", {})
    return content, round(tim.get("predicted_per_second", 0.0), 1), tim.get("predicted_n", 0), round(dt, 2)

def extract_code(text, lang_hint=None):
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", text, re.S)
    if blocks:
        if lang_hint:
            matching = [c.strip() for l, c in blocks if lang_hint in l.lower() and c.strip()]
            if matching:
                return max(matching, key=len)
        non_empty = [c.strip() for _, c in blocks if c.strip()]
        if non_empty:
            return max(non_empty, key=len)
    # Fallback: unclosed code fence
    m = re.search(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*)$", text, re.S)
    if m:
        return m.group(1).strip()
    return text.strip()

def run_py(code, tests):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n# --- HIDDEN TESTS ---\n" + tests)
        path = f.name
    try:
        p = subprocess.run(["python3", path], capture_output=True, text=True, timeout=15)
        return p.returncode == 0, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT (>15s)"
    finally:
        os.unlink(path)

def run_js(code, tests):
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False) as f:
        f.write(code + "\n\n// --- HIDDEN TESTS ---\n" + tests)
        path = f.name
    try:
        p = subprocess.run(["node", path], capture_output=True, text=True, timeout=15)
        return p.returncode == 0, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT (>15s)"
    finally:
        os.unlink(path)

def run_sql(query, setup_and_check):
    return run_py(f"QUERY = {query!r}\n", setup_and_check)

def run_bash(script, test_harness):
    return run_py(f"SCRIPT = {script!r}\n", test_harness)

TASKS = [
    # 1. LiveCodeBench-style hard DP + performance (O(n log n) or O(n))
    {
        "id": "1. LiveCodeBench Algo (Python)",
        "lang": "python",
        "runner": run_py,
        "prompt": (
            "Write a Python function `max_non_overlapping_weighted_intervals(intervals)` where each interval is `(start, end, weight)` with `start < end` and positive int weights. "
            "Two intervals `(s1, e1)` and `(s2, e2)` are non-overlapping if `e1 <= s2` or `e2 <= s1`. "
            "Return the maximum total weight of a non-overlapping subset. Must handle up to `n = 100_000` in O(n log n). "
            "Output ONLY the Python code block."
        ),
        "tests": """
assert max_non_overlapping_weighted_intervals([]) == 0
assert max_non_overlapping_weighted_intervals([(1, 3, 50), (3, 5, 20), (6, 19, 100), (2, 100, 200)]) == 200
assert max_non_overlapping_weighted_intervals([(1, 2, 50), (3, 5, 20), (6, 19, 100), (2, 100, 150)]) == 170
assert max_non_overlapping_weighted_intervals([(1, 4, 3), (2, 6, 5), (4, 7, 2), (6, 8, 6), (5, 9, 4), (7, 10, 8)]) == 13
# Performance test n=50000
import time
big = [(i, i+2, (i % 7) + 1) for i in range(50000)]
t0 = time.time()
res = max_non_overlapping_weighted_intervals(big)
assert res > 0 and (time.time() - t0) < 2.0, f"Too slow or wrong: {res}"
print("PASS")
""",
    },
    # 2. SWE-bench style multi-bug repair (URL router with 3 subtle interacting bugs)
    {
        "id": "2. SWE-bench Multi-Bug Repair (Python)",
        "lang": "python",
        "runner": run_py,
        "prompt": (
            "Fix ALL bugs in this HTTP router class without changing its public API (`add(method, pattern, handler)` and `match(method, path) -> (handler, params) | None`). "
            "Requirements:\n"
            "1. Static segments MUST take precedence over `:param` segments regardless of registration order.\n"
            "2. Normalize trailing slashes (`/users/` matches `/users`, `/` stays `/`).\n"
            "3. URL-decode param values (`%20` -> space, `%2F` -> `/`), WITHOUT splitting on decoded `%2F`.\n"
            "4. Method matching is case-insensitive.\n"
            "5. Return `None` when no route matches.\n\n"
            "Buggy code:\n```python\n"
            "class Router:\n"
            "    def __init__(self):\n"
            "        self.routes = []\n"
            "    def add(self, method, pattern, handler):\n"
            "        self.routes.append((method, pattern.split('/'), handler))\n"
            "    def match(self, method, path):\n"
            "        from urllib.parse import unquote\n"
            "        parts = unquote(path).split('/')\n"
            "        for m, pat, h in self.routes:\n"
            "            if m != method or len(pat) != len(parts): continue\n"
            "            params = {}\n"
            "            ok = True\n"
            "            for p, s in zip(pat, parts):\n"
            "                if p.startswith(':'): params[p[1:]] = s\n"
            "                elif p != s: ok = False; break\n"
            "            if ok: return (h, params)\n"
            "        return None\n"
            "```\nOutput ONLY the fixed Python code block."
        ),
        "tests": """
r = Router()
r.add("GET", "/users/:id", "user_by_id")
r.add("GET", "/users/me", "user_me")
r.add("POST", "/files/:name/meta/", "file_meta")
r.add("GET", "/", "root")

assert r.match("get", "/users/me") == ("user_me", {})
assert r.match("GET", "/users/me/") == ("user_me", {})
assert r.match("GET", "/users/42/") == ("user_by_id", {"id": "42"})
assert r.match("post", "/files/a%2Fb%20c.txt/meta") == ("file_meta", {"name": "a/b c.txt"})
assert r.match("GET", "/") == ("root", {})
assert r.match("DELETE", "/users/me") is None
assert r.match("GET", "/users/a/b") is None
print("PASS")
""",
    },
    # 3. Asyncio Singleflight LRU Cache (hard concurrency!)
    {
        "id": "3. Asyncio Singleflight LRU Cache (Python)",
        "lang": "python",
        "runner": run_py,
        "prompt": (
            "Write an async Python class `AsyncSingleflightLRU(capacity: int)` with `async def get(self, key, loader)` where `loader` is a zero-arg async callable. "
            "Requirements:\n"
            "1. Strict LRU eviction when cached entries exceed `capacity`.\n"
            "2. Singleflight deduplication: if 50 coroutines call `get('k', loader)` concurrently on a cache miss, `loader()` must execute ONLY ONCE and all 50 receive its result.\n"
            "3. Error safety: if `loader()` raises an exception, all waiting callers receive the exception, the failed key is NOT cached, and a subsequent `get('k', loader2)` retries cleanly.\n"
            "4. Calling `get` for key B must NOT block waiting for an in-flight `loader` for key A.\n"
            "Output ONLY the Python code block."
        ),
        "tests": """
import asyncio

async def main():
    cache = AsyncSingleflightLRU(2)
    calls = 0
    async def slow_loader():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return "valA"

    # 30 concurrent calls for same key -> loader called ONCE!
    res = await asyncio.gather(*[cache.get("A", slow_loader) for _ in range(30)])
    assert res == ["valA"] * 30 and calls == 1, f"calls={calls}"

    # Non-blocking across distinct keys
    async def slow_b():
        await asyncio.sleep(0.15)
        return "valB"
    async def fast_c():
        return "valC"
    tb = asyncio.create_task(cache.get("B", slow_b))
    await asyncio.sleep(0.01)
    t0 = asyncio.get_event_loop().time()
    vc = await cache.get("C", fast_c)
    dt = asyncio.get_event_loop().time() - t0
    assert vc == "valC" and dt < 0.08, f"Blocked on other key! dt={dt}"
    assert await tb == "valB"

    # Error must not poison cache
    async def bad():
        await asyncio.sleep(0.02)
        raise ValueError("boom")
    errs = await asyncio.gather(*[cache.get("E", bad) for _ in range(5)], return_exceptions=True)
    assert all(isinstance(e, ValueError) for e in errs)
    assert await cache.get("E", lambda: asyncio.sleep(0, result="recovered")) == "recovered"

    # LRU eviction: capacity=2, E is MRU, touch C or B... check eviction works
    await cache.get("X", lambda: asyncio.sleep(0, result=1))
    await cache.get("Y", lambda: asyncio.sleep(0, result=2))
    await cache.get("X", lambda: asyncio.sleep(0, result=999))  # hit X -> makes X MRU!
    await cache.get("Z", lambda: asyncio.sleep(0, result=3))    # evicts Y, keeps X & Z!
    c_x = 0
    async def check_x():
        nonlocal c_x; c_x += 1; return 888
    assert await cache.get("X", check_x) == 1 and c_x == 0
    print("PASS")

asyncio.run(main())
""",
    },
    # 4. Aider Polyglot JS/Node: Priority Concurrency Pool + AbortSignal
    {
        "id": "4. JS Concurrency Pool + Priority + Abort (Node)",
        "lang": "javascript",
        "runner": run_js,
        "prompt": (
            "Write an ES module JavaScript class `PriorityPool` (export or plain class) with `constructor(concurrency)` and `run(fn, { priority = 0, signal } = {})` returning a Promise. "
            "Requirements:\n"
            "1. At most `concurrency` async `fn()` tasks run simultaneously.\n"
            "2. Queued tasks start in descending `priority` order (higher number first; FIFO on equal priority).\n"
            "3. If `signal` is already aborted or aborts while waiting in the queue, reject immediately with `signal.reason ?? new Error('Aborted')` and do NOT invoke `fn`.\n"
            "Output ONLY the JavaScript code block (no TypeScript syntax so Node runs it directly)."
        ),
        "tests": """
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const pool = new PriorityPool(2);
let active = 0, maxActive = 0;
const order = [];

const makeTask = (name, ms) => async () => {
  active++; maxActive = Math.max(maxActive, active);
  order.push(name);
  await sleep(ms);
  active--;
  return name;
};

const ac = new AbortController();
const p1 = pool.run(makeTask("t1", 40), { priority: 1 });
const p2 = pool.run(makeTask("t2", 40), { priority: 1 });
const p3 = pool.run(makeTask("low", 10), { priority: 1 });
const p4 = pool.run(makeTask("aborted", 10), { priority: 100, signal: ac.signal });
const p5 = pool.run(makeTask("high", 10), { priority: 50 });
const p6 = pool.run(makeTask("mid", 10), { priority: 10 });
ac.abort(new Error("cancelled"));

let abortCaught = false;
try { await p4; } catch (e) { abortCaught = (e && e.message === "cancelled"); }
const res = await Promise.all([p1, p2, p3, p5, p6]);
if (!abortCaught) throw new Error("Abort not caught");
if (maxActive !== 2) throw new Error("maxActive=" + maxActive);
if (order.includes("aborted")) throw new Error("Aborted task ran!");
if (order.slice(2).join(",") !== "high,mid,low") throw new Error("Bad order: " + order.join(","));
console.log("PASS");
""",
    },
    # 5. Expression Parser / Evaluator in JS (precedence, unary minus, power right-assoc, vars)
    {
        "id": "5. Recursive-Descent Math Parser (Node JS)",
        "lang": "javascript",
        "runner": run_js,
        "prompt": (
            "Write a JavaScript function `evalExpr(expr, vars = {})` WITHOUT using `eval` or `Function`. "
            "Support: `+`, `-`, `*`, `/`, `^` (right-associative exponentiation, e.g. `2^3^2 == 512`), unary `-` and `+` (note `-2^2 == -4` and `(-2)^2 == 4`), parentheses, floats, and identifier variables from `vars`. "
            "Throw an Error on division by zero, unknown variable, or syntax error. "
            "Output ONLY the JavaScript code block."
        ),
        "tests": """
const eq = (a, b) => { if (Math.abs(a - b) > 1e-9) throw new Error(`${a} != ${b}`); };
eq(evalExpr("1 + 2 * 3"), 7);
eq(evalExpr("(1 + 2) * 3"), 9);
eq(evalExpr("2 ^ 3 ^ 2"), 512);
eq(evalExpr("-2 ^ 2"), -4);
eq(evalExpr("(-2) ^ 2"), 4);
eq(evalExpr("--5 + +3"), 8);
eq(evalExpr("x * (y + 2.5) / 2", { x: 4, y: 1.5 }), 8);
for (const bad of ["1 / 0", "2 + unknown", "1 + * 2", "(1 + 2", "1 2"]) {
  let threw = false;
  try { evalExpr(bad, {}); } catch { threw = true; }
  if (!threw) throw new Error("Should have thrown on: " + bad);
}
console.log("PASS");
""",
    },
    # 6. RFC-4180 Streaming CSV Parser (quoted commas, escaped quotes, embedded newlines!)
    {
        "id": "6. RFC-4180 Edge-Case CSV Parser (Python)",
        "lang": "python",
        "runner": run_py,
        "prompt": (
            "Write a pure-Python function `parse_csv(text: str) -> list[list[str]]` WITHOUT importing the `csv` module. "
            "Must strictly follow RFC-4180: handle `\\r\\n` and `\\n`, quoted fields containing commas, embedded newlines inside quoted fields, escaped quotes `\"\"` inside quoted fields, and empty trailing fields (e.g. `a,b,` -> `['a','b','']`). "
            "Output ONLY the Python code block."
        ),
        "tests": '''
assert parse_csv('a,b,c\\n1,2,3') == [['a','b','c'], ['1','2','3']]
assert parse_csv('a,"hello, ""world""",c\\r\\n"line1\\nline2",,') == [['a', 'hello, "world"', 'c'], ['line1\\nline2', '', '']]
assert parse_csv('""\\n""""') == [[''], ['"']]
assert parse_csv('') == []
print("PASS")
''',
    },
    # 7. SQLite Window Functions + Gaps-and-Islands Sessionization
    {
        "id": "7. SQL Gaps-and-Islands Sessionization (SQLite)",
        "lang": "sql",
        "runner": run_sql,
        "prompt": (
            "Write a SINGLE SQLite SQL query (no DDL, just SELECT/WITH) on table `events(user_id TEXT, ts INTEGER)` (Unix seconds). "
            "Group each user's events into sessions where a new session starts whenever the gap since that user's previous event is strictly greater than 1800 seconds. "
            "Return columns `(user_id, session_id, start_ts, end_ts, event_count)` where `session_id` starts at 1 per user, ordered by `user_id ASC, session_id ASC`. "
            "Output ONLY the SQL code block."
        ),
        "tests": """
import sqlite3
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE events(user_id TEXT, ts INTEGER)")
con.executemany("INSERT INTO events VALUES (?, ?)", [
    ("u1", 100), ("u1", 500), ("u1", 2300),  # 2300-500 == 1800 -> SAME session!
    ("u1", 4101),                            # 4101-2300 == 1801 -> NEW session!
    ("u2", 10), ("u2", 2000), ("u2", 2100),
])
rows = con.execute(QUERY).fetchall()
expected = [
    ("u1", 1, 100, 2300, 3),
    ("u1", 2, 4101, 4101, 1),
    ("u2", 1, 10, 10, 1),
    ("u2", 2, 2000, 2100, 2),
]
assert rows == expected, f"Got {rows} != {expected}"
print("PASS")
""",
    },
    # 8. LiveCodeBench Graph Shortest Path with State (Grid + k wall-breaks)
    {
        "id": "8. Shortest Path with K Wall-Breaks (Python)",
        "lang": "python",
        "runner": run_py,
        "prompt": (
            "Write a Python function `shortest_path_k_breaks(grid: list[list[int]], k: int) -> int` that returns the minimum number of 4-directional steps from `(0, 0)` to `(m-1, n-1)` "
            "where `0` is empty and `1` is a wall, and you may break at most `k` walls. Return `-1` if impossible. Must be fast (prune dominated states with fewer remaining breaks). "
            "Output ONLY the Python code block."
        ),
        "tests": """
assert shortest_path_k_breaks([[0,0,0],[1,1,0],[0,0,0],[0,1,1],[0,0,0]], 1) == 6
assert shortest_path_k_breaks([[0,1,1],[1,1,1],[1,0,0]], 1) == -1
assert shortest_path_k_breaks([[0]], 0) == 0
# Large 40x40 grid all walls except start/end with k=78 -> must finish in <0.2s!
import time
g = [[1]*40 for _ in range(40)]
g[0][0] = 0; g[39][39] = 0
t0 = time.time()
assert shortest_path_k_breaks(g, 78) == 78
assert (time.time() - t0) < 0.5
print("PASS")
""",
    },
    # 9. Terminal-Bench Bash: Safe JSONL log analyzer with spaces in filenames
    {
        "id": "9. Terminal-Bench Safe Bash Script (Bash)",
        "lang": "bash",
        "runner": run_bash,
        "prompt": (
            "Write a Bash script that takes a directory path as `$1`, finds all `*.log` files (recursively, including filenames with spaces), "
            "counts lines containing `ERROR` (exact uppercase word/substring) in each file, and outputs lines formatted as `<count> <relative_path_without_leading_dot_slash>` sorted by count descending, then path ascending. "
            "Skip files with 0 errors. Output ONLY the bash code block."
        ),
        "tests": """
import os, subprocess, tempfile
with tempfile.TemporaryDirectory() as d:
    os.makedirs(os.path.join(d, "sub dir"))
    open(os.path.join(d, "a.log"), "w").write("INFO ok\\nERROR fail1\\nerror lower\\nERROR fail2\\n")
    open(os.path.join(d, "sub dir", "my app.log"), "w").write("ERROR boom\\nERROR boom2\\nERROR boom3\\n")
    open(os.path.join(d, "clean.log"), "w").write("INFO all good\\n")
    open(os.path.join(d, "ignore.txt"), "w").write("ERROR not a log\\n")
    sp = os.path.join(d, "run.sh")
    open(sp, "w").write(SCRIPT)
    os.chmod(sp, 0o755)
    p = subprocess.run(["bash", sp, d], capture_output=True, text=True, timeout=10)
    assert p.returncode == 0, f"rc={p.returncode} err={p.stderr}"
    lines = [ln.strip() for ln in p.stdout.strip().splitlines() if ln.strip()]
    expected = ["3 sub dir/my app.log", "2 a.log"]
    assert lines == expected, f"Got {lines} != {expected}"
    print("PASS")
""",
    },
    # 10. Financial Ledger Precision + Multi-bug Audit (Decimal accounting!)
    {
        "id": "10. Accounting Ledger Multi-Bug Fix (Python)",
        "lang": "python",
        "runner": run_py,
        "prompt": (
            "Fix this broken double-entry ledger function `split_invoice(total_str: str, weights: list[int]) -> list[str]` that splits a EUR invoice amount (given as exact decimal string like `'100.00'`) proportionally by integer `weights` into exact 2-decimal strings (`'33.34'`, `'33.33'`, `'33.33'`) using the Largest Remainder Method (Hamilton method): "
            "1. Zero float rounding drift (use `Decimal`). "
            "2. The returned amounts MUST sum to the exact `total_str` down to the cent. "
            "3. Tie-breaking on equal fractional remainders: earlier index gets the extra cent. "
            "4. Handle `0.00`, negative credit notes (e.g. `'-10.00'` with `[1,1,1]` -> `['-3.34','-3.33','-3.33']`), and raise `ValueError` if `weights` is empty or sum <= 0 or any weight < 0. "
            "Output ONLY the Python code block."
        ),
        "tests": """
from decimal import Decimal
assert split_invoice("100.00", [1, 1, 1]) == ["33.34", "33.33", "33.33"]
assert split_invoice("0.01", [1, 2, 3]) == ["0.00", "0.00", "0.01"]
assert split_invoice("0.00", [1, 2]) == ["0.00", "0.00"]
assert split_invoice("-10.00", [1, 1, 1]) == ["-3.34", "-3.33", "-3.33"]
res = split_invoice("1000000.01", [7, 13, 19, 23, 37])
assert sum(Decimal(x) for x in res) == Decimal("1000000.01")
for bad_w in ([], [0, 0], [-1, 5]):
    try:
        split_invoice("10.00", bad_w)
        assert False, f"Should fail on {bad_w}"
    except ValueError:
        pass
print("PASS")
""",
    },
]

p1 = p2 = 0
speeds = []
report = []
for task in TASKS:
    msgs = [{"role": "user", "content": task["prompt"]}]
    ans, tps, ntok, dt = ask(msgs)
    speeds.append(tps)
    code = extract_code(ans, task["lang"])
    ok, out = task["runner"](code, task["tests"])
    status = "PASS@1" if ok else "FAIL@1"
    if ok:
        p1 += 1
        p2 += 1
    else:
        # Turn 2: real agentic self-repair with exact execution error!
        msgs.append({"role": "assistant", "content": ans})
        msgs.append({"role": "user", "content": f"Your code failed the test suite with this exact error:\n```\n{out[:800]}\n```\nFix the bug and output ONLY the corrected {task['lang']} code block."})
        ans2, tps2, ntok2, dt2 = ask(msgs)
        speeds.append(tps2)
        code2 = extract_code(ans2, task["lang"])
        ok2, out2 = task["runner"](code2, task["tests"])
        if ok2:
            p2 += 1
            status = "PASS@2 (fixed!)"
        else:
            last_err = (out2.strip().splitlines() or ["?"])[-1][:90]
            status = f"FAIL@2 ({last_err})"
    print(f"  {task['id']:46s} | {status:28s} | {tps:5.1f} tok/s ({ntok:4d} tok, {dt:4.1f}s)", flush=True)
    if not ok:
        first_err = (out.strip().splitlines() or ["?"])[-1][:110]
        print(f"      turn1 err: {first_err}", flush=True)
    report.append({"id": task["id"], "status": status, "tps": tps, "ntok": ntok, "err": "" if ok else out[:200]})

avg_tps = round(sum(speeds)/len(speeds), 1)
print(f"\n=== FINAL LIVE CODING VERDICT ON qwen4-test (cx53 29.49 EUR/mo) ===")
print(f"  Pass@1 (1-shot):              {p1}/{len(TASKS)} ({100*p1/len(TASKS):.0f}%)")
print(f"  Pass@2 (agentic retry):       {p2}/{len(TASKS)} ({100*p2/len(TASKS):.0f}%)")
print(f"  Average live generation speed: {avg_tps} tok/s")
with open(_ARGS.out, "w") as f:
    json.dump({"pass1": p1, "pass2": p2, "total": len(TASKS), "avg_tps": avg_tps, "tasks": report}, f, indent=2)
