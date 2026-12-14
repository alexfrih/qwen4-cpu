#!/usr/bin/env bun
/**
 * End-to-end Playwright Synthetic User Test Suite for qwen4-cpu Web Chat.
 *
 * Spins up:
 *   1. A realistic local OpenAI / ik_llama.cpp SSE backend (streaming reasoning_content,
 *      inline <think>, markdown code blocks, timings, 401 auth errors, slow streams).
 *   2. The REAL webui/server.py + REAL LIVE local web search (webui/search.py).
 *
 * Runs 6 synthetic user journeys in headless Chromium at 1440x900 and 390x844,
 * including DOM containment checks (zero overflow / clipped elements) and screenshots.
 *
 * Usage:
 *   bun tests/synthetic_user_test.mjs [--screenshots /tmp/qwen4-shots]
 */
import assert from "node:assert/strict";
import http from "node:http";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const REPO_ROOT = resolve(import.meta.dir || new URL(".", import.meta.url).pathname, "..");

let chromium;
const pwCandidates = [
  process.env.PLAYWRIGHT_PATH,
  join(REPO_ROOT, "node_modules/playwright"),
  join(process.cwd(), "node_modules/playwright"),
  "playwright",
].filter(Boolean);

for (const candidate of pwCandidates) {
  if (candidate !== "playwright" && !existsSync(candidate)) continue;
  try {
    ({ chromium } = require(candidate));
    break;
  } catch {}
}
if (!chromium) {
  console.error("ERROR: playwright not found. Install playwright (`npm i -D playwright`) or pass PLAYWRIGHT_PATH=/path/to/playwright.");
  process.exit(2);
}

const args = process.argv.slice(2);
const shotIdx = args.indexOf("--screenshots");
const SHOT_DIR = shotIdx >= 0 && args[shotIdx + 1] ? resolve(args[shotIdx + 1]) : "";
if (SHOT_DIR) mkdirSync(SHOT_DIR, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------------------
// 1. Realistic Mock llama-server SSE Backend
// ---------------------------------------------------------------------------
function startMockLLM() {
  const capturedRequests = [];
  const state = { mode: "ok" }; // "ok" | "loading" | "offline"

  const server = http.createServer((req, res) => {
    if (state.mode === "offline") {
      res.destroy();
      return;
    }
    if (state.mode === "loading") {
      res.writeHead(503, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: { message: "Loading model", type: "unavailable_error", code: 503 } }));
      return;
    }
    if (req.url === "/health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: "ok" }));
      return;
    }

    if (req.url === "/v1/models") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ object: "list", data: [{ id: "qwen4-35b-a3b", object: "model" }] }));
      return;
    }

    if (req.url === "/props") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ total_slots: 1, default_generation_settings: { n_ctx: 32768 } }));
      return;
    }

    if (req.method === "POST" && req.url === "/v1/chat/completions") {
      const auth = req.headers["authorization"] || "";
      if (auth === "Bearer bad-key") {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: { message: "Invalid API Key", type: "authentication_error" } }));
        return;
      }

      let body = "";
      req.on("data", (chunk) => { body += chunk; });
      req.on("end", async () => {
        let parsed = {};
        try { parsed = JSON.parse(body); } catch {}
        capturedRequests.push(parsed);

        const msgs = parsed.messages || [];
        const lastUser = [...msgs].reverse().find((m) => m.role === "user")?.content || "";
        const hasWebContext = lastUser.includes("Local Web Search Results for:");
        const isSlow = lastUser.includes("__slow__");
        const isInlineThink = lastUser.includes("__inline_think__");

        res.writeHead(200, {
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache",
          "Connection": "close",
        });

        const sendDelta = (delta, extras = {}) => {
          if (res.writableEnded || res.destroyed) return false;
          const frame = {
            id: "chatcmpl-synth",
            object: "chat.completion.chunk",
            model: parsed.model || "qwen4-35b-a3b",
            choices: [{ index: 0, delta, finish_reason: null }],
            ...extras,
          };
          res.write(`data: ${JSON.stringify(frame)}\n\n`);
          return true;
        };

        let reasoningChunks = [];
        let contentChunks = [];

        if (isSlow) {
          reasoningChunks = ["Preparing a long streaming block to verify clean mid-stream cancellation... "];
          for (let i = 1; i <= 40; i++) {
            contentChunks.push(`Line ${i} streamed live on pure CPU.\n`);
          }
        } else if (hasWebContext) {
          reasoningChunks = [
            "Reviewing local sources returned by /api/search... ",
            "Checking citation numbers [1] and [2] for an accurate grounded summary.",
          ];
          contentChunks = [
            "Here are the key highlights from the live verified sources:\n\n",
            "- **Major Python 3.13 upgrades**: improved interactive interpreter, experimental free-threaded (no-GIL) builds, and an experimental JIT compiler documented in [1] and [2].\n",
            "- **Ecosystem context**: local references confirm steady adoption and tooling support across Python 3.13+ [1].\n\n",
            "> Synthesized locally from zero-key web search results.",
          ];
        } else if (isInlineThink) {
          contentChunks = [
            "<think>Quick verification that inline think tags are stripped cleanly.</think>",
            "Clean response with zero raw `think` tag leakage in the visible body.",
          ];
        } else {
          reasoningChunks = [
            "Designing a clean asyncio singleflight LRU cache. ",
            "Deduplicating concurrent misses per key to prevent thundering herds.",
          ];
          contentChunks = [
            "Here is a production-ready **asyncio singleflight + LRU** implementation:\n\n",
            "```python\n",
            "# Singleflight LRU cache (0 thundering herd)\n",
            "import asyncio\n",
            "from collections import OrderedDict\n\n",
            "class SingleflightLRU:\n",
            "    def __init__(self, maxsize: int = 128, tag: str = 'cpu-lru'):\n",
            "        self.maxsize = maxsize\n",
            "        self.tag = tag  # label like \"qwen4-cpu\"\n",
            "        self.cache: OrderedDict[str, object] = OrderedDict()\n",
            "        self.inflight: dict[str, asyncio.Future] = {}\n\n",
            "    async def get_or_compute(self, key: str, fn):\n",
            "        if key in self.cache:\n",
            "            self.cache.move_to_end(key)\n",
            "            return self.cache[key]\n",
            "        if key in self.inflight:\n",
            "            return await self.inflight[key]\n",
            "        fut = asyncio.get_running_loop().create_future()\n",
            "        self.inflight[key] = fut\n",
            "        try:\n",
            "            val = await fn()\n",
            "            self.cache[key] = val\n",
            "            if len(self.cache) > self.maxsize:\n",
            "                self.cache.popitem(last=False)\n",
            "            fut.set_result(val)\n",
            "            return val\n",
            "        finally:\n",
            "            self.inflight.pop(key, None)\n",
            "```\n\n",
            "**O(1)** lookup complexity and **1 single upstream call** across 30 concurrent coroutines.",
          ];
        }

        let closed = false;
        res.on("close", () => {
          if (!res.writableEnded) closed = true;
        });

        // Simulate realistic cold-start prompt-eval latency on turn 1 so UI phase banner renders
        const userTurns = msgs.filter((m) => m.role === "user").length;
        const isCold = userTurns <= 1;
        await sleep(isCold ? 180 : 30);

        for (const r of reasoningChunks) {
          if (closed) break;
          sendDelta({ reasoning_content: r });
          await sleep(isSlow ? 45 : 35);
        }
        for (const c of contentChunks) {
          if (closed) break;
          sendDelta({ content: c });
          await sleep(isSlow ? 65 : 22);
        }

        if (!closed && !res.writableEnded) {
          const finalFrame = {
            id: "chatcmpl-synth",
            object: "chat.completion.chunk",
            model: parsed.model || "qwen4-35b-a3b",
            choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
            usage: { prompt_tokens: 312, completion_tokens: 84, total_tokens: 396 },
            timings: {
              cache_n: isCold ? 0 : 396,
              prompt_n: isCold ? 312 : 96,
              prompt_per_second: 164.2,
              predicted_n: 84,
              predicted_per_second: 42.6,
            },
          };
          res.write(`data: ${JSON.stringify(finalFrame)}\n\n`);
          res.write("data: [DONE]\n\n");
          res.end();
        }
      });
      return;
    }

    res.writeHead(404);
    res.end("Not Found");
  });

  return new Promise((resolvePromise) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolvePromise({ server, port: addr.port, capturedRequests, state });
    });
  });
}

// ---------------------------------------------------------------------------
// 2. Start Real webui/server.py
// ---------------------------------------------------------------------------
async function startWebUI(backendPort) {
  // Find an unused local port cleanly
  const probe = http.createServer();
  const webPort = await new Promise((r) => probe.listen(0, "127.0.0.1", () => {
    const p = probe.address().port;
    probe.close(() => r(p));
  }));

  const proc = spawn(
    "python3",
    [
      join(REPO_ROOT, "webui/server.py"),
      "--host", "127.0.0.1",
      "--port", String(webPort),
      "--backend", `http://127.0.0.1:${backendPort}`,
      "--allow-custom-backend",
    ],
    {
      env: { ...process.env, QWEN4_WEBUI_QUIET: "1" },
      stdio: ["ignore", "pipe", "pipe"],
    }
  );

  // Wait for /api/config to come alive
  const baseUrl = `http://127.0.0.1:${webPort}`;
  for (let i = 0; i < 40; i++) {
    try {
      const r = await fetch(`${baseUrl}/api/config`);
      if (r.ok) return { proc, port: webPort, baseUrl };
    } catch {}
    await sleep(100);
  }
  proc.kill("SIGKILL");
  throw new Error("webui/server.py failed to start in time");
}

// ---------------------------------------------------------------------------
// 3. UI Containment Guardrail Evaluator (matches agent-kit/guards/ui-containment.mjs)
// ---------------------------------------------------------------------------
async function assertNoContainmentOverflow(page, label) {
  const issues = await page.evaluate(() => {
    const visible = (el) => {
      const s = getComputedStyle(el);
      if (s.display === "none" || s.visibility === "hidden" || parseFloat(s.opacity) === 0) return false;
      const r = el.getBoundingClientRect();
      return r.width > 0.5 && r.height > 0.5;
    };
    const desc = (el) => `${el.tagName.toLowerCase()}${el.id ? "#" + el.id : ""}${typeof el.className === "string" && el.className.trim() ? "." + el.className.trim().split(/\s+/).slice(0, 2).join(".") : ""}`;
    const errs = [];
    if (document.documentElement.scrollWidth > window.innerWidth + 1) {
      errs.push(`page horizontal overflow: scrollWidth=${document.documentElement.scrollWidth} > innerWidth=${window.innerWidth}`);
    }
    const boxes = [...document.querySelectorAll("section, article, form, dialog, [role='dialog'], [class*='card'], [class*='panel'], [class*='modal'], [class*='box']")]
      .filter((el) => {
        if (!visible(el)) return false;
        const s = getComputedStyle(el);
        return parseFloat(s.borderLeftWidth) > 0 || parseFloat(s.borderRightWidth) > 0 || el.tagName === "FORM";
      });
    const seen = new Set();
    for (const box of boxes) {
      const bs = getComputedStyle(box);
      if (bs.overflowX === "auto" || bs.overflowX === "scroll") continue;
      const br = box.getBoundingClientRect();
      for (const child of box.querySelectorAll("input, select, textarea, button, a, p, h1, h2, h3, div, span")) {
        if (!visible(child)) continue;
        let p = child.parentElement;
        let scrollAnc = false;
        while (p && p !== box) {
          const ps = getComputedStyle(p);
          if (ps.overflowX === "auto" || ps.overflowX === "scroll" || ps.overflowX === "hidden") {
            scrollAnc = true;
            break;
          }
          p = p.parentElement;
        }
        if (scrollAnc) continue;
        const cr = child.getBoundingClientRect();
        if (cr.right - br.right > 1.5 || br.left - cr.left > 1.5) {
          const key = `${desc(child)}->${desc(box)}`;
          if (!seen.has(key)) {
            seen.add(key);
            errs.push(`${key} overflows horizontally`);
          }
        }
      }
    }
    return errs;
  });
  assert.equal(issues.length, 0, `[containment ${label}] overflow detected:\n  ${issues.join("\n  ")}`);
}

async function maybeShot(page, name) {
  if (!SHOT_DIR) return;
  await page.screenshot({ path: join(SHOT_DIR, name) });
}

// ---------------------------------------------------------------------------
// 4. Synthetic User Journeys
// ---------------------------------------------------------------------------
async function run() {
  const mock = await startMockLLM();
  const web = await startWebUI(mock.port);
  const launchOpts = { headless: true };
  if (process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    launchOpts.executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  } else if (!existsSync(chromium.executablePath())) {
    for (const cand of [
      "/usr/bin/chromium",
      "/usr/bin/chromium-browser",
      "/usr/bin/google-chrome",
      "/usr/bin/brave-browser",
      "/opt/brave-origin-bin/brave",
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
      "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    ]) {
      if (existsSync(cand)) {
        launchOpts.executablePath = cand;
        break;
      }
    }
  }
  const browser = await chromium.launch(launchOpts);

  const consoleErrors = [];
  const pageErrors = [];
  let passed = 0;

  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      permissions: ["clipboard-read", "clipboard-write"],
    });
    const page = await context.newPage();
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => pageErrors.push(err.message));

    // -----------------------------------------------------------------------
    // Journey 1: Onboarding Wizard (Offline), Live 503 Loading Card, Guide Modal & Cold Start Honesty
    // -----------------------------------------------------------------------
    // 1A. Offline Onboarding Wizard
    mock.state.mode = "offline";
    await page.goto(web.baseUrl, { waitUntil: "networkidle" });
    await page.waitForSelector("#offlineCard:not(.hidden)", { timeout: 6000 });
    const hostPillTxt = (await page.textContent("#onboardHostPill")).trim();
    assert.ok(hostPillTxt.length > 4 && !hostPillTxt.includes("Detecting"), `Expected detected hardware in host pill, got: ${hostPillTxt}`);
    await page.click('[data-copy-target="onboardCmdInstall"]');
    await assertNoContainmentOverflow(page, "1440-onboarding-offline");
    await maybeShot(page, "07-onboarding-offline.png");

    // 1B. Live 503 Loading Model Progress Card + Auto-transition to Ready
    mock.state.mode = "loading";
    await page.goto(web.baseUrl, { waitUntil: "networkidle" });
    await page.waitForSelector("#loadingCard:not(.hidden)", { timeout: 6000 });
    await page.waitForSelector("#connDot.loading", { timeout: 4000 });
    await assertNoContainmentOverflow(page, "1440-loading-card");
    await maybeShot(page, "08-loading-progress.png");

    // Flip backend ready -> UI auto-polls and transitions cleanly to green Online without reload!
    mock.state.mode = "ok";
    await page.waitForSelector("#connDot.online", { timeout: 6000 });
    await page.waitForSelector("#loadingCard", { state: "hidden", timeout: 4000 });

    // 1C. Quick Guide Modal
    await page.click("#btnGuide");
    await page.waitForSelector("#guideModal:not(.hidden)", { timeout: 3000 });
    await assertNoContainmentOverflow(page, "1440-guide-modal");
    await maybeShot(page, "09-guide-modal.png");
    await page.click("#btnGuideDone");
    await page.waitForSelector("#guideModal", { state: "hidden", timeout: 3000 });

    const emptyVisible = await page.isVisible("#emptyState");
    assert.equal(emptyVisible, true, "Cold start must display honest empty state");
    const emptyThreadText = (await page.textContent("#threadList")).trim();
    assert.match(emptyThreadText, /No conversations yet/, "Sidebar must not contain fake demo threads");
    const sideToksInit = (await page.textContent("#sideToks")).trim();
    assert.equal(sideToksInit, "-", "Telemetry must not show fake tok/s on cold start");
    const connText = (await page.textContent("#connText")).trim();
    assert.match(connText, /qwen4-35b-a3b/, "Status pill must reflect real connected model");
    const rtCtx = (await page.textContent("#rtCtx")).trim();
    assert.match(rtCtx, /32k tokens/, "Runtime strip must display real server context window");
    const rtSearch = (await page.textContent("#rtSearch")).trim();
    assert.match(rtSearch, /0 keys/, "Runtime strip must display local zero-key search status");

    await assertNoContainmentOverflow(page, "1440-cold-start");
    await maybeShot(page, "01-cold-start.png");
    console.log("[PASS 1/6] Offline onboarding wizard, 503 live loading auto-transition, guide modal & cold-start honesty");
    passed++;

    // -----------------------------------------------------------------------
    // Journey 2: Live Streaming Chat + Real-Time tok/s + Collapsible Think + Code Copy
    // -----------------------------------------------------------------------
    await page.fill("#promptInput", "Write an asyncio singleflight LRU cache in Python.");
    await page.press("#promptInput", "Enter");

    // Catch active streaming HUD state mid-flight
    await page.waitForSelector("#liveHud.streaming", { timeout: 4000 });
    await page.waitForSelector("#btnStop:not(.hidden)", { timeout: 4000 });
    await page.waitForFunction(() => {
      const t = document.querySelector("#hudToks")?.textContent || "";
      return /\d+\.\d+\s*tok\/s/.test(t) && !t.startsWith("0.0");
    }, { timeout: 5000 });

    // Wait for completion
    await page.waitForSelector("#btnSend:not(.hidden)", { timeout: 10000 });
    const hudFinal = (await page.textContent("#hudToks")).trim();
    assert.equal(hudFinal, "42.6 tok/s", `Expected final HUD tok/s 42.6, got ${hudFinal}`);

    const statsText = (await page.textContent(".msg.assistant .msg-stats")).trim();
    assert.match(statsText, /42\.6 tok\/s/, "Message footer must show tok/s");
    assert.match(statsText, /Cold \d+\.\d+s/, "Turn 1 footer must show Cold TTFT badge");
    assert.match(statsText, /Prompt 164 tok\/s/, "Message footer must show prompt eval speed");
    assert.match(statsText, /84 tok/, "Message footer must show generated tokens");
    assert.match(statsText, /Total \d+\.\d+s/, "Message footer must show total turn duration");
    assert.match((await page.textContent("#sideCache")).trim(), /COLD \(0t\)/, "Sidebar telemetry must report COLD (0t) on turn 1");

    // Verify syntax highlighter preserves single quotes, double quotes, and comments verbatim!
    const renderedCode = await page.locator(".code-pre code").first().textContent();
    assert.ok(renderedCode.includes("# Singleflight LRU cache (0 thundering herd)"), "Comment in code block must not be corrupted");
    assert.ok(renderedCode.includes("tag: str = 'cpu-lru'"), "Single-quoted string in code block must not be corrupted");
    assert.ok(renderedCode.includes('# label like "qwen4-cpu"'), "Double-quoted string inside comment must not be corrupted");

    // Collapsible reasoning check (must be collapsed after finish, never leaked raw)
    const thinkDetails = page.locator(".msg.assistant details.think-details");
    assert.equal(await thinkDetails.count(), 1, "Collapsible reasoning block must render");
    assert.equal(await thinkDetails.getAttribute("open"), null, "Reasoning block should collapse once answer finishes");
    const visibleAnswer = await page.textContent(".msg.assistant .assistant-body");
    assert.ok(!visibleAnswer.includes("<think>"), "Raw <think> must never leak into answer body");
    await thinkDetails.locator("summary").click();
    assert.notEqual(await thinkDetails.getAttribute("open"), null, "Clicking reasoning summary must expand it");

    // Code copy button check
    const copyBtn = page.locator(".msg.assistant .copy-code-btn").first();
    await copyBtn.click();
    await page.waitForFunction(() => document.querySelector(".msg.assistant .copy-code-btn")?.textContent?.includes("Copied"), { timeout: 2000 });

    await assertNoContainmentOverflow(page, "1440-chat-code");
    await maybeShot(page, "02-chat-code-toks.png");
    console.log("[PASS 2/6] Streaming chat, live tok/s HUD, collapsible thinking, and code copy");
    passed++;

    // -----------------------------------------------------------------------
    // Journey 3: REAL LIVE Local Web Search End-to-End (NOT Mocked!)
    // -----------------------------------------------------------------------
    await page.click("#btnWebSearch");
    assert.equal(await page.getAttribute("#btnWebSearch", "aria-pressed"), "true", "Web Search toggle must activate");

    await page.fill("#promptInput", "What are the main new features in Python 3.13? Cite your sources.");
    await page.press("#promptInput", "Enter");

    // Wait for real live search sources to render + answer to complete
    await page.waitForSelector(".search-box .source-card", { timeout: 12000 });
    await page.waitForSelector("#btnSend:not(.hidden)", { timeout: 12000 });

    const sourceCount = await page.locator(".msg.assistant").last().locator(".source-card").count();
    assert.ok(sourceCount >= 2, `Expected >= 2 real live web search sources, got ${sourceCount}`);

    const firstHref = await page.locator(".msg.assistant").last().locator(".source-card").first().getAttribute("href");
    assert.match(firstHref || "", /^https?:\/\//, `Expected real HTTP(S) URL in source card, got ${firstHref}`);

    // Verify grounded web context was injected into the actual LLM request
    const lastLLMReq = mock.capturedRequests[mock.capturedRequests.length - 1];
    const lastUserPayload = [...lastLLMReq.messages].reverse().find((m) => m.role === "user")?.content || "";
    assert.ok(lastUserPayload.includes("Local Web Search Results for:"), "Grounded web search results must be injected into LLM prompt");

    // Verify clickable inline citation chips [1] rendered in answer body + Warm prefix cache hit on Turn 2
    const citeChips = await page.locator(".msg.assistant").last().locator("a.cite-chip").count();
    assert.ok(citeChips >= 1, `Expected clickable inline citation chips [1], got ${citeChips}`);
    const turn2Stats = (await page.locator(".msg.assistant").last().locator(".msg-stats").textContent()) || "";
    assert.match(turn2Stats, /Warm \d+\.\d+s · cache 396 tok/, `Expected Warm prefix cache telemetry on Turn 2, got: ${turn2Stats}`);
    assert.match(turn2Stats, /Web \d+ms/, `Expected Web search latency in footer, got: ${turn2Stats}`);
    assert.match((await page.textContent("#sideCache")).trim(), /HIT 396t/, "Sidebar telemetry must report prefix cache HIT on turn 2");

    // Multi-turn follow-up web search contextualization ("What about its performance?" inherits "Python 3.13" from Turn 2!)
    await page.fill("#promptInput", "What about its performance?");
    await page.press("#promptInput", "Enter");
    await page.waitForSelector("#btnSend:not(.hidden)", { timeout: 12000 });
    const followupHead = (await page.locator(".msg.assistant").last().locator(".search-head-left").textContent()) || "";
    assert.match(followupHead.toLowerCase(), /python/, `Expected follow-up web search to carry thread subject 'python', got: ${followupHead}`);

    await assertNoContainmentOverflow(page, "1440-websearch");
    await maybeShot(page, "03-live-websearch.png");
    console.log(`[PASS 3/6] Real LIVE local web search + multi-turn follow-up context (${sourceCount} sources + ${citeChips} citations)`);
    passed++;

    // -----------------------------------------------------------------------
    // Journey 4: Inline <think> Safety + Mid-Stream Stop + Regenerate + Reload Persistence
    // -----------------------------------------------------------------------
    await page.click("#btnWebSearch"); // toggle OFF
    await page.fill("#promptInput", "Test inline __inline_think__");
    await page.press("#promptInput", "Enter");
    await page.waitForSelector("#btnSend:not(.hidden)", { timeout: 8000 });
    const inlineBody = await page.locator(".msg.assistant").last().locator(".assistant-body").textContent();
    assert.ok(!inlineBody.includes("<think>"), "Inline <think> tag must be stripped cleanly into disclosure");
    assert.equal(await page.locator(".msg.assistant").last().locator("details.think-details").count(), 1);

    // Mid-stream Stop
    await page.fill("#promptInput", "Generate a long __slow__ stream");
    await page.press("#promptInput", "Enter");
    await page.waitForSelector("#btnStop:not(.hidden)", { timeout: 4000 });
    await sleep(260);
    await page.click("#btnStop");
    await page.waitForSelector("#btnSend:not(.hidden)", { timeout: 5000 });
    const stoppedMeta = await page.locator(".msg.assistant").last().locator(".msg-stats").textContent();
    assert.match(stoppedMeta || "", /Stopped/, "Stopping mid-stream must mark message as Stopped");

    // Regenerate on a new clean thread + verify reload persistence
    await page.click("#btnNewChat");
    assert.equal(await page.isVisible("#emptyState"), true, "New chat must return to clean empty state");
    await page.fill("#promptInput", "Test persistence and regenerate.");
    await page.press("#promptInput", "Enter");
    await page.waitForSelector("#btnSend:not(.hidden)", { timeout: 8000 });
    const reqsBeforeRegen = mock.capturedRequests.length;
    await page.locator('.msg.assistant [data-action="regen"]').last().click();
    await page.waitForSelector("#btnSend:not(.hidden)", { timeout: 8000 });
    assert.equal(mock.capturedRequests.length, reqsBeforeRegen + 1, "Regenerate must trigger a fresh completion");

    // Verify 2 threads persist across full reload
    const threadsBeforeReload = await page.locator(".thread-item").count();
    assert.equal(threadsBeforeReload, 2, "Sidebar should contain 2 real conversations");
    await page.reload({ waitUntil: "networkidle" });
    await page.waitForSelector("#connDot.online", { timeout: 5000 });
    assert.equal(await page.locator(".thread-item").count(), 2, "Conversations must persist across page reload");
    console.log("[PASS 4/6] Inline <think> filter, mid-stream Stop, Regenerate, and reload persistence");
    passed++;

    // -----------------------------------------------------------------------
    // Journey 5: Settings Modal Containment + 401 Auth Error Recovery
    // -----------------------------------------------------------------------
    await page.click("#btnSettings");
    await page.waitForSelector("#settingsModal:not(.hidden)", { timeout: 3000 });
    await page.click("#btnTestConn");
    await page.waitForFunction(() => document.querySelector("#cfgTestStatus")?.textContent?.includes("Connected"), { timeout: 4000 });
    await assertNoContainmentOverflow(page, "1440-settings-modal");
    await maybeShot(page, "04-settings-modal.png");

    // Simulate invalid API key -> crisp inline error banner
    await page.fill("#cfgApiKey", "bad-key");
    await page.click('#settingsForm button[type="submit"]');
    await page.fill("#promptInput", "Test 401 auth error");
    await page.press("#promptInput", "Enter");
    await page.waitForSelector("#errorBanner:not(.hidden)", { timeout: 6000 });
    const errText = await page.textContent("#errorDetail");
    assert.match(errText || "", /Invalid API Key/, `Expected crisp 401 error banner, got: ${errText}`);

    // Recover by clearing invalid key
    await page.click("#btnSettings");
    await page.fill("#cfgApiKey", "");
    await page.click('#settingsForm button[type="submit"]');
    await page.click("#btnDismissError");
    console.log("[PASS 5/6] Settings modal containment, connection test, and 401 error recovery");
    passed++;

    // -----------------------------------------------------------------------
    // Journey 6: Mobile 390x844 Responsive Layout, Source Cards & Drawer Containment
    // -----------------------------------------------------------------------
    await page.setViewportSize({ width: 390, height: 844 });
    // Switch to thread 1 (contains code block + web search sources!)
    await page.click("#btnOpenSidebar");
    await sleep(250);
    await assertNoContainmentOverflow(page, "390-mobile-drawer");
    await maybeShot(page, "06-mobile-drawer.png");

    await page.locator(".thread-item").nth(1).click();
    await sleep(250);
    await assertNoContainmentOverflow(page, "390-mobile-chat");
    await maybeShot(page, "05-mobile-chat.png");
    console.log("[PASS 6/6] Mobile 390x844 responsive drawer & zero-overflow containment");
    passed++;

    assert.equal(pageErrors.length, 0, `Uncaught page errors: ${pageErrors.join("; ")}`);
    assert.equal(consoleErrors.filter((e) => !e.includes("401")).length, 0, `Unexpected console errors: ${consoleErrors.join("; ")}`);

    console.log(`\nALL ${passed}/6 SYNTHETIC USER JOURNEYS PASSED (live web search + live tok/s + zero overflow)`);
  } finally {
    await browser.close();
    web.proc.kill("SIGTERM");
    mock.server.close();
  }
}

run().catch((err) => {
  console.error("\n[SYNTHETIC TEST FAILED]", err);
  process.exit(1);
});
