/* qwen4-cpu SOTA 2026 Web Chat Frontend (Zero build dependencies) */
(() => {
  'use strict';

  const STORAGE_THREADS = 'qwen4_cpu_threads_v1';
  const STORAGE_SETTINGS = 'qwen4_cpu_settings_v1';
  const DEFAULT_SYSTEM_PROMPT =
    "You are a concise, rigorous technical assistant running locally (Qwen4-35B-A3B). Reply in the user's language and always follow the conversation context. When local web search results or fetched website pages are provided in the message, use them directly with inline citations [1], [2] without claiming you lack web access.";

  const $ = (id) => document.getElementById(id);

  const els = {
    appShell: $('appShell'),
    sidebarScrim: $('sidebarScrim'),
    btnOpenSidebar: $('btnOpenSidebar'),
    btnCloseSidebar: $('btnCloseSidebar'),
    btnNewChat: $('btnNewChat'),
    threadList: $('threadList'),
    threadEmpty: $('threadEmpty'),
    threadTitle: $('threadTitle'),
    connPill: $('connPill'),
    connDot: $('connDot'),
    connText: $('connText'),
    sideToks: $('sideToks'),
    sideTtft: $('sideTtft'),
    sideTtftLabel: $('sideTtftLabel'),
    sidePrompt: $('sidePrompt'),
    sideCache: $('sideCache'),
    ctxText: $('ctxText'),
    ctxFill: $('ctxFill'),
    rtServer: $('rtServer'),
    rtSlots: $('rtSlots'),
    rtCold: $('rtCold'),
    rtCtx: $('rtCtx'),
    rtSearch: $('rtSearch'),
    rtSearchSub: $('rtSearchSub'),
    brandComputeMode: $('brandComputeMode'),
    loadingCard: $('loadingCard'),
    loadTitle: $('loadTitle'),
    loadPct: $('loadPct'),
    loadFill: $('loadFill'),
    loadBytes: $('loadBytes'),
    loadEta: $('loadEta'),
    loadStorageNote: $('loadStorageNote'),
    offlineCard: $('offlineCard'),
    onboardHostPill: $('onboardHostPill'),
    onboardRecDesc: $('onboardRecDesc'),
    onboardCmdInstall: $('onboardCmdInstall'),
    quickBackendUrl: $('quickBackendUrl'),
    quickApiKey: $('quickApiKey'),
    btnQuickConnect: $('btnQuickConnect'),
    btnGuide: $('btnGuide'),
    guideModal: $('guideModal'),
    btnCloseGuide: $('btnCloseGuide'),
    btnGuideDone: $('btnGuideDone'),
    guideHostSummary: $('guideHostSummary'),
    liveHud: $('liveHud'),
    hudToks: $('hudToks'),
    hudMeta: $('hudMeta'),
    btnExport: $('btnExport'),
    btnSettings: $('btnSettings'),
    errorBanner: $('errorBanner'),
    errorTitle: $('errorTitle'),
    errorDetail: $('errorDetail'),
    btnDismissError: $('btnDismissError'),
    chatScroll: $('chatScroll'),
    emptyState: $('emptyState'),
    emptyModelLine: $('emptyModelLine'),
    starterGrid: $('starterGrid'),
    messages: $('messages'),
    composerForm: $('composerForm'),
    promptInput: $('promptInput'),
    btnWebSearch: $('btnWebSearch'),
    webSearchState: $('webSearchState'),
    reasoningEffort: $('reasoningEffort'),
    draftTokenHint: $('draftTokenHint'),
    btnStop: $('btnStop'),
    btnSend: $('btnSend'),
    settingsModal: $('settingsModal'),
    btnCloseSettings: $('btnCloseSettings'),
    settingsForm: $('settingsForm'),
    cfgBaseUrl: $('cfgBaseUrl'),
    cfgApiKey: $('cfgApiKey'),
    cfgModel: $('cfgModel'),
    cfgTemp: $('cfgTemp'),
    cfgMaxTokens: $('cfgMaxTokens'),
    cfgCtxSize: $('cfgCtxSize'),
    cfgSystemPrompt: $('cfgSystemPrompt'),
    cfgSearxng: $('cfgSearxng'),
    cfgFetchPages: $('cfgFetchPages'),
    cfgProviders: $('cfgProviders'),
    cfgTestStatus: $('cfgTestStatus'),
    btnTestConn: $('btnTestConn'),
  };

  let settings = loadSettings();
  let threads = loadThreads();
  let activeThreadId = threads.length ? threads[0].id : null;
  let webSearchEnabled = false;
  let activeAbort = null;
  let isGenerating = false;

  function loadSettings() {
    const defaults = {
      baseUrl: '/v1',
      apiKey: '',
      model: 'qwen4-35b-a3b',
      temperature: 0.6,
      maxTokens: 4096,
      ctxSize: 32768,
      systemPrompt: DEFAULT_SYSTEM_PROMPT,
      searxngUrl: '',
      fetchPages: true,
    };
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_SETTINGS) || '{}');
      return { ...defaults, ...saved };
    } catch {
      return defaults;
    }
  }

  function saveSettings() {
    localStorage.setItem(STORAGE_SETTINGS, JSON.stringify(settings));
  }

  function loadThreads() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_THREADS) || '[]');
      return Array.isArray(raw) ? raw : [];
    } catch {
      return [];
    }
  }

  function saveThreads() {
    localStorage.setItem(STORAGE_THREADS, JSON.stringify(threads));
  }

  function getActiveThread() {
    return threads.find((t) => t.id === activeThreadId) || null;
  }

  function createThread(initialTitle = 'New conversation') {
    const t = {
      id: 't_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 6),
      title: initialTitle,
      createdAt: Date.now(),
      messages: [],
    };
    threads.unshift(t);
    activeThreadId = t.id;
    saveThreads();
    return t;
  }

  function estimateTokens(str) {
    if (!str) return 0;
    return Math.max(1, Math.ceil(str.length / 3.8));
  }

  function escapeHtml(str) {
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function safeUrl(url) {
    try {
      const u = new URL(url, window.location.origin);
      if (u.protocol === 'http:' || u.protocol === 'https:') return u.href;
    } catch {}
    return '#';
  }

  function highlightCode(code, lang) {
    const raw = String(code || '');
    const l = (lang || '').toLowerCase();
    if (!['python', 'py', 'js', 'javascript', 'ts', 'typescript', 'bash', 'sh', 'sql', 'c', 'cpp', 'rust', 'json'].includes(l)) {
      return escapeHtml(raw);
    }
    const commentPat = ['python', 'py', 'bash', 'sh'].includes(l)
      ? '#[^\\n]*'
      : l === 'sql'
      ? '--[^\\n]*'
      : '//[^\\n]*';
    const tokenRe = new RegExp(
      `(${commentPat})|("(?:\\\\.|[^"\\\\\\n])*"|'(?:\\\\.|[^'\\\\\\n])*')|\\b(async|await|break|case|class|const|continue|def|elif|else|enum|export|false|fn|for|from|function|if|impl|import|in|let|match|mut|new|None|null|pub|raise|return|SELECT|FROM|WHERE|WITH|GROUP|ORDER|BY|OVER|PARTITION|AS|JOIN|LEFT|INNER|struct|switch|throw|true|True|False|try|typeof|var|while|yield)\\b|\\b(\\d+(?:\\.\\d+)?)\\b`,
      'g'
    );
    let out = '';
    let last = 0;
    let m;
    while ((m = tokenRe.exec(raw)) !== null) {
      if (m.index > last) out += escapeHtml(raw.slice(last, m.index));
      const matched = escapeHtml(m[0]);
      if (m[1]) out += `<span class="tok-com">${matched}</span>`;
      else if (m[2]) out += `<span class="tok-str">${matched}</span>`;
      else if (m[3]) out += `<span class="tok-kw">${matched}</span>`;
      else if (m[4]) out += `<span class="tok-num">${matched}</span>`;
      else out += matched;
      last = tokenRe.lastIndex;
    }
    if (last < raw.length) out += escapeHtml(raw.slice(last));
    return out;
  }

  function renderInline(rawText, sources) {
    let s = escapeHtml(rawText);
    // Inline code first via placeholder so formatting doesn't corrupt code
    const codeStashes = [];
    s = s.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeStashes.length;
      codeStashes.push(`<code>${code}</code>`);
      return `\u0001${idx}\u0001`;
    });
    // Markdown links [label](url)
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
      return `<a href="${escapeHtml(safeUrl(url))}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });
    // Bold & italic
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
    // Inline web search citations [1], [2]
    if (Array.isArray(sources) && sources.length > 0) {
      s = s.replace(/\[(\d{1,2})\]/g, (full, numStr) => {
        const hit = sources.find((src) => String(src.index) === numStr);
        if (!hit) return full;
        const href = escapeHtml(safeUrl(hit.url));
        const tip = escapeHtml(`${hit.title} (${hit.domain})`);
        return `<a class="cite-chip" href="${href}" target="_blank" rel="noopener noreferrer" title="${tip}">[${numStr}]</a>`;
      });
    }
    return s.replace(/\u0001(\d+)\u0001/g, (_, idx) => codeStashes[Number(idx)] || '');
  }

  function renderMarkdown(mdText, sources) {
    const text = String(mdText || '').replace(/\r\n/g, '\n');
    const blocks = [];
    const fenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)(?:```|$)/g;
    let lastIndex = 0;
    let match;

    while ((match = fenceRe.exec(text)) !== null) {
      if (match.index > lastIndex) {
        blocks.push({ type: 'md', content: text.slice(lastIndex, match.index) });
      }
      blocks.push({ type: 'code', lang: match[1] || 'text', content: match[2].replace(/\n$/, '') });
      lastIndex = fenceRe.lastIndex;
    }
    if (lastIndex < text.length) {
      blocks.push({ type: 'md', content: text.slice(lastIndex) });
    }

    const htmlParts = [];
    for (const blk of blocks) {
      if (blk.type === 'code') {
        const encodedRaw = encodeURIComponent(blk.content);
        htmlParts.push(
          `<div class="code-block">` +
            `<div class="code-head">` +
              `<span>${escapeHtml(blk.lang)}</span>` +
              `<button type="button" class="copy-code-btn" data-code="${encodedRaw}">Copy</button>` +
            `</div>` +
            `<pre class="code-pre"><code>${highlightCode(blk.content, blk.lang)}</code></pre>` +
          `</div>`
        );
        continue;
      }

      const lines = blk.content.split('\n');
      let i = 0;
      while (i < lines.length) {
        const line = lines[i];
        if (!line.trim()) {
          i++;
          continue;
        }
        // Horizontal rule
        if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
          htmlParts.push('<hr>');
          i++;
          continue;
        }
        // Heading
        const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
        if (hMatch) {
          const lvl = hMatch[1].length;
          htmlParts.push(`<h${lvl}>${renderInline(hMatch[2], sources)}</h${lvl}>`);
          i++;
          continue;
        }
        // Table
        if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
          const parseRow = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
          const headers = parseRow(line);
          i += 2;
          const rows = [];
          while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
            rows.push(parseRow(lines[i]));
            i++;
          }
          htmlParts.push(
            `<div class="table-wrap"><table><thead><tr>${headers.map((h) => `<th>${renderInline(h, sources)}</th>`).join('')}</tr></thead><tbody>` +
            rows.map((r) => `<tr>${r.map((c) => `<td>${renderInline(c, sources)}</td>`).join('')}</tr>`).join('') +
            `</tbody></table></div>`
          );
          continue;
        }
        // Blockquote
        if (line.startsWith('>')) {
          const qlines = [];
          while (i < lines.length && lines[i].startsWith('>')) {
            qlines.push(lines[i].replace(/^>\s?/, ''));
            i++;
          }
          htmlParts.push(`<blockquote>${qlines.map((q) => renderInline(q, sources)).join('<br>')}</blockquote>`);
          continue;
        }
        // Unordered list
        if (/^\s*[-*]\s+/.test(line)) {
          const items = [];
          while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
            items.push(lines[i].replace(/^\s*[-*]\s+/, ''));
            i++;
          }
          htmlParts.push(`<ul>${items.map((it) => `<li>${renderInline(it, sources)}</li>`).join('')}</ul>`);
          continue;
        }
        // Ordered list (preserve starting index across separated numbered sections)
        const olFirst = line.match(/^\s*(\d+)\.\s+/);
        if (olFirst) {
          const startNum = Number(olFirst[1]);
          const items = [];
          while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
            items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
            i++;
          }
          const startAttr = startNum > 1 ? ` start="${startNum}"` : '';
          htmlParts.push(`<ol${startAttr}>${items.map((it) => `<li>${renderInline(it, sources)}</li>`).join('')}</ol>`);
          continue;
        }
        // Paragraph
        const plines = [];
        while (
          i < lines.length &&
          lines[i].trim() &&
          !/^(#{1,4})\s+/.test(lines[i]) &&
          !/^\s*[-*]\s+/.test(lines[i]) &&
          !/^\s*\d+\.\s+/.test(lines[i]) &&
          !lines[i].startsWith('>')
        ) {
          plines.push(lines[i]);
          i++;
        }
        htmlParts.push(`<p>${plines.map((p) => renderInline(p, sources)).join('<br>')}</p>`);
      }
    }
    return htmlParts.join('');
  }

  // Split inline <think>...</think> cleanly so raw tags never leak into visible answer
  function splitInlineThink(rawContent, explicitReasoning) {
    let think = explicitReasoning || '';
    let content = rawContent || '';
    const openIdx = content.indexOf('<think>');
    if (openIdx !== -1) {
      const closeIdx = content.indexOf('</think>', openIdx + 7);
      if (closeIdx !== -1) {
        const inner = content.slice(openIdx + 7, closeIdx).trim();
        think = think ? `${think}\n${inner}` : inner;
        content = (content.slice(0, openIdx) + content.slice(closeIdx + 8)).trimStart();
      } else {
        const inner = content.slice(openIdx + 7);
        think = think ? `${think}\n${inner}` : inner;
        content = content.slice(0, openIdx);
      }
    }
    return { think, content };
  }

  function showError(title, detail) {
    els.errorTitle.textContent = title;
    els.errorDetail.textContent = detail;
    els.errorBanner.classList.remove('hidden');
  }

  function hideError() {
    els.errorBanner.classList.add('hidden');
  }

  function updateContextGauge() {
    const thread = getActiveThread();
    let totalTok = estimateTokens(settings.systemPrompt);
    if (thread) {
      for (const m of thread.messages) {
        totalTok += estimateTokens(m.content || '') + estimateTokens(m.reasoning || '');
        if (m.searchContext) totalTok += estimateTokens(m.searchContext);
      }
    }
    const maxCtx = Math.max(2048, Number(settings.ctxSize) || 32768);
    const pct = Math.min(100, (totalTok / maxCtx) * 100);
    const maxK = Math.round(maxCtx / 1024);
    els.ctxText.textContent = `${totalTok.toLocaleString('en-US')} / ${maxK}k`;
    els.ctxFill.style.width = `${pct.toFixed(1)}%`;
  }

  function setHud(state, toksStr, metaStr) {
    els.liveHud.classList.remove('streaming', 'searching');
    if (state) els.liveHud.classList.add(state);
    els.hudToks.textContent = toksStr;
    els.hudMeta.textContent = metaStr;
  }

  function updateSidebarTelemetry(stats) {
    if (!stats) {
      els.sideToks.textContent = '-';
      els.sideTtft.textContent = '-';
      els.sideTtftLabel.textContent = 'Cold / TTFT';
      els.sidePrompt.textContent = '-';
      els.sideCache.textContent = '-';
      els.sideCache.className = 'tel-v';
      return;
    }
    els.sideToks.textContent = stats.toksPerSec ? `${stats.toksPerSec.toFixed(1)} tok/s` : '-';
    const isWarm = typeof stats.cacheN === 'number' && stats.cacheN > 0;
    els.sideTtftLabel.textContent = typeof stats.cacheN === 'number' ? (isWarm ? 'Warm TTFT' : 'Cold TTFT') : 'TTFT';
    els.sideTtft.textContent = stats.ttftSec != null ? `${stats.ttftSec.toFixed(2)} s` : '-';
    els.sidePrompt.textContent = stats.promptToksPerSec ? `${stats.promptToksPerSec.toFixed(0)} tok/s` : '-';
    if (typeof stats.cacheN === 'number') {
      els.sideCache.textContent = isWarm ? `HIT ${stats.cacheN}t` : 'COLD (0t)';
      els.sideCache.className = isWarm ? 'tel-v sky' : 'tel-v amber';
    } else {
      els.sideCache.textContent = '-';
      els.sideCache.className = 'tel-v';
    }
  }

  function renderThreadList() {
    els.threadList.innerHTML = '';
    if (!threads.length) {
      const empty = document.createElement('div');
      empty.className = 'thread-empty';
      empty.textContent = 'No conversations yet';
      els.threadList.appendChild(empty);
      return;
    }
    for (const t of threads) {
      const row = document.createElement('div');
      row.className = 'thread-item' + (t.id === activeThreadId ? ' active' : '');
      row.setAttribute('role', 'listitem');
      row.tabIndex = 0;

      const titleSpan = document.createElement('span');
      titleSpan.className = 'thread-item-title';
      titleSpan.textContent = t.title || 'New conversation';
      row.appendChild(titleSpan);

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'thread-del';
      delBtn.setAttribute('aria-label', 'Delete conversation');
      delBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg>';
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        deleteThread(t.id);
      });
      row.appendChild(delBtn);

      row.addEventListener('click', () => {
        if (isGenerating) stopGeneration();
        activeThreadId = t.id;
        closeMobileSidebar();
        renderAll();
      });
      els.threadList.appendChild(row);
    }
  }

  function deleteThread(id) {
    if (isGenerating && activeThreadId === id) stopGeneration();
    threads = threads.filter((t) => t.id !== id);
    if (activeThreadId === id) {
      activeThreadId = threads.length ? threads[0].id : null;
    }
    saveThreads();
    renderAll();
  }

  function buildSearchBoxHtml(msg) {
    if (msg.searching) {
      return (
        `<div class="search-box" data-role="search-box">` +
          `<div class="search-head">` +
            `<span class="search-head-left">Searching local web sources...</span>` +
            `<span class="search-meta">Public sources · 0 API keys</span>` +
          `</div>` +
        `</div>`
      );
    }
    if (!msg.searchResults || !msg.searchResults.length) {
      if (msg.searchAttempted) {
        return (
          `<div class="search-box" data-role="search-box">` +
            `<div class="search-head">` +
              `<span class="search-head-left">Local search: no matching sources found</span>` +
              `<span class="search-meta">${msg.searchElapsedMs || 0} ms</span>` +
            `</div>` +
          `</div>`
        );
      }
      return '';
    }
    const providers = (msg.searchProviders || []).join(', ');
    const cards = msg.searchResults.map((r) => (
      `<a class="source-card" href="${escapeHtml(safeUrl(r.url))}" target="_blank" rel="noopener noreferrer">` +
        `<div class="source-top">` +
          `<span class="source-idx">[${r.index}]</span>` +
          `<span class="source-dom">${escapeHtml(r.domain || r.source)}</span>` +
        `</div>` +
        `<div class="source-title">${escapeHtml(r.title)}</div>` +
      `</a>`
    )).join('');
    const qTag = msg.searchQuery ? ` · "${escapeHtml(msg.searchQuery)}"` : '';
    const nSrc = msg.searchResults.length;
    const srcLabel = nSrc > 1 ? `${nSrc} verified local sources` : `1 verified local source`;
    return (
      `<div class="search-box" data-role="search-box">` +
        `<div class="search-head">` +
          `<span class="search-head-left">${srcLabel}${qTag}</span>` +
          `<span class="search-meta">${msg.searchElapsedMs || 0} ms${providers ? ' · ' + escapeHtml(providers) : ''}</span>` +
        `</div>` +
        `<div class="sources-grid">${cards}</div>` +
      `</div>`
    );
  }

  function renderMessageNode(msg, idx, total) {
    const el = document.createElement('article');
    el.className = `msg ${msg.role}`;
    el.dataset.msgId = msg.id;

    if (msg.role === 'user') {
      const bubble = document.createElement('div');
      bubble.className = 'user-bubble';
      bubble.textContent = msg.content;
      el.appendChild(bubble);
      if (msg.usedSearch) {
        const meta = document.createElement('div');
        meta.className = 'user-meta';
        meta.textContent = 'Local web search enabled';
        el.appendChild(meta);
      }
      return el;
    }

    // Assistant message
    const { think, content } = splitInlineThink(msg.content, msg.reasoning);
    const head = document.createElement('div');
    head.className = 'assistant-head';
    head.innerHTML =
      `<img src="/assets/qwen4-cpu-mark.svg" alt="" class="assistant-avatar" width="22" height="22">` +
      `<span class="assistant-name">${escapeHtml(msg.model || settings.model || 'qwen4-35b-a3b')}</span>`;
    el.appendChild(head);

    const searchHtml = buildSearchBoxHtml(msg);
    if (searchHtml) {
      const wrap = document.createElement('div');
      wrap.innerHTML = searchHtml;
      el.appendChild(wrap.firstElementChild);
    }

    if (msg.streaming && !content && !think && !msg.searching) {
      const phaseEl = document.createElement('div');
      phaseEl.className = 'phase-banner';
      phaseEl.dataset.role = 'phase-banner';
      const elapsed = msg.promptWaitSec ? `${msg.promptWaitSec.toFixed(1)} s` : '0.0 s';
      const estPrompt = msg.promptEstTokens ? ` (~${msg.promptEstTokens} tok)` : '';
      const modeLabel = msg.waitingModelLoad
        ? 'Loading model weights on server'
        : (msg.isColdTurn ? 'Cold start · prompt eval' : 'Prefix cache / prompt eval');
      phaseEl.innerHTML = `<span class="phase-dot"></span><span>${modeLabel}${msg.waitingModelLoad ? '' : estPrompt} · ${elapsed}</span>`;
      el.appendChild(phaseEl);
    }

    if (think) {
      const details = document.createElement('details');
      details.className = 'think-details';
      if (msg.streaming && !content) details.open = true;
      const durLabel = msg.thinkSec ? (msg.thinkSec < 0.1 ? ' · <0.1 s' : ` · ${msg.thinkSec.toFixed(1)} s`) : '';
      details.innerHTML =
        `<summary class="think-summary">` +
          `<svg class="think-chevron" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><polyline points="9 18 15 12 9 6"/></svg>` +
          `<span>${msg.streaming && !content ? 'Reasoning...' : 'Reasoning' + durLabel}</span>` +
        `</summary>` +
        `<div class="think-body">${escapeHtml(think)}</div>`;
      el.appendChild(details);
    }

    const body = document.createElement('div');
    body.className = 'assistant-body';
    body.innerHTML = renderMarkdown(content, msg.searchResults) + (msg.streaming ? '<span class="stream-cursor"></span>' : '');
    el.appendChild(body);

    const footer = document.createElement('div');
    footer.className = 'msg-footer';
    const stats = msg.stats || {};
    const statBits = [];
    if (stats.toksPerSec) {
      statBits.push(`<span class="stat-speed">${stats.toksPerSec.toFixed(1)} tok/s</span>`);
    }
    if (stats.ttftSec != null) {
      if (typeof stats.cacheN === 'number' && stats.cacheN > 0) {
        statBits.push(`<span class="stat-warm">Warm ${stats.ttftSec.toFixed(2)}s · cache ${stats.cacheN} tok</span>`);
      } else if (typeof stats.cacheN === 'number' && stats.cacheN === 0) {
        statBits.push(`<span class="stat-cold">Cold ${stats.ttftSec.toFixed(2)}s</span>`);
      } else {
        statBits.push(`<span>TTFT ${stats.ttftSec.toFixed(2)}s</span>`);
      }
    }
    if (stats.promptToksPerSec) {
      const pn = stats.promptTokens ? ` (${stats.promptTokens}t)` : '';
      statBits.push(`<span>Prompt ${stats.promptToksPerSec.toFixed(0)} tok/s${pn}</span>`);
    }
    if (stats.tokens) {
      statBits.push(`<span>${stats.tokens} tok</span>`);
    }
    if (stats.totalSec != null) {
      statBits.push(`<span>Total ${stats.totalSec.toFixed(1)}s</span>`);
    }
    if (msg.searchElapsedMs) {
      statBits.push(`<span>Web ${msg.searchElapsedMs}ms</span>`);
    }
    if (msg.stopped) {
      statBits.push(`<span>Stopped</span>`);
    }

    const isLast = idx === total - 1;
    footer.innerHTML =
      `<div class="msg-stats">${statBits.join('')}</div>` +
      `<div class="msg-actions">` +
        `<button type="button" class="micro-btn" data-action="copy">Copy</button>` +
        (isLast && !isGenerating ? `<button type="button" class="micro-btn" data-action="regen">Regenerate</button>` : '') +
      `</div>`;

    footer.querySelector('[data-action="copy"]')?.addEventListener('click', (e) => {
      copyToClipboard(content, e.currentTarget);
    });
    footer.querySelector('[data-action="regen"]')?.addEventListener('click', () => {
      regenerateLast();
    });

    el.appendChild(footer);
    return el;
  }

  function renderMessages() {
    const thread = getActiveThread();
    els.messages.innerHTML = '';
    if (!thread || !thread.messages.length) {
      els.emptyState.classList.remove('hidden');
      els.threadTitle.textContent = 'New conversation';
      els.btnExport.disabled = true;
      updateSidebarTelemetry(null);
      updateContextGauge();
      return;
    }

    els.emptyState.classList.add('hidden');
    els.threadTitle.textContent = thread.title || 'Conversation';
    els.btnExport.disabled = false;

    const total = thread.messages.length;
    thread.messages.forEach((m, i) => {
      els.messages.appendChild(renderMessageNode(m, i, total));
    });

    const lastAssistant = [...thread.messages].reverse().find((m) => m.role === 'assistant' && m.stats);
    updateSidebarTelemetry(lastAssistant ? lastAssistant.stats : null);
    if (lastAssistant && lastAssistant.stats && !isGenerating) {
      setHud('', `${lastAssistant.stats.toksPerSec.toFixed(1)} tok/s`, `${lastAssistant.stats.tokens || 0} tok`);
    }
    updateContextGauge();
  }

  function renderAll() {
    renderThreadList();
    renderMessages();
  }

  function scrollToBottom() {
    els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
  }

  async function copyToClipboard(text, btn) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    if (btn) {
      const prev = btn.textContent;
      btn.textContent = 'Copied';
      btn.classList.add('copied');
      setTimeout(() => {
        btn.textContent = prev;
        btn.classList.remove('copied');
      }, 1400);
    }
  }

  // Delegate code block copy clicks
  els.messages.addEventListener('click', (e) => {
    const btn = e.target.closest('.copy-code-btn');
    if (!btn) return;
    const raw = decodeURIComponent(btn.dataset.code || '');
    copyToClipboard(raw, btn);
  });

  function setWebSearch(on) {
    webSearchEnabled = !!on;
    els.btnWebSearch.setAttribute('aria-pressed', webSearchEnabled ? 'true' : 'false');
    els.webSearchState.textContent = webSearchEnabled ? 'ON' : 'OFF';
  }

  function buildAuthHeaders(extra = {}) {
    const headers = { ...extra };
    if (settings.apiKey && settings.apiKey.trim()) {
      headers['Authorization'] = `Bearer ${settings.apiKey.trim()}`;
    }
    if (settings.baseUrl && settings.baseUrl.trim() && settings.baseUrl.trim() !== '/v1') {
      headers['X-Backend-Url'] = settings.baseUrl.trim();
    }
    return headers;
  }

  function getCompletionsEndpoint() {
    const b = (settings.baseUrl || '/v1').trim().replace(/\/+$/, '');
    if (b === '/v1' || b === '') return '/v1/chat/completions';
    // Route through local proxy when custom URL is used to avoid CORS issues
    return '/v1/chat/completions';
  }

  function formatEta(sec) {
    if (sec == null || !isFinite(sec)) return 'Estimating ETA...';
    if (sec < 5) return 'Finishing (< 5s)';
    if (sec < 60) return `~${sec}s remaining`;
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `~${m}m ${s < 10 ? '0' : ''}${s}s remaining`;
  }

  function updateOnboardingCards(data) {
    const host = data && data.host_info;
    const binfo = data && data.backend_info;

    if (host) {
      const cpuShort = String(host.cpu_model || 'CPU').replace(/\(R\)|\(TM\)|Processor|Core|CPU/gi, '').replace(/\s+/g, ' ').trim();
      const ramLabel = host.ram_gb ? `${host.ram_gb} GB RAM` : '';
      const isa = host.has_avx512 ? 'AVX-512' : 'AVX2';
      els.onboardHostPill.textContent = [cpuShort, `${host.cpu_cores || '?'}t`, ramLabel, isa].filter(Boolean).join(' · ');
      els.onboardRecDesc.textContent = `Detected profile for this machine: ${host.recommended_profile}.`;
      els.onboardCmdInstall.textContent = host.recommended_cmd || './qwen4 install';
      els.guideHostSummary.textContent = `${cpuShort} · ${ramLabel || 'CPU'} · MIT`;
    }

    if (binfo && binfo.compute_mode) {
      els.brandComputeMode.textContent = binfo.compute_mode === 'cpu' ? '100% Pure CPU' : 'GPU / Hybrid Mode';
    } else {
      els.brandComputeMode.textContent = 'Pure CPU · 0 GPU';
    }

    if (data && data.loading) {
      els.loadingCard.classList.remove('hidden');
      els.offlineCard.classList.add('hidden');
      els.starterGrid.classList.remove('hidden');
      const modeTag = binfo && binfo.compute_mode === 'cpu' ? '100% Pure CPU' : (binfo ? 'GPU / Hybrid' : 'Server');
      els.loadTitle.textContent = `One-time model load into RAM (${modeTag})...`;
      if (binfo && typeof binfo.percent === 'number') {
        els.loadPct.textContent = `${binfo.percent}%`;
        els.loadFill.style.width = `${Math.max(4, binfo.percent)}%`;
        const totStr = binfo.total_gb ? `${binfo.loaded_gb.toFixed(1)} / ${binfo.total_gb.toFixed(1)} GB` : `${binfo.loaded_gb.toFixed(1)} GB in RAM`;
        const spdStr = binfo.speed_mb_s ? ` · ${binfo.speed_mb_s} MB/s` : '';
        els.loadBytes.textContent = `${totStr}${spdStr}`;
        els.loadEta.textContent = formatEta(binfo.eta_sec);
        if (binfo.storage === 'network') {
          els.loadStorageNote.textContent = 'Reading from network storage (~1-2 min). Local NVMe (13 GB): ~5-10s. Then 0s wait between chats.';
        } else {
          els.loadStorageNote.textContent = 'Reading from local NVMe (~5-15s). Once in RAM, the model stays warm (0s wait between chats).';
        }
      } else {
        els.loadPct.textContent = '...';
        els.loadFill.style.width = '35%';
        els.loadBytes.textContent = 'Loading model weights on server...';
        els.loadEta.textContent = 'Auto-refreshing every 2s';
      }
      return;
    }

    els.loadingCard.classList.add('hidden');
    if (data && !data.connected) {
      els.offlineCard.classList.remove('hidden');
      els.starterGrid.classList.add('hidden');
    } else {
      els.offlineCard.classList.add('hidden');
      els.starterGrid.classList.remove('hidden');
    }
  }

  let configPollTimer = null;

  async function refreshConfig() {
    if (configPollTimer) {
      clearTimeout(configPollTimer);
      configPollTimer = null;
    }
    try {
      const res = await fetch('/api/config', { headers: buildAuthHeaders() });
      const data = await res.json();
      updateOnboardingCards(data);
      const binfo = data.backend_info;
      const computeTag = binfo ? (binfo.compute_mode === 'cpu' ? '100% CPU' : 'GPU') : 'API';

      if (data.connected) {
        els.connDot.className = 'status-dot online';
        const label = data.default_model || settings.model;
        els.connText.textContent = label;
        els.connPill.title = `${label} · ${computeTag}${data.latency_ms != null ? ' · ' + data.latency_ms + ' ms' : ''}`;
        els.emptyModelLine.textContent = `Connected to ${label} (${computeTag}) · live tok/s, cold start / prefix cache, and zero-key local web search.`;
        els.rtServer.textContent = `${computeTag} · ${data.latency_ms != null ? data.latency_ms + ' ms' : 'Online'}`;
        const slots = data.total_slots || 1;
        const ramUsed = binfo && binfo.loaded_gb ? ` · ${binfo.loaded_gb.toFixed(1)} GB RAM` : '';
        els.rtSlots.textContent = `${label} · ${slots} slot${slots > 1 ? 's' : ''}${ramUsed}`;
        if (!localStorage.getItem(STORAGE_SETTINGS) && data.default_model) {
          settings.model = data.default_model;
          if (data.ctx_size) settings.ctxSize = data.ctx_size;
        }
        const ctxK = Math.round((data.ctx_size || settings.ctxSize || 32768) / 1024);
        els.rtCtx.textContent = `${ctxK}k tokens`;
      } else if (data.loading) {
        els.connDot.className = 'status-dot loading';
        const pctTag = binfo && typeof binfo.percent === 'number' ? ` ${binfo.percent}%` : '';
        els.connText.textContent = `Loading${pctTag}...`;
        els.connPill.title = 'Loading model into RAM...';
        const mName = data.default_model || settings.model || 'model';
        els.emptyModelLine.textContent = `${mName} is loading once into RAM (${computeTag}). Auto-refreshing.`;
        els.rtServer.textContent = `Loading${pctTag}`;
        els.rtSlots.textContent = binfo && binfo.eta_sec != null ? formatEta(binfo.eta_sec) : 'Waiting for llama-server';
        configPollTimer = setTimeout(refreshConfig, 2000);
      } else {
        els.connDot.className = 'status-dot offline';
        els.connText.textContent = 'Server offline';
        els.connPill.title = 'Open connection settings';
        els.emptyModelLine.textContent = 'No LLM server detected. Follow the quick setup below or connect an existing endpoint.';
        els.rtServer.textContent = 'Offline';
        els.rtSlots.textContent = 'Follow quick setup below';
        configPollTimer = setTimeout(refreshConfig, 4000);
      }
      if (Array.isArray(data.search_providers) && data.search_providers.length) {
        els.cfgProviders.textContent = data.search_providers.slice(0, 5).join(', ') + '...';
        els.rtSearch.textContent = `${data.search_providers.length} sources · 0 keys`;
        els.rtSearchSub.textContent = data.search_providers.slice(0, 3).join(', ') + '...';
      }
    } catch {
      els.connDot.className = 'status-dot offline';
      els.connText.textContent = 'Backend unreachable';
      updateOnboardingCards({ connected: false, loading: false });
      configPollTimer = setTimeout(refreshConfig, 4000);
    }
  }

  async function sendMessage(rawText, forceSearch = null) {
    const text = (rawText || '').trim();
    if (!text || isGenerating) return;

    hideError();
    const useSearch = forceSearch !== null ? forceSearch : webSearchEnabled;
    if (forceSearch !== null) setWebSearch(forceSearch);

    let thread = getActiveThread();
    if (!thread) {
      thread = createThread(text.slice(0, 52));
    } else if (!thread.messages.length) {
      thread.title = text.slice(0, 52);
    }

    const userMsg = {
      id: 'm_u_' + Date.now().toString(36),
      role: 'user',
      content: text,
      usedSearch: useSearch,
    };
    const assistantMsg = {
      id: 'm_a_' + Date.now().toString(36),
      role: 'assistant',
      model: settings.model,
      content: '',
      reasoning: '',
      streaming: true,
      searching: useSearch,
      searchAttempted: false,
      searchResults: [],
      searchProviders: [],
      searchElapsedMs: 0,
      searchContext: '',
      stats: null,
    };

    thread.messages.push(userMsg, assistantMsg);
    saveThreads();
    renderAll();
    scrollToBottom();

    await runGeneration(thread, assistantMsg, text, useSearch);
  }

  async function regenerateLast() {
    const thread = getActiveThread();
    if (!thread || isGenerating || thread.messages.length < 2) return;
    const last = thread.messages[thread.messages.length - 1];
    if (last.role !== 'assistant') return;
    const prevUser = thread.messages[thread.messages.length - 2];
    if (!prevUser || prevUser.role !== 'user') return;

    hideError();
    const useSearch = !!prevUser.usedSearch || webSearchEnabled;
    last.content = '';
    last.reasoning = '';
    last.streaming = true;
    last.stopped = false;
    last.searching = useSearch;
    last.searchAttempted = false;
    last.searchResults = [];
    last.searchContext = '';
    last.stats = null;
    saveThreads();
    renderAll();
    scrollToBottom();

    await runGeneration(thread, last, prevUser.content, useSearch);
  }

  function setGeneratingUI(active) {
    isGenerating = active;
    els.btnSend.classList.toggle('hidden', active);
    els.btnStop.classList.toggle('hidden', !active);
    els.promptInput.disabled = active;
  }

  function stopGeneration() {
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
  }

  function updateActiveAssistantDOM(assistantMsg) {
    const existing = els.messages.querySelector(`[data-msg-id="${assistantMsg.id}"]`);
    const thread = getActiveThread();
    const total = thread ? thread.messages.length : 1;
    const idx = thread ? thread.messages.indexOf(assistantMsg) : total - 1;
    const fresh = renderMessageNode(assistantMsg, idx, total);
    if (existing) {
      // Preserve open state of <details> if user manually toggled it during stream
      const prevDetails = existing.querySelector('details.think-details');
      const nextDetails = fresh.querySelector('details.think-details');
      if (prevDetails && nextDetails && prevDetails.dataset.userToggled === '1') {
        nextDetails.open = prevDetails.open;
        nextDetails.dataset.userToggled = '1';
      }
      if (nextDetails) {
        nextDetails.addEventListener('toggle', () => {
          nextDetails.dataset.userToggled = '1';
        });
      }
      existing.replaceWith(fresh);
    } else {
      els.messages.appendChild(fresh);
    }
    scrollToBottom();
  }

  async function runGeneration(thread, assistantMsg, userQuery, useSearch) {
    setGeneratingUI(true);
    const controller = new AbortController();
    activeAbort = controller;

    try {
      const historyBefore = thread.messages.slice(0, thread.messages.indexOf(assistantMsg));

      // Step 1: Local Web Search / Contextual Site Crawl if toggled ON
      if (useSearch) {
        setHud('searching', 'Web Search', 'searching...');
        const recentHistory = historyBefore
          .filter((m) => (m.role === 'user' || m.role === 'assistant') && m.content)
          .slice(-7, -1)
          .map((m) => ({ role: m.role, content: String(m.content).slice(0, 320) }));
        const activeUrls = [];
        for (let hi = historyBefore.length - 1; hi >= 0 && activeUrls.length < 4; hi--) {
          const sr = historyBefore[hi].searchResults;
          if (!Array.isArray(sr)) continue;
          for (const hit of sr) {
            if (hit && hit.url && (hit.source === 'Direct URL' || hit.source === 'Site Crawl') && !activeUrls.includes(hit.url)) {
              activeUrls.push(hit.url);
              if (activeUrls.length >= 4) break;
            }
          }
        }
        try {
          const sRes = await fetch('/api/search', {
            method: 'POST',
            signal: controller.signal,
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              query: userQuery,
              max_results: 6,
              fetch_pages: settings.fetchPages !== false,
              history: recentHistory,
              active_urls: activeUrls,
              searxng_url: settings.searxngUrl || undefined,
            }),
          });
          const sData = await sRes.json();
          assistantMsg.searching = false;
          assistantMsg.searchAttempted = true;
          assistantMsg.searchResults = Array.isArray(sData.results) ? sData.results : [];
          assistantMsg.searchProviders = Array.isArray(sData.providers) ? sData.providers : [];
          assistantMsg.searchElapsedMs = sData.elapsed_ms || 0;
          assistantMsg.searchQuery = sData.query || '';
          assistantMsg.searchContext = sData.context || '';
        } catch (err) {
          if (err.name === 'AbortError') throw err;
          assistantMsg.searching = false;
          assistantMsg.searchAttempted = true;
          showError('Local web search unavailable', String(err.message || err));
        }
        updateActiveAssistantDOM(assistantMsg);
      }

      // Step 2: Build clean OpenAI messages array
      const payloadMessages = [];
      if (settings.systemPrompt && settings.systemPrompt.trim()) {
        payloadMessages.push({ role: 'system', content: settings.systemPrompt.trim() });
      }
      historyBefore.forEach((m, i) => {
        if (m.role !== 'user' && m.role !== 'assistant') return;
        let msgContent = m.content || '';
        const isCurrentUser = i === historyBefore.length - 1 && m.role === 'user';
        if (isCurrentUser && assistantMsg.searchContext) {
          msgContent = `${assistantMsg.searchContext}\n\n---\nUser Question: ${msgContent}`;
        }
        payloadMessages.push({ role: m.role, content: msgContent });
      });

      const body = {
        model: settings.model || 'qwen4-35b-a3b',
        messages: payloadMessages,
        stream: true,
        stream_options: { include_usage: true },
        temperature: Number(settings.temperature) || 0.6,
        max_tokens: Number(settings.maxTokens) || 4096,
      };
      const effort = els.reasoningEffort.value;
      if (effort === 'off' || effort === 'none') {
        body.reasoning_effort = 'off';
        body.chat_template_kwargs = { enable_thinking: false };
      } else {
        body.reasoning_effort = effort;
      }

      const estPromptToks = payloadMessages.reduce((acc, m) => acc + estimateTokens(m.content), 0);
      assistantMsg.promptEstTokens = estPromptToks;
      assistantMsg.isColdTurn = historyBefore.length <= 1;
      assistantMsg.promptWaitSec = 0;
      assistantMsg.waitingModelLoad = false;

      const reqStart = performance.now();
      let firstTokenAt = null;
      const waitTimer = setInterval(() => {
        if (firstTokenAt !== null || !isGenerating) return;
        const sec = (performance.now() - reqStart) / 1000;
        assistantMsg.promptWaitSec = sec;
        const banner = els.messages.querySelector(`[data-msg-id="${assistantMsg.id}"] [data-role="phase-banner"] span:last-child`);
        if (assistantMsg.waitingModelLoad) {
          setHud('streaming', `${sec.toFixed(0)}s`, 'loading model...');
          if (banner) banner.textContent = `Loading model weights on server · ${sec.toFixed(0)}s (auto-starting)`;
          return;
        }
        const label = assistantMsg.isColdTurn ? 'cold start' : 'prompt eval';
        setHud('streaming', `${sec.toFixed(1)}s`, `${label} (~${estPromptToks} tok)`);
        if (banner) {
          const modeLabel = assistantMsg.isColdTurn ? 'Cold start · prompt eval' : 'Prefix cache / prompt eval';
          banner.textContent = `${modeLabel} (~${estPromptToks} tok) · ${sec.toFixed(1)}s`;
        }
      }, 100);

      setHud('streaming', '0.0s', assistantMsg.isColdTurn ? `cold start (~${estPromptToks} tok)` : `prompt eval (~${estPromptToks} tok)`);
      updateActiveAssistantDOM(assistantMsg);

      let resp;
      try {
        // Automatically wait & retry cleanly if llama-server is still loading model weights (HTTP 503)
        for (let attempt = 0; attempt < 90; attempt++) {
          resp = await fetch(getCompletionsEndpoint(), {
            method: 'POST',
            signal: controller.signal,
            headers: buildAuthHeaders({ 'Content-Type': 'application/json', 'Accept': 'text/event-stream' }),
            body: JSON.stringify(body),
          });
          if (resp.status === 503) {
            let txt503 = '';
            try { txt503 = await resp.text(); } catch {}
            if (txt503.toLowerCase().includes('loading')) {
              assistantMsg.waitingModelLoad = true;
              await new Promise((r, rej) => {
                const onAbort = () => {
                  clearTimeout(tid);
                  rej(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
                };
                const tid = setTimeout(() => {
                  controller.signal.removeEventListener('abort', onAbort);
                  r();
                }, 2000);
                controller.signal.addEventListener('abort', onAbort, { once: true });
              });
              continue;
            }
          }
          assistantMsg.waitingModelLoad = false;
          break;
        }
      } finally {
        assistantMsg.waitingModelLoad = false;
        if (!resp || !resp.ok) clearInterval(waitTimer);
      }

      if (!resp.ok) {
        let errTxt = `HTTP ${resp.status}`;
        try {
          const j = await resp.json();
          errTxt = j?.error?.message || j?.error || errTxt;
        } catch {
          try {
            const raw = await resp.text();
            if (raw) errTxt = raw.slice(0, 220);
          } catch {}
        }
        throw new Error(errTxt);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let thinkStartAt = null;
      let thinkEndAt = null;
      let chunkTokens = 0;
      let serverTimings = null;
      let usageTokens = null;
      let usagePromptTokens = null;
      let lastPaint = 0;

      let gotDone = false;
      try {
        while (!gotDone) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const lines = buffer.split('\n');
          buffer = lines.pop() || '';

          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line.startsWith('data:')) continue;
            const payloadStr = line.slice(5).trim();
            if (!payloadStr) continue;
            if (payloadStr === '[DONE]') {
              gotDone = true;
              break;
            }

            let parsed;
            try {
              parsed = JSON.parse(payloadStr);
            } catch {
              continue;
            }

            if (parsed.timings) serverTimings = parsed.timings;
            if (parsed.usage) {
              if (parsed.usage.completion_tokens) usageTokens = parsed.usage.completion_tokens;
              if (parsed.usage.prompt_tokens) usagePromptTokens = parsed.usage.prompt_tokens;
            }

            const choice = parsed.choices && parsed.choices[0];
            const delta = choice && choice.delta;
            if (!delta) continue;

            const rChunk = delta.reasoning_content || delta.reasoning || '';
            const cChunk = delta.content || '';
            if (rChunk || cChunk) {
              const now = performance.now();
              if (firstTokenAt === null) {
                firstTokenAt = now;
                clearInterval(waitTimer);
              }
              if (rChunk) {
                if (thinkStartAt === null) thinkStartAt = now;
                assistantMsg.reasoning += rChunk;
                chunkTokens += Math.max(1, Math.round(rChunk.length / 4));
              }
              if (cChunk) {
                if (thinkStartAt !== null && thinkEndAt === null) {
                  thinkEndAt = now;
                  assistantMsg.thinkSec = (thinkEndAt - thinkStartAt) / 1000;
                }
                assistantMsg.content += cChunk;
                chunkTokens += Math.max(1, Math.round(cChunk.length / 4));
              }

              const genSec = Math.max(0.05, (now - firstTokenAt) / 1000);
              const liveTps = chunkTokens / genSec;
              const ttftSec = (firstTokenAt - reqStart) / 1000;
              assistantMsg.stats = {
                toksPerSec: liveTps,
                ttftSec,
                tokens: chunkTokens,
              };

              if (now - lastPaint > 45) {
                lastPaint = now;
                setHud('streaming', `${liveTps.toFixed(1)} tok/s`, `TTFT ${ttftSec.toFixed(2)}s · ${chunkTokens} tok`);
                updateSidebarTelemetry(assistantMsg.stats);
                updateActiveAssistantDOM(assistantMsg);
              }
            }
          }
        }
      } finally {
        clearInterval(waitTimer);
      }

      const endNow = performance.now();
      if (thinkStartAt !== null && thinkEndAt === null) {
        assistantMsg.thinkSec = (endNow - thinkStartAt) / 1000;
      }
      const totalSec = (endNow - reqStart) / 1000;
      const totalGenSec = firstTokenAt ? Math.max(0.05, (endNow - firstTokenAt) / 1000) : 0.1;
      const finalTokens =
        (serverTimings && serverTimings.predicted_n) ||
        usageTokens ||
        Math.max(chunkTokens, estimateTokens(assistantMsg.content) + estimateTokens(assistantMsg.reasoning));
      const finalTps =
        (serverTimings && serverTimings.predicted_per_second) ||
        (finalTokens / totalGenSec);
      const ttftSec = firstTokenAt ? (firstTokenAt - reqStart) / 1000 : totalSec;
      const promptTps = serverTimings && serverTimings.prompt_per_second ? serverTimings.prompt_per_second : null;
      const promptTokens = (serverTimings && serverTimings.prompt_n) || usagePromptTokens || estPromptToks;
      const cacheN = serverTimings && typeof serverTimings.cache_n === 'number' ? serverTimings.cache_n : (assistantMsg.isColdTurn ? 0 : null);

      assistantMsg.stats = {
        toksPerSec: finalTps,
        ttftSec,
        totalSec,
        promptToksPerSec: promptTps,
        promptTokens,
        cacheN,
        tokens: finalTokens,
      };
      const cacheTag =
        typeof cacheN === 'number'
          ? (cacheN > 0 ? `Warm ${ttftSec.toFixed(2)}s` : `Cold ${ttftSec.toFixed(2)}s`)
          : `TTFT ${ttftSec.toFixed(2)}s`;
      setHud('', `${finalTps.toFixed(1)} tok/s`, `${cacheTag} · ${finalTokens} tok`);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        assistantMsg.stopped = true;
        assistantMsg.searching = false;
        setHud('', assistantMsg.stats ? `${assistantMsg.stats.toksPerSec.toFixed(1)} tok/s` : '0.0 tok/s', 'stopped');
      } else {
        assistantMsg.searching = false;
        const msg = err && err.message ? err.message : String(err);
        showError('Generation failed', msg);
        if (!assistantMsg.content) {
          assistantMsg.content = `> Error: ${msg}`;
        }
        setHud('', '0.0 tok/s', 'error');
      }
    } finally {
      assistantMsg.streaming = false;
      assistantMsg.searching = false;
      activeAbort = null;
      setGeneratingUI(false);
      saveThreads();
      renderAll();
      scrollToBottom();
      els.promptInput.focus();
    }
  }

  // Export active conversation to Markdown
  function exportMarkdown() {
    const thread = getActiveThread();
    if (!thread || !thread.messages.length) return;
    const lines = [`# ${thread.title || 'qwen4-cpu Conversation'}`, ''];
    for (const m of thread.messages) {
      lines.push(m.role === 'user' ? '## User' : `## Assistant (${m.model || settings.model})`);
      lines.push('');
      if (m.searchResults && m.searchResults.length) {
        lines.push('Sources:');
        for (const s of m.searchResults) lines.push(`- [${s.index}] ${s.title} (${s.url})`);
        lines.push('');
      }
      const { content } = splitInlineThink(m.content, m.reasoning);
      lines.push(content);
      lines.push('');
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `qwen4-chat-${thread.id}.md`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // Settings Modal Controls
  function openSettings() {
    els.cfgBaseUrl.value = settings.baseUrl || '/v1';
    els.cfgApiKey.value = settings.apiKey || '';
    els.cfgModel.value = settings.model || 'qwen4-35b-a3b';
    els.cfgTemp.value = settings.temperature;
    els.cfgMaxTokens.value = settings.maxTokens;
    els.cfgCtxSize.value = settings.ctxSize;
    els.cfgSystemPrompt.value = settings.systemPrompt;
    els.cfgSearxng.value = settings.searxngUrl || '';
    els.cfgFetchPages.checked = settings.fetchPages !== false;
    els.cfgTestStatus.textContent = '';
    els.cfgTestStatus.className = 'test-status mono';
    els.settingsModal.classList.remove('hidden');
  }

  function closeSettings() {
    els.settingsModal.classList.add('hidden');
  }

  function openMobileSidebar() {
    els.appShell.classList.add('sidebar-open');
  }
  function closeMobileSidebar() {
    els.appShell.classList.remove('sidebar-open');
  }

  // Event Listeners
  els.btnOpenSidebar.addEventListener('click', openMobileSidebar);
  els.btnCloseSidebar.addEventListener('click', closeMobileSidebar);
  els.sidebarScrim.addEventListener('click', closeMobileSidebar);
  els.btnDismissError.addEventListener('click', hideError);

  els.btnNewChat.addEventListener('click', () => {
    if (isGenerating) stopGeneration();
    activeThreadId = null;
    hideError();
    closeMobileSidebar();
    setHud('', '0.0 tok/s', 'ready');
    renderAll();
    els.promptInput.focus();
  });

  els.btnWebSearch.addEventListener('click', () => setWebSearch(!webSearchEnabled));
  els.btnStop.addEventListener('click', stopGeneration);
  els.btnExport.addEventListener('click', exportMarkdown);
  els.btnGuide.addEventListener('click', () => els.guideModal.classList.remove('hidden'));
  els.btnCloseGuide.addEventListener('click', () => els.guideModal.classList.add('hidden'));
  els.btnGuideDone.addEventListener('click', () => els.guideModal.classList.add('hidden'));
  els.guideModal.addEventListener('click', (e) => {
    if (e.target === els.guideModal) els.guideModal.classList.add('hidden');
  });

  // Copy buttons inside onboarding commands
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-copy-target]');
    if (!btn) return;
    const target = $(btn.dataset.copyTarget);
    if (target) copyToClipboard(target.textContent || '', btn);
  });

  // Inline quick-connect from offline onboarding card
  els.btnQuickConnect.addEventListener('click', () => {
    const url = els.quickBackendUrl.value.trim();
    const key = els.quickApiKey.value.trim();
    if (url) settings.baseUrl = url;
    if (key) settings.apiKey = key;
    saveSettings();
    refreshConfig();
  });

  els.btnSettings.addEventListener('click', openSettings);
  els.connPill.addEventListener('click', openSettings);
  els.btnCloseSettings.addEventListener('click', closeSettings);
  els.settingsModal.addEventListener('click', (e) => {
    if (e.target === els.settingsModal) closeSettings();
  });

  els.btnTestConn.addEventListener('click', async () => {
    els.cfgTestStatus.textContent = 'Testing...';
    els.cfgTestStatus.className = 'test-status mono';
    const hdrs = {};
    if (els.cfgApiKey.value.trim()) hdrs['Authorization'] = `Bearer ${els.cfgApiKey.value.trim()}`;
    if (els.cfgBaseUrl.value.trim() && els.cfgBaseUrl.value.trim() !== '/v1') {
      hdrs['X-Backend-Url'] = els.cfgBaseUrl.value.trim();
    }
    try {
      const res = await fetch('/api/health', { headers: hdrs });
      const data = await res.json();
      if (data.ok) {
        els.cfgTestStatus.textContent = `Connected (${data.latency_ms} ms)`;
        els.cfgTestStatus.className = 'test-status mono ok';
      } else {
        els.cfgTestStatus.textContent = `Failed HTTP ${data.status || 'network'}`;
        els.cfgTestStatus.className = 'test-status mono err';
      }
    } catch (err) {
      els.cfgTestStatus.textContent = `Error: ${err.message}`;
      els.cfgTestStatus.className = 'test-status mono err';
    }
  });

  els.settingsForm.addEventListener('submit', (e) => {
    e.preventDefault();
    settings = {
      baseUrl: els.cfgBaseUrl.value.trim() || '/v1',
      apiKey: els.cfgApiKey.value.trim(),
      model: els.cfgModel.value.trim() || 'qwen4-35b-a3b',
      temperature: Number(els.cfgTemp.value) || 0.6,
      maxTokens: Number(els.cfgMaxTokens.value) || 4096,
      ctxSize: Number(els.cfgCtxSize.value) || 32768,
      systemPrompt: els.cfgSystemPrompt.value,
      searxngUrl: els.cfgSearxng.value.trim(),
      fetchPages: els.cfgFetchPages.checked,
    };
    saveSettings();
    closeSettings();
    updateContextGauge();
    refreshConfig();
  });

  els.starterGrid.addEventListener('click', (e) => {
    const card = e.target.closest('.starter-card');
    if (!card) return;
    const prompt = card.dataset.prompt || '';
    const needSearch = card.dataset.search === '1';
    sendMessage(prompt, needSearch);
  });

  els.promptInput.addEventListener('input', () => {
    els.promptInput.style.height = 'auto';
    els.promptInput.style.height = Math.min(190, els.promptInput.scrollHeight) + 'px';
    const toks = estimateTokens(els.promptInput.value);
    els.draftTokenHint.textContent = `${toks} tok`;
  });

  els.promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      els.composerForm.requestSubmit();
    }
  });

  els.composerForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const val = els.promptInput.value;
    if (!val.trim() || isGenerating) return;
    els.promptInput.value = '';
    els.promptInput.style.height = 'auto';
    els.draftTokenHint.textContent = '0 tok';
    sendMessage(val);
  });

  // Global keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      els.btnNewChat.click();
    } else if (e.altKey && e.key.toLowerCase() === 'w') {
      e.preventDefault();
      setWebSearch(!webSearchEnabled);
    } else if (e.key === 'Escape') {
      if (!els.settingsModal.classList.contains('hidden')) closeSettings();
      if (!els.guideModal.classList.contains('hidden')) els.guideModal.classList.add('hidden');
    }
  });

  // Init
  renderAll();
  refreshConfig();
})();
