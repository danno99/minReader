(function() {
  if (window.__minReaderInit) return;
  window.__minReaderInit = true;

  const state = {
    timings: [],
    activeChapterIdx: null,
    activeWordId: null,
    activeWordEl: null,
    playingChapterIdx: 0,
    rafId: null,
    lastScrollTime: 0,
    scrollCheckTimer: null,
    focusPeekTimer: null,
    pendingMetaHandler: null,
    lastReportedChapter: null,
    sections: null,
    requestedChapters: new Set(),
    suppressObserverUntil: 0,
  };

  function getAudio() {
    return document.getElementById('reader-audio');
  }

  function setHighlight(chapterIdx, wordId, shouldScroll) {
    if (chapterIdx === state.activeChapterIdx && wordId === state.activeWordId) return;
    if (state.activeWordEl) {
      state.activeWordEl.classList.remove('active-word');
      state.activeWordEl = null;
    }
    state.activeChapterIdx = chapterIdx;
    state.activeWordId = wordId;
    if (chapterIdx !== null && wordId !== null) {
      const el = document.getElementById('w' + chapterIdx + '-' + wordId);
      if (el) {
        state.activeWordEl = el;
        el.classList.add('active-word');
        if (shouldScroll) {
          const rect = el.getBoundingClientRect();
          const vh = window.innerHeight || document.documentElement.clientHeight;
          const topMargin = 110;
          const bottomMargin = 150;
          const now = performance.now();
          if ((rect.top < topMargin || rect.bottom > vh - bottomMargin) && (now - state.lastScrollTime > 250)) {
            state.lastScrollTime = now;
            el.scrollIntoView({ block: 'center', behavior: 'smooth' });
          }
        }
      }
    }
  }

  function findWordAtTime(t) {
    const timings = state.timings;
    const n = timings ? timings.length : 0;
    if (!n) return null;
    if (t <= timings[0].start_sec) return timings[0].word_id;
    if (t >= timings[n - 1].start_sec) return timings[n - 1].word_id;
    let lo = 0;
    let hi = n - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const item = timings[mid];
      if (t < item.start_sec) {
        hi = mid - 1;
      } else if (t >= item.end_sec) {
        lo = mid + 1;
      } else {
        return item.word_id;
      }
    }
    return timings[Math.max(0, Math.min(n - 1, lo))].word_id;
  }

  function startSyncLoop() {
    if (state.rafId !== null) return;
    function tick() {
      const audio = getAudio();
      if (!audio || audio.paused || audio.ended) {
        state.rafId = null;
        return;
      }
      if (state.timings.length > 0) {
        const wid = findWordAtTime(audio.currentTime);
        if (wid !== null) {
          setHighlight(state.playingChapterIdx, wid, true);
        }
      }
      state.rafId = requestAnimationFrame(tick);
    }
    state.rafId = requestAnimationFrame(tick);
  }

  function stopSyncLoop() {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  window.minReader = {
    loadAndPlay(url, timings, startSec, chapterIdx, wordId, autoPlay, playbackRate) {
      const audio = getAudio();
      if (!audio) return;
      state.timings = timings || [];
      state.playingChapterIdx = chapterIdx;
      setHighlight(chapterIdx, wordId, true);

      const rate = Math.max(0.5, Math.min(3.0, Number(playbackRate) || 1.0));
      const startPlayback = () => {
        try {
          audio.preservesPitch = true;
          audio.playbackRate = rate;
          audio.currentTime = Math.max(0, startSec || 0);
        } catch (e) {}
        if (autoPlay) {
          audio.play().catch(() => {});
        }
      };

      if (state.pendingMetaHandler) {
        audio.removeEventListener('loadedmetadata', state.pendingMetaHandler);
        state.pendingMetaHandler = null;
      }
      if (audio.dataset.srcUrl === url && audio.readyState >= 1) {
        startPlayback();
      } else {
        audio.dataset.srcUrl = url;
        audio.src = url;
        audio.load();
        const onMeta = () => {
          audio.removeEventListener('loadedmetadata', onMeta);
          if (state.pendingMetaHandler === onMeta) state.pendingMetaHandler = null;
          startPlayback();
        };
        state.pendingMetaHandler = onMeta;
        audio.addEventListener('loadedmetadata', onMeta);
      }
    },

    setPlaybackRate(playbackRate) {
      const audio = getAudio();
      if (!audio) return;
      const rate = Math.max(0.5, Math.min(3.0, Number(playbackRate) || 1.0));
      try {
        audio.preservesPitch = true;
        audio.playbackRate = rate;
      } catch (e) {}
    },

    seekWithinCurrent(startSec, chapterIdx, wordId, autoPlay) {
      const audio = getAudio();
      if (!audio) return;
      state.playingChapterIdx = chapterIdx;
      setHighlight(chapterIdx, wordId, true);
      try {
        audio.currentTime = Math.max(0, startSec || 0);
      } catch (e) {}
      if (autoPlay && audio.paused) {
        audio.play().catch(() => {});
      }
    },

    play() {
      const audio = getAudio();
      if (audio && audio.src) {
        audio.play().catch(() => {});
      }
    },

    pause() {
      const audio = getAudio();
      if (audio) audio.pause();
    },

    stop() {
      stopSyncLoop();
      const audio = getAudio();
      if (audio) {
        audio.pause();
        audio.removeAttribute('src');
        audio.dataset.srcUrl = '';
      }
      state.timings = [];
      setHighlight(null, null, false);
    },

    highlightOnly(chapterIdx, wordId) {
      state.playingChapterIdx = chapterIdx;
      setHighlight(chapterIdx, wordId, true);
    },

    jumpToWord(chapterIdx, wordId) {
      state.suppressObserverUntil = performance.now() + 700;
      state.requestedChapters.clear();
      state.playingChapterIdx = chapterIdx;
      const apply = () => {
        const el = document.getElementById('w' + chapterIdx + '-' + wordId);
        if (el) {
          setHighlight(chapterIdx, wordId, false);
          el.scrollIntoView({ block: 'center', behavior: 'auto' });
        } else {
          const sec = document.getElementById('chapter-' + chapterIdx);
          if (sec) sec.scrollIntoView({ block: 'start', behavior: 'auto' });
        }
      };
      requestAnimationFrame(() => requestAnimationFrame(apply));
    },

    getActivePosition() {
      return { chapter_idx: state.activeChapterIdx, word_id: state.activeWordId };
    },

    scrollToChapter(chapterIdx, instant) {
      const el = document.getElementById('chapter-' + chapterIdx);
      if (el) {
        if (instant) {
          state.suppressObserverUntil = performance.now() + 500;
          state.requestedChapters.clear();
        }
        el.scrollIntoView({ block: 'start', behavior: instant ? 'auto' : 'smooth' });
      }
    },

    updateSectionHtml(chapterIdx, innerHtml) {
      const el = document.getElementById('chapter-' + chapterIdx);
      if (el) {
        el.innerHTML = innerHtml;
        el.dataset.parsed = '1';
        enhanceContent(el);
      }
      state.requestedChapters.delete(chapterIdx);
    },

    checkVisibleUnparsed() {
      if (performance.now() < state.suppressObserverUntil) return;
      if (!state.sections || !state.sections.length) return;
      if (!state.sections[0].isConnected) {
        state.sections = document.querySelectorAll('.reader-section');
        if (!state.sections.length) return;
      }
      const sections = state.sections;
      const n = sections.length;
      if (!n) return;

      const vh = window.innerHeight || document.documentElement.clientHeight;
      const margin = 900;
      const anchorY = vh * 0.30;
      const center = vh / 2;

      // Binary search for the first section whose bottom >= anchorY (O(log N) layout reads).
      let lo = 0;
      let hi = n - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (sections[mid].getBoundingClientRect().bottom < anchorY) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }

      const activeSec = sections[lo];
      const activeIdx = parseInt(activeSec.dataset.chapter, 10);

      // Scan only the small local window around `lo` within ±margin of the viewport for unparsed pages.
      let bestUnparsedIdx = null;
      let bestUnparsedDist = Infinity;
      const consider = (sec, rect) => {
        if (sec.dataset.parsed !== '0') return;
        const idx = parseInt(sec.dataset.chapter, 10);
        if (!Number.isNaN(idx) && !state.requestedChapters.has(idx)) {
          const dist = Math.abs((rect.top + rect.bottom) / 2 - center);
          if (dist < bestUnparsedDist) {
            bestUnparsedDist = dist;
            bestUnparsedIdx = idx;
          }
        }
      };

      for (let i = lo; i >= 0; i--) {
        const rect = sections[i].getBoundingClientRect();
        if (rect.bottom < -margin) break;
        if (rect.top <= vh + margin) consider(sections[i], rect);
      }
      for (let i = lo + 1; i < n; i++) {
        const rect = sections[i].getBoundingClientRect();
        if (rect.top > vh + margin) break;
        if (rect.bottom >= -margin) consider(sections[i], rect);
      }

      if (!Number.isNaN(activeIdx) && activeIdx !== state.lastReportedChapter && typeof emitEvent === 'function') {
        state.lastReportedChapter = activeIdx;
        emitEvent('chapter-active', { chapter_idx: activeIdx });
      }
      if (bestUnparsedIdx !== null && typeof emitEvent === 'function') {
        state.requestedChapters.add(bestUnparsedIdx);
        emitEvent('chapter-visible', { chapter_idx: bestUnparsedIdx });
      }
    },

    scrollSidebarToActive(delayMs) {
      const run = () => {
        const container = document.querySelector('.sidebar-scroll');
        if (!container) return;
        const active = container.querySelector('.active-chapter');
        if (!active) return;
        const cRect = container.getBoundingClientRect();
        const aRect = active.getBoundingClientRect();
        if (aRect.top < cRect.top + 16 || aRect.bottom > cRect.bottom - 16) {
          active.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        }
      };
      if (delayMs > 0) setTimeout(run, delayMs);
      else run();
    },

    initScrollObserver() {
      state.requestedChapters.clear();
      state.lastReportedChapter = null;
      state.sections = document.querySelectorAll('.reader-section');
      attachContentObservers();
    },

    clearScrollObserver() {
      state.sections = null;
      state.requestedChapters.clear();
      state.lastReportedChapter = null;
    },

    applyTheme(theme) {
      document.documentElement.setAttribute('data-theme', theme);
      attachContentObservers();
    },

    applyTypography(fontCss, fontSizePx, maxWidth, lineHeight, textAlign, paraStyle, twoColumn) {
      const root = document.documentElement.style;
      root.setProperty('--reader-font-family', fontCss);
      root.setProperty('--reader-font-size', fontSizePx + 'px');
      if (maxWidth) root.setProperty('--reader-max-width', maxWidth);
      if (lineHeight) root.setProperty('--reader-line-height', String(lineHeight));
      if (textAlign) root.setProperty('--reader-text-align', textAlign);
      const canvas = document.querySelector('.reader-canvas');
      if (canvas) {
        canvas.classList.toggle('para-indented', paraStyle === 'indented');
        canvas.classList.toggle('two-column', Boolean(twoColumn));
      }
    },

    setFocusMode(enabled) {
      const on = Boolean(enabled);
      document.documentElement.setAttribute('data-focus', on ? '1' : '0');
      document.documentElement.classList.remove('focus-peek');
      if (state.focusPeekTimer) {
        clearTimeout(state.focusPeekTimer);
        state.focusPeekTimer = null;
      }
      return on;
    },

    toggleFocusMode() {
      const currentlyOn = document.documentElement.getAttribute('data-focus') === '1';
      return this.setFocusMode(!currentlyOn);
    },

    focusSearchInput() {
      focusInput('.book-search-input input');
    },

    focusPageJumpInput() {
      focusInput('.page-jump-input input');
    },

    copyLookupBody() {
      const el = document.querySelector('.lookup-body');
      if (!el) return;
      copyToClipboard((el.innerText || el.textContent || '').trim());
    },

    async loadLocalFonts(silentOnly) {
      if (typeof window.queryLocalFonts !== 'function') {
        return { supported: false, families: [] };
      }
      if (silentOnly) {
        try {
          if (!navigator.permissions || typeof navigator.permissions.query !== 'function') {
            return { supported: true, granted: false, families: [] };
          }
          const perm = await navigator.permissions.query({ name: 'local-fonts' });
          if (perm.state !== 'granted') {
            return { supported: true, granted: false, families: [] };
          }
        } catch (e) {
          return { supported: true, granted: false, families: [] };
        }
      }
      try {
        const fonts = await window.queryLocalFonts();
        const families = Array.from(new Set(fonts.map((f) => f.family).filter(Boolean))).sort();
        return { supported: true, granted: true, families };
      } catch (e) {
        return { supported: true, granted: false, error: String(e), families: [] };
      }
    }
  };

  function focusInput(selector) {
    setTimeout(() => {
      const inp = document.querySelector(selector);
      if (inp) {
        inp.focus();
        inp.select();
      }
    }, 80);
  }

  // Throttled + trailing scroll check: updates active page & unparsed lookahead even during fast scrolling.
  let lastScrollCheck = 0;
  window.addEventListener('scroll', function() {
    const now = performance.now();
    if (now - lastScrollCheck >= 150) {
      lastScrollCheck = now;
      window.minReader.checkVisibleUnparsed();
    }
    if (state.scrollCheckTimer) clearTimeout(state.scrollCheckTimer);
    state.scrollCheckTimer = setTimeout(function() {
      state.scrollCheckTimer = null;
      lastScrollCheck = performance.now();
      window.minReader.checkVisibleUnparsed();
    }, 150);
  }, { passive: true });

  const COPY_ICON_SVG = '<svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  const CHECK_ICON_SVG = '<svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';

  function copyToClipboard(text) {
    if (!text) return Promise.resolve(false);
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      return navigator.clipboard.writeText(text).then(() => true).catch(() => fallbackCopy(text));
    }
    return Promise.resolve(fallbackCopy(text));
  }

  function fallbackCopy(text) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0;';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      return ok;
    } catch (e) {
      return false;
    }
  }

  function attachCopyButton(el) {
    if (!el || el.dataset.copy === '1') return;
    el.dataset.copy = '1';
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'block-copy-btn';
    btn.title = 'Copy';
    btn.setAttribute('aria-label', 'Copy');
    btn.innerHTML = COPY_ICON_SVG;
    btn.addEventListener('click', function(ev) {
      ev.preventDefault();
      ev.stopPropagation();
      let txt = '';
      if (el.tagName === 'PRE') {
        const codeEl = el.querySelector('code');
        txt = (codeEl ? (codeEl.textContent || '') : (el.textContent || '')).replace(/^\n+|\n+$/g, '');
      } else {
        txt = (el.innerText || el.textContent || '').trim();
      }
      copyToClipboard(txt).then((ok) => {
        if (!ok) return;
        btn.classList.add('is-copied');
        btn.innerHTML = CHECK_ICON_SVG;
        setTimeout(() => {
          btn.classList.remove('is-copied');
          btn.innerHTML = COPY_ICON_SVG;
        }, 1400);
      });
    });
    el.appendChild(btn);
  }

  // Floating "Copy | Explain" pill for text selection.
  let explainBtn = null;
  let pendingLookup = null;

  function hideExplainBtn() {
    if (explainBtn) explainBtn.style.display = 'none';
    pendingLookup = null;
  }

  function ensureExplainBtn() {
    if (explainBtn) return explainBtn;
    explainBtn = document.createElement('div');
    explainBtn.className = 'selection-pill';
    explainBtn.style.display = 'none';
    explainBtn.addEventListener('mousedown', function(ev) {
      ev.preventDefault();
      ev.stopPropagation();
    });

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'selection-pill-btn';
    copyBtn.innerHTML = COPY_ICON_SVG + '<span>Copy</span>';
    copyBtn.addEventListener('click', function(ev) {
      ev.preventDefault();
      ev.stopPropagation();
      const txt = pendingLookup ? pendingLookup.text : '';
      copyToClipboard(txt);
      hideExplainBtn();
      try { window.getSelection().removeAllRanges(); } catch (e) {}
    });

    const expBtn = document.createElement('button');
    expBtn.type = 'button';
    expBtn.className = 'selection-pill-btn is-accent';
    expBtn.textContent = '✦ Explain';
    expBtn.addEventListener('click', function(ev) {
      ev.preventDefault();
      ev.stopPropagation();
      if (pendingLookup && typeof emitEvent === 'function') {
        emitEvent('lookup-request', pendingLookup);
      }
      hideExplainBtn();
      try { window.getSelection().removeAllRanges(); } catch (e) {}
    });

    explainBtn.appendChild(copyBtn);
    explainBtn.appendChild(expBtn);
    document.body.appendChild(explainBtn);
    return explainBtn;
  }

  function getBlockContext(node) {
    const el = (node && node.nodeType === 1) ? node : (node ? node.parentElement : null);
    if (!el) return '';
    const block = el.closest('p, li, blockquote, pre, h1, h2, h3, h4, figcaption, td, th, dt, dd');
    return block ? (block.innerText || block.textContent || '').trim() : '';
  }

  document.addEventListener('mouseup', function(e) {
    if (e.detail >= 2) return;
    if (explainBtn && explainBtn.contains(e.target)) return;
    setTimeout(function() {
      const sel = window.getSelection();
      const text = sel ? sel.toString().trim() : '';
      if (!text || sel.rangeCount === 0) {
        hideExplainBtn();
        return;
      }
      const range = sel.getRangeAt(0);
      const anchorEl = range.commonAncestorContainer.nodeType === 1
        ? range.commonAncestorContainer
        : range.commonAncestorContainer.parentElement;
      if (!anchorEl || !anchorEl.closest('.reader-canvas')) {
        hideExplainBtn();
        return;
      }
      const rect = range.getBoundingClientRect();
      if (!rect || (rect.width === 0 && rect.height === 0)) {
        hideExplainBtn();
        return;
      }
      pendingLookup = { text: text, context: getBlockContext(anchorEl) };
      const btn = ensureExplainBtn();
      btn.style.display = 'inline-flex';
      const pillW = btn.offsetWidth || 148;
      const left = Math.max(12, Math.min(window.innerWidth - pillW - 12, rect.left + rect.width / 2 - pillW / 2));
      const top = Math.max(60, rect.top - 38);
      btn.style.left = left + 'px';
      btn.style.top = top + 'px';
    }, 10);
  });

  let downPos = null;
  let wasDragSelect = false;
  let wordClickTimer = null;

  function cancelPendingWordClick() {
    if (wordClickTimer) {
      clearTimeout(wordClickTimer);
      wordClickTimer = null;
    }
  }

  document.addEventListener('mousedown', function(e) {
    if (explainBtn && !explainBtn.contains(e.target)) {
      hideExplainBtn();
    }
    if (e.detail >= 2) {
      cancelPendingWordClick();
    }
    downPos = { x: e.clientX, y: e.clientY };
    wasDragSelect = false;
  });

  document.addEventListener('mouseup', function(e) {
    if (downPos) {
      const dist = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
      if (dist > 4) {
        wasDragSelect = true;
        cancelPendingWordClick();
      }
      downPos = null;
    }
  }, true);

  window.addEventListener('scroll', hideExplainBtn, { passive: true });

  // Double-click any word -> instant dictionary/explanation lookup without moving cursor.
  document.addEventListener('dblclick', function(e) {
    const target = e.target.closest('.w');
    if (!target || !target.closest('.reader-canvas')) return;
    cancelPendingWordClick();
    hideExplainBtn();
    const sel = window.getSelection ? window.getSelection().toString().trim() : '';
    const word = sel || (target.textContent || '').trim();
    if (word && typeof emitEvent === 'function') {
      emitEvent('lookup-request', { text: word, context: getBlockContext(target) });
    }
  });

  // Delegate clicks on any .w span inside .reader-canvas:
  // - Single click (no drag, no selection, not double-click) -> jump & read
  // - Double-click -> instant word lookup without moving cursor
  // - Drag-select -> select text & show "✦ Explain" without moving cursor
  // - Alt+Click -> instant word lookup without moving cursor
  document.addEventListener('click', function(e) {
    const target = e.target.closest('.w');
    if (!target || !target.closest('.reader-canvas') || target.closest('a[href]')) return;
    if (e.detail >= 2 || wasDragSelect) {
      cancelPendingWordClick();
      return;
    }
    const selText = window.getSelection ? window.getSelection().toString().trim() : '';
    if (selText) {
      cancelPendingWordClick();
      return;
    }
    if (e.altKey) {
      cancelPendingWordClick();
      e.preventDefault();
      e.stopPropagation();
      const word = (target.textContent || '').trim();
      if (word && typeof emitEvent === 'function') {
        emitEvent('lookup-request', { text: word, context: getBlockContext(target) });
      }
      return;
    }
    const idStr = target.id || '';
    const dash = idStr.indexOf('-');
    const chIdx = (idStr.charAt(0) === 'w' && dash > 1) ? parseInt(idStr.slice(1, dash), 10) : NaN;
    const wordId = dash >= 0 ? parseInt(idStr.slice(dash + 1), 10) : NaN;
    if (!Number.isNaN(chIdx) && !Number.isNaN(wordId) && typeof emitEvent === 'function') {
      cancelPendingWordClick();
      wordClickTimer = setTimeout(function() {
        wordClickTimer = null;
        const activeSel = window.getSelection ? window.getSelection().toString().trim() : '';
        if (activeSel) return;
        emitEvent('word-click', { chapter_idx: chIdx, word_id: wordId });
      }, 300);
    }
  });

  // Offline, zero-dependency syntax highlighting + progressive KaTeX math rendering.
  const CODE_TOKEN_RE = new RegExp(
    [
      '(?<cmt>#[^\\n]*|\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/)',
      '(?<str>"""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\'|"(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\'|`(?:\\\\.|[^`\\\\])*`)',
      '(?<dec>@[A-Za-z_]\\w*)',
      '(?<num>\\b0[xX][0-9a-fA-F_]+\\b|\\b\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?\\b)',
      '(?<kw>\\b(?:def|class|return|import|from|as|if|elif|else|for|while|break|continue|pass|try|except|finally|raise|with|yield|lambda|async|await|and|or|not|in|is|None|True|False|self|const|let|var|function|new|this|typeof|instanceof|export|default|switch|case|null|undefined|true|false|fn|pub|struct|enum|impl|trait|match|mut|use|mod|crate|go|defer|chan|interface|package|type|int|float|str|bool|void|public|private|static|SELECT|FROM|WHERE|JOIN|INSERT|UPDATE|DELETE|CREATE|TABLE|GROUP|ORDER|BY|LIMIT)\\b)',
      '(?<fn>\\b[A-Za-z_]\\w*(?=\\s*\\())',
    ].join('|'),
    'g'
  );

  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  const PLAIN_LANGS = new Set(['text', 'txt', 'plain', 'plaintext', 'output', 'log']);
  const SHELL_PROMPT_LINE_RE = /^(\s*(?:>>>|\.\.\.|[A-Za-z]:\\[^>]*>|(?:~|\/)[^\s$]*\$|\$)\s+)(.*)$/;
  const LOOKS_LIKE_CODE_RE = /(?:^>>>\s|\b(?:def|class|import|from|function|const|let|var|return|SELECT|CREATE|struct|impl)\b|[{}();=<>]{2,}|[A-Za-z_]\w*\([^)]*\))/m;

  function highlightTokens(src) {
    let out = '';
    let last = 0;
    CODE_TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = CODE_TOKEN_RE.exec(src)) !== null) {
      if (m.index > last) out += escapeHtml(src.slice(last, m.index));
      const g = m.groups;
      let cls = 'hl-kw';
      if (g.cmt) cls = 'hl-cmt';
      else if (g.str) cls = 'hl-str';
      else if (g.dec) cls = 'hl-dec';
      else if (g.num) cls = 'hl-num';
      else if (g.fn) cls = 'hl-fn';
      out += '<span class="' + cls + '">' + escapeHtml(m[0]) + '</span>';
      last = m.index + m[0].length;
    }
    if (last < src.length) out += escapeHtml(src.slice(last));
    return out;
  }

  function highlightCodeBlock(codeEl) {
    if (!codeEl || codeEl.dataset.hl === '1') return;
    codeEl.dataset.hl = '1';
    const raw = codeEl.textContent || '';
    if (!raw || raw.length > 20000) return;
    const pre = codeEl.parentElement;
    const lang = (pre && pre.getAttribute('data-lang') || '').toLowerCase();
    if (lang && PLAIN_LANGS.has(lang)) return;

    // Terminal / Python REPL sessions: style prompts + bold commands, keep output lines plain.
    const lines = raw.split('\n');
    const hasPrompts = lines.some((ln) => SHELL_PROMPT_LINE_RE.test(ln));
    if (hasPrompts) {
      codeEl.innerHTML = lines.map((ln) => {
        const pm = SHELL_PROMPT_LINE_RE.exec(ln);
        if (!pm) return escapeHtml(ln);
        const promptStr = pm[1];
        const cmdStr = pm[2];
        const isPyRepl = promptStr.trimStart().startsWith('>>>') || promptStr.trimStart().startsWith('...');
        const cmdHtml = isPyRepl ? highlightTokens(cmdStr) : escapeHtml(cmdStr);
        return '<span class="hl-prompt">' + escapeHtml(promptStr) + '</span><span class="hl-cmd">' + cmdHtml + '</span>';
      }).join('\n');
      return;
    }

    if (!lang && !LOOKS_LIKE_CODE_RE.test(raw)) return;
    codeEl.innerHTML = highlightTokens(raw);
  }

  function renderMathIn(root) {
    if (typeof window.renderMathInElement !== 'function' || !root) return;
    const opts = {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
        { left: '\\(', right: '\\)', display: false },
        { left: '\\[', right: '\\]', display: true },
      ],
      ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
      throwOnError: false,
    };
    try {
      if (root.classList && root.classList.contains('lookup-body')) {
        if (root.dataset.katex === '1') return;
        root.dataset.katex = '1';
        window.renderMathInElement(root, opts);
        return;
      }
      const nodes = root.querySelectorAll('.reader-math:not([data-katex="1"]), .reader-inline-math:not([data-katex="1"])');
      for (let i = 0; i < nodes.length; i++) {
        nodes[i].dataset.katex = '1';
        window.renderMathInElement(nodes[i], opts);
      }
    } catch (e) {}
  }

  function enhanceContent(root) {
    if (!root || !root.querySelectorAll) return;
    const codes = root.querySelectorAll('pre > code:not([data-hl="1"])');
    for (let i = 0; i < codes.length; i++) {
      highlightCodeBlock(codes[i]);
    }
    const copyTargets = root.querySelectorAll('pre:not([data-copy="1"]), blockquote:not([data-copy="1"])');
    for (let i = 0; i < copyTargets.length; i++) {
      attachCopyButton(copyTargets[i]);
    }
    if (root.matches && root.matches('pre:not([data-copy="1"]), blockquote:not([data-copy="1"])')) {
      attachCopyButton(root);
    }
    renderMathIn(root);
  }

  function attachContentObservers() {
    const targets = document.querySelectorAll('.reader-canvas, .lookup-body');
    targets.forEach((el) => {
      if (el.dataset.obsAttached) return;
      el.dataset.obsAttached = '1';
      enhanceContent(el);
      const pendingRoots = new Set();
      let rafPending = false;
      const obs = new MutationObserver((mutations) => {
        if (el.classList.contains('lookup-body')) {
          el.dataset.katex = '0';
          pendingRoots.add(el);
        } else {
          for (let i = 0; i < mutations.length; i++) {
            const added = mutations[i].addedNodes;
            for (let j = 0; j < added.length; j++) {
              const node = added[j];
              if (node.nodeType === 1) pendingRoots.add(node);
            }
          }
          if (!pendingRoots.size) return;
        }
        if (rafPending) return;
        rafPending = true;
        requestAnimationFrame(() => {
          rafPending = false;
          const roots = Array.from(pendingRoots);
          pendingRoots.clear();
          obs.disconnect();
          try {
            for (let i = 0; i < roots.length; i++) {
              if (roots[i].isConnected) enhanceContent(roots[i]);
            }
          } finally {
            obs.observe(el, { childList: true, subtree: true });
          }
        });
      });
      obs.observe(el, { childList: true, subtree: true });
    });
  }

  // Notify Python when a sentence finishes playing.
  document.addEventListener('DOMContentLoaded', () => {
    attachAudioEvents();
    attachContentObservers();
  });
  window.addEventListener('load', () => {
    document.querySelectorAll('.reader-canvas, .lookup-body').forEach(renderMathIn);
  });
  attachAudioEvents();
  attachContentObservers();
  function attachAudioEvents() {
    const audio = getAudio();
    if (!audio || audio.dataset.eventsAttached) return;
    audio.dataset.eventsAttached = '1';
    audio.addEventListener('play', startSyncLoop);
    audio.addEventListener('pause', stopSyncLoop);
    audio.addEventListener('ended', function() {
      stopSyncLoop();
      if (typeof emitEvent === 'function') {
        emitEvent('audio-ended', {});
      }
    });
  }

  // In Focus Mode, briefly reveal header & controls on mouse movement, then hide again.
  let lastFocusPeek = 0;
  window.addEventListener('mousemove', function() {
    if (document.documentElement.getAttribute('data-focus') !== '1') return;
    const now = performance.now();
    if (now - lastFocusPeek >= 250 || !document.documentElement.classList.contains('focus-peek')) {
      lastFocusPeek = now;
      document.documentElement.classList.add('focus-peek');
    }
    if (state.focusPeekTimer) clearTimeout(state.focusPeekTimer);
    state.focusPeekTimer = setTimeout(function() {
      document.documentElement.classList.remove('focus-peek');
      state.focusPeekTimer = null;
    }, 2200);
  }, { passive: true });

  // Keyboard shortcuts: Space, ArrowLeft/Right, Shift+ArrowLeft/Right, [ / ], F (focus), / or Ctrl+K (search), Esc.
  document.addEventListener('keydown', function(e) {
    const lib = document.querySelector('.library-view');
    const inLibrary = Boolean(lib && lib.offsetParent !== null);
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      if (inLibrary) return;
      e.preventDefault();
      if (typeof emitEvent === 'function') emitEvent('open-search', {});
      return;
    }
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target && e.target.isContentEditable)) {
      if (e.key === 'Escape' && e.target && typeof e.target.blur === 'function') {
        e.target.blur();
      }
      return;
    }
    if (e.key === 'Escape') {
      if (closeLightbox()) {
        e.preventDefault();
        return;
      }
      hideExplainBtn();
      if (typeof emitEvent === 'function') emitEvent('close-lookup', {});
      if (document.documentElement.getAttribute('data-focus') === '1') {
        e.preventDefault();
        window.minReader.setFocusMode(false);
      }
      return;
    }
    if (inLibrary) return;
    if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'f' || e.key === 'F')) {
      e.preventDefault();
      window.minReader.toggleFocusMode();
      return;
    }
    if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'o' || e.key === 'O')) {
      e.preventDefault();
      if (typeof emitEvent === 'function') emitEvent('toggle-pdf-preview', {});
      return;
    }
    if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'p' || e.key === 'P')) {
      e.preventDefault();
      if (typeof emitEvent === 'function') emitEvent('open-page-jump', {});
      return;
    }
    if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key === '/') {
      e.preventDefault();
      if (typeof emitEvent === 'function') emitEvent('open-search', {});
      return;
    }
    if (e.code === 'Space') {
      e.preventDefault();
      if (typeof emitEvent === 'function') emitEvent('reader-key', { action: 'toggle' });
    } else if (e.code === 'ArrowRight') {
      e.preventDefault();
      if (typeof emitEvent === 'function') {
        emitEvent('reader-key', { action: e.shiftKey ? 'next-sentence' : 'next-word' });
      }
    } else if (e.code === 'ArrowLeft') {
      e.preventDefault();
      if (typeof emitEvent === 'function') {
        emitEvent('reader-key', { action: e.shiftKey ? 'prev-sentence' : 'prev-word' });
      }
    } else if (e.key === '[') {
      e.preventDefault();
      if (typeof emitEvent === 'function') emitEvent('reader-key', { action: 'prev-page' });
    } else if (e.key === ']') {
      e.preventDefault();
      if (typeof emitEvent === 'function') emitEvent('reader-key', { action: 'next-page' });
    }
  });

  // Click-to-zoom lightbox for book figures and original PDF preview images
  let lightboxEl = null;
  function closeLightbox() {
    if (!lightboxEl) return false;
    lightboxEl.remove();
    lightboxEl = null;
    return true;
  }

  document.addEventListener('click', function(e) {
    const img = e.target && e.target.closest ? e.target.closest('.reader-figure img, .pdf-preview-img') : null;
    if (!img || !img.src) return;
    e.preventDefault();
    closeLightbox();
    const overlay = document.createElement('div');
    overlay.className = 'reader-lightbox';
    const big = document.createElement('img');
    big.src = img.src;
    big.alt = img.alt || '';
    overlay.appendChild(big);
    const fig = img.closest('figure');
    const cap = fig ? fig.querySelector('figcaption') : null;
    if (cap && cap.textContent && cap.textContent.trim()) {
      const capEl = document.createElement('div');
      capEl.className = 'reader-lightbox-caption';
      capEl.textContent = cap.textContent.trim();
      overlay.appendChild(capEl);
    }
    overlay.addEventListener('click', closeLightbox);
    document.body.appendChild(overlay);
    lightboxEl = overlay;
  });

  // Drag-to-resize handle on the right edge of the sidebar (persists via sidebar-resize event)
  let resizeDrag = null;
  function getSidebarContext(handle) {
    const drawerEl = handle.closest('.q-drawer');
    if (!drawerEl) return null;
    const pageContainer = document.querySelector('.q-page-container');
    const hasPush = Boolean(pageContainer && parseFloat(getComputedStyle(pageContainer).paddingLeft) > 0);
    return { drawerEl, pageContainer, hasPush };
  }

  function applySidebarWidth(ctx, widthPx) {
    if (ctx.drawerEl) ctx.drawerEl.style.width = widthPx + 'px';
    if (ctx.hasPush && ctx.pageContainer) ctx.pageContainer.style.paddingLeft = widthPx + 'px';
  }

  document.addEventListener('pointerdown', function(e) {
    const handle = e.target && e.target.closest ? e.target.closest('.sidebar-resizer') : null;
    if (!handle) return;
    const ctx = getSidebarContext(handle);
    if (!ctx) return;
    e.preventDefault();
    const startW = ctx.drawerEl.getBoundingClientRect().width;
    resizeDrag = {
      handle,
      ctx,
      startX: e.clientX,
      startW,
      currentW: Math.round(startW),
    };
    handle.classList.add('is-dragging');
    document.body.classList.add('is-resizing-sidebar');
    if (handle.setPointerCapture) {
      try { handle.setPointerCapture(e.pointerId); } catch (_) {}
    }
  });

  document.addEventListener('pointermove', function(e) {
    if (!resizeDrag) return;
    const maxW = Math.max(320, Math.round(window.innerWidth * 0.55));
    const nextW = Math.round(Math.max(200, Math.min(maxW, resizeDrag.startW + (e.clientX - resizeDrag.startX))));
    resizeDrag.currentW = nextW;
    applySidebarWidth(resizeDrag.ctx, nextW);
  });

  function finishSidebarResize() {
    if (!resizeDrag) return;
    const finalW = resizeDrag.currentW;
    resizeDrag.handle.classList.remove('is-dragging');
    document.body.classList.remove('is-resizing-sidebar');
    resizeDrag = null;
    if (typeof emitEvent === 'function') emitEvent('sidebar-resize', { width: finalW });
  }
  document.addEventListener('pointerup', finishSidebarResize);
  document.addEventListener('pointercancel', finishSidebarResize);

  document.addEventListener('dblclick', function(e) {
    const handle = e.target && e.target.closest ? e.target.closest('.sidebar-resizer') : null;
    if (!handle) return;
    const ctx = getSidebarContext(handle);
    if (!ctx) return;
    applySidebarWidth(ctx, 320);
    if (typeof emitEvent === 'function') emitEvent('sidebar-resize', { width: 320 });
  });
})();
