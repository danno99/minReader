(function() {
  if (window.__minReaderInit) return;
  window.__minReaderInit = true;

  const state = {
    timings: [],
    activeChapterIdx: null,
    activeWordId: null,
    activeWordEl: null,
    paraWordEls: [],
    paraCursorIdx: 0,
    activeParaEl: null,
    sentenceWordEls: [],
    sentCursorIdx: 0,
    sentenceKey: '',
    spotActiveEl: null,
    spotHostEl: null,
    ttsFollowStyle: 'para-reveal',
    bionicReading: false,
    cursorRuler: false,
    playingChapterIdx: 0,
    rafId: null,
    lastScrollTime: 0,
    scrollCheckTimer: null,
    inLibrary: true,
    pendingMetaHandler: null,
    lastReportedChapter: null,
    sections: null,
    sessionId: '',
    mode: 'none',
    mountGen: 0,
    navGen: 0,
    audioGen: 0,
    pendingMountPromise: null,
    requestedChapters: new Set(),
    hydratedSet: new Set(),
    inflightHydrate: new Map(),
    chapterSeq: new Map(),
    suppressObserverUntil: 0,
    highlightsByChapter: new Map(),
  };

  const HYDRATE_BACK = 8;
  const HYDRATE_AHEAD = 10;
  const EVICT_RADIUS = 20;
  const rawCodeMap = new WeakMap();
  const origLangMap = new WeakMap();

  let cachedCanvas = null;
  const wa = {
    ctx: null,
    source: null,
    buffer: null,
    url: '',
    rate: 1.0,
    playing: false,
    startedAt: 0,
    offset: 0,
    fetchCtrl: null,
  };

  function getWaCtx() {
    if (!wa.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) wa.ctx = new AC();
    }
    return wa.ctx;
  }

  function waCurrentTime() {
    if (!wa.playing || !wa.ctx) return wa.offset;
    return wa.offset + Math.max(0, wa.ctx.currentTime - wa.startedAt) * wa.rate;
  }

  function stopWaSource() {
    if (wa.source) {
      const src = wa.source;
      wa.source = null;
      src.onended = null;
      try { src.stop(); } catch (e) {}
      try { src.disconnect(); } catch (e) {}
    }
  }

  function cancelWaFetch() {
    if (wa.fetchCtrl) {
      try { wa.fetchCtrl.abort(); } catch (e) {}
      wa.fetchCtrl = null;
    }
  }

  function startWaAt(offsetSec, myAudioGen) {
    const ctx = getWaCtx();
    if (!ctx || !wa.buffer) return;
    stopWaSource();
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
    const clamped = Math.max(0, Math.min(Number(offsetSec) || 0, Math.max(0, wa.buffer.duration - 0.001)));
    const src = ctx.createBufferSource();
    src.buffer = wa.buffer;
    src.playbackRate.value = wa.rate;
    src.connect(ctx.destination);
    wa.source = src;
    wa.offset = clamped;
    wa.startedAt = ctx.currentTime;
    wa.playing = true;
    src.onended = () => {
      if (wa.source !== src) return;
      wa.source = null;
      if (!wa.playing || state.audioGen !== myAudioGen) return;
      wa.playing = false;
      wa.offset = wa.buffer ? wa.buffer.duration : 0;
      stopSyncLoop();
      emit('audio-ended', { gen: myAudioGen });
    };
    try {
      src.start(0, clamped);
    } catch (e) {
      wa.source = null;
      wa.playing = false;
      if (state.audioGen === myAudioGen) emit('audio-error', { gen: myAudioGen });
      return;
    }
    startSyncLoop();
  }
  let cachedProgressBar = null;

  function getCanvas() {
    if (!cachedCanvas || !cachedCanvas.isConnected) {
      cachedCanvas = document.querySelector('.reader-canvas');
    }
    return cachedCanvas;
  }

  function resetHydrationState(lastReported) {
    state.requestedChapters.clear();
    state.hydratedSet.clear();
    state.inflightHydrate.clear();
    state.chapterSeq.clear();
    state.lastReportedChapter = lastReported;
  }

  function applyPdfWidth(card, vw) {
    if (!card) return;
    const clamped = Math.max(22, Math.min(62, Number(vw) || 32));
    card.style.flexBasis = clamped + 'vw';
    card.style.width = clamped + 'vw';
    return clamped;
  }

  function triggerDownload(href, filename) {
    const a = document.createElement('a');
    a.href = href;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function applyPlaybackRate(playbackRate) {
    const nextRate = Math.max(0.5, Math.min(3.0, Number(playbackRate) || 1.0));
    if (wa.playing && wa.ctx) {
      wa.offset = waCurrentTime();
      wa.startedAt = wa.ctx.currentTime;
    }
    wa.rate = nextRate;
    if (wa.source) {
      try { wa.source.playbackRate.value = nextRate; } catch (e) {}
    }
  }

  function collectEvictions(centerIdx) {
    if (!state.sections || state.sections.length <= 40 || state.hydratedSet.size <= 32) return [];
    const toEvict = [];
    state.hydratedSet.forEach((idx) => {
      if (Math.abs(idx - centerIdx) <= EVICT_RADIUS) return;
      if (idx === state.playingChapterIdx || idx === state.activeChapterIdx) return;
      const sec = state.sections[idx];
      if (!sec || !sec.isConnected) {
        state.hydratedSet.delete(idx);
        return;
      }
      if (state.activeWordEl && sec.contains(state.activeWordEl)) return;
      const rect = sec.getBoundingClientRect();
      toEvict.push({ idx, sec, height: Math.round(rect.height) });
    });
    return toEvict;
  }

  const SECTION_CONT_CLASSES = [
    'has-cont-next-code', 'has-cont-prev-code',
    'has-cont-next-quote', 'has-cont-prev-quote',
    'has-cont-next-prose', 'has-cont-prev-prose',
    'cont-quote-plain', 'cont-quote-note', 'cont-quote-tip', 'cont-quote-warning', 'cont-quote-exercise',
  ];

  function applyEvictions(toEvict) {
    for (let i = 0; i < toEvict.length; i++) {
      const { idx, sec, height } = toEvict[i];
      sec.style.minHeight = Math.max(40, height || 420) + 'px';
      sec.innerHTML = '';
      sec.dataset.hydrated = '0';
      sec.classList.remove(...SECTION_CONT_CLASSES);
      state.hydratedSet.delete(idx);
    }
  }

  function evictFarSections(centerIdx) {
    const toEvict = collectEvictions(centerIdx);
    if (toEvict.length) {
      applyEvictions(toEvict);
      stitchCrossPageBlocks(toEvict.map((e) => e.idx));
    }
  }

  function findFirstSectionAtY(anchorY) {
    if (!state.sections || !state.sections.length) return -1;
    const sections = state.sections;
    let lo = 0;
    let hi = sections.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sections[mid].getBoundingClientRect().bottom < anchorY) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  function findViewportAnchor() {
    const idx = findFirstSectionAtY(12);
    return idx >= 0 ? state.sections[idx] : null;
  }

  async function fetchChaptersJson(sessionId, indices, expectedGen) {
    const idxParam = Array.isArray(indices) ? indices.join(',') : String(indices);
    const url = '/api/chapters/' + encodeURIComponent(sessionId) + '?indices=' + idxParam;
    const resp = await fetch(url, { cache: 'no-store' });
    if (!resp.ok || expectedGen !== state.mountGen) return null;
    const data = await resp.json();
    if (expectedGen !== state.mountGen || !data || typeof data !== 'object') return null;
    return data;
  }

  function fetchAndHydrate(indices, centerIdx, force, pinnedAnchorIdx) {
    if (!state.sessionId || !indices.length) return Promise.resolve();
    const gen = state.mountGen;
    const toFetch = [];
    const reqSeqs = new Map();
    const waitPromises = [];
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      if (!force) {
        if (state.hydratedSet.has(idx)) continue;
        const existing = state.inflightHydrate.get(idx);
        if (existing) {
          waitPromises.push(existing);
          continue;
        }
      }
      const nextSeq = (state.chapterSeq.get(idx) || 0) + 1;
      state.chapterSeq.set(idx, nextSeq);
      reqSeqs.set(idx, nextSeq);
      toFetch.push(idx);
    }
    if (!toFetch.length) {
      return waitPromises.length ? Promise.all(waitPromises) : Promise.resolve();
    }
    const fetchPromise = (async () => {
      try {
        const data = await fetchChaptersJson(state.sessionId, toFetch, gen);
        if (!data) return;
        const keys = Object.keys(data);
        const skipDrift = pinnedAnchorIdx === -1;
        const anchorEl = skipDrift
          ? null
          : (
            typeof pinnedAnchorIdx === 'number' &&
            state.sections &&
            state.sections[pinnedAnchorIdx]
          )
            ? state.sections[pinnedAnchorIdx]
            : (state.mode === 'continuous' ? findViewportAnchor() : null);
        const anchorTopBefore = anchorEl ? anchorEl.getBoundingClientRect().top : null;
        // Read eviction heights BEFORE mutating innerHTML to avoid an extra forced full-document reflow.
        const toEvict = typeof centerIdx === 'number' ? collectEvictions(centerIdx) : [];
        const affectedIndices = [];
        for (let i = 0; i < keys.length; i++) {
          const idx = parseInt(keys[i], 10);
          // Ignore stale responses if a newer force-refresh for this chapter superseded us.
          if (state.chapterSeq.get(idx) !== reqSeqs.get(idx)) continue;
          const entry = data[keys[i]];
          const el = document.getElementById('chapter-' + idx);
          if (el && entry && typeof entry.html === 'string') {
            if (state.activeWordEl && el.contains(state.activeWordEl)) {
              state.activeWordEl = null;
              state.activeChapterIdx = null;
              state.activeWordId = null;
            }
            el.innerHTML = entry.html;
            el.dataset.parsed = entry.parsed ? '1' : '0';
            el.dataset.hydrated = '1';
            el.style.minHeight = '';
            state.hydratedSet.add(idx);
            enhanceContent(el, idx);
            affectedIndices.push(idx);
          }
        }
        if (toEvict.length) {
          applyEvictions(toEvict);
          for (let i = 0; i < toEvict.length; i++) affectedIndices.push(toEvict[i].idx);
        }
        if (affectedIndices.length) stitchCrossPageBlocks(affectedIndices);
        // Compensate ONLY the actual residual drift of the anchored section (never double-scroll with Chromium overflow-anchor).
        if (anchorEl && anchorEl.isConnected && anchorTopBefore !== null) {
          const drift = anchorEl.getBoundingClientRect().top - anchorTopBefore;
          if (Math.abs(drift) > 1) {
            state.suppressObserverUntil = Math.max(state.suppressObserverUntil, performance.now() + 220);
            window.scrollBy(0, drift);
          }
        }
      } catch (e) {
      } finally {
        if (gen === state.mountGen) {
          for (let i = 0; i < toFetch.length; i++) {
            if (state.inflightHydrate.get(toFetch[i]) === fetchPromise) {
              state.inflightHydrate.delete(toFetch[i]);
            }
          }
        }
      }
    })();
    for (let i = 0; i < toFetch.length; i++) {
      state.inflightHydrate.set(toFetch[i], fetchPromise);
    }
    waitPromises.push(fetchPromise);
    return waitPromises.length === 1 ? fetchPromise : Promise.all(waitPromises);
  }

  function hydrateWindowAround(centerIdx, back, ahead, pinnedAnchorIdx) {
    if (!state.sections || !state.sections.length) return Promise.resolve();
    const lo = Math.max(0, centerIdx - back);
    const hi = Math.min(state.sections.length - 1, centerIdx + ahead);
    const list = [];
    for (let i = lo; i <= hi; i++) list.push(i);
    return fetchAndHydrate(list, centerIdx, false, pinnedAnchorIdx);
  }

  async function ensureChapterReady(chapterIdx, back, ahead) {
    if (state.pendingMountPromise) {
      try { await state.pendingMountPromise; } catch (e) {}
    }
    if (state.mode === 'continuous' && state.sections && chapterIdx >= 0 && chapterIdx < state.sections.length) {
      await hydrateWindowAround(chapterIdx, back, ahead);
    }
  }

  function emit(name, payload) {
    if (typeof emitEvent === 'function') emitEvent(name, payload);
  }

  const PARA_BLOCK_SELECTOR = 'p, li, h1, h2, h3, h4, h5, h6, td, th, figcaption, dd, dt, blockquote';
  const WORD_ID_RE = /^w(\d+)-(\d+)$/;

  let ttsLineRulerEl = null;
  let cursorRulerEl = null;
  let cursorRulerBound = false;
  let cursorRulerRaf = null;
  let cursorRulerY = 0;
  let colorOverlayEl = null;
  let warmthOverlayEl = null;

  function applyWarmthOverlay(pct) {
    const val = Math.max(0, Math.min(100, Number(pct) || 0));
    const show = val > 0 && !state.inLibrary;
    if (!show) {
      if (warmthOverlayEl) warmthOverlayEl.style.display = 'none';
      return;
    }
    if (!warmthOverlayEl || !warmthOverlayEl.isConnected) {
      warmthOverlayEl = document.getElementById('reading-warmth-overlay');
      if (!warmthOverlayEl) {
        warmthOverlayEl = document.createElement('div');
        warmthOverlayEl.id = 'reading-warmth-overlay';
        warmthOverlayEl.className = 'reading-warmth-overlay';
        document.body.appendChild(warmthOverlayEl);
      }
    }
    const alpha = (val / 100) * 0.28;
    warmthOverlayEl.style.backgroundColor = 'rgba(255, 168, 56, ' + alpha.toFixed(3) + ')';
    warmthOverlayEl.style.display = 'block';
  }

  const COLOR_OVERLAY_MAP = {
    off: 'transparent',
    cream: 'rgba(255, 236, 179, 0.14)',
    sky: 'rgba(147, 197, 253, 0.13)',
    sage: 'rgba(134, 239, 172, 0.11)',
    peach: 'rgba(253, 186, 116, 0.13)',
    lavender: 'rgba(196, 181, 253, 0.13)',
  };

  function applyColorOverlay(key) {
    const k = (key && COLOR_OVERLAY_MAP[key]) ? key : 'off';
    const show = k !== 'off' && !state.inLibrary;
    if (!show) {
      if (colorOverlayEl) colorOverlayEl.style.display = 'none';
      return;
    }
    if (!colorOverlayEl || !colorOverlayEl.isConnected) {
      colorOverlayEl = document.getElementById('reading-color-overlay');
      if (!colorOverlayEl) {
        colorOverlayEl = document.createElement('div');
        colorOverlayEl.id = 'reading-color-overlay';
        colorOverlayEl.className = 'reading-color-overlay';
        document.body.appendChild(colorOverlayEl);
      }
    }
    colorOverlayEl.style.backgroundColor = COLOR_OVERLAY_MAP[k];
    colorOverlayEl.style.display = 'block';
  }

  function ensureRulerEl(id, extraCls) {
    let el = document.getElementById(id);
    if (!el) {
      el = document.createElement('div');
      el.id = id;
      el.className = 'reading-ruler-bar' + (extraCls ? ' ' + extraCls : '');
      document.body.appendChild(el);
    }
    return el;
  }

  function positionTtsLineRuler(wordEl, preRect) {
    if (!wordEl) return;
    if (!ttsLineRulerEl || !ttsLineRulerEl.isConnected) {
      ttsLineRulerEl = ensureRulerEl('tts-line-ruler', '');
    }
    const r = preRect || wordEl.getBoundingClientRect();
    const pad = 4;
    ttsLineRulerEl.style.transform = 'translate3d(0,' + Math.max(0, r.top - pad) + 'px,0)';
    ttsLineRulerEl.style.height = Math.max(22, r.height + pad * 2) + 'px';
    ttsLineRulerEl.style.display = 'block';
  }

  function hideTtsLineRuler() {
    if (ttsLineRulerEl) ttsLineRulerEl.style.display = 'none';
  }

  function onCursorRulerMove(e) {
    if (!state.cursorRuler || state.inLibrary) {
      if (cursorRulerEl) cursorRulerEl.style.display = 'none';
      return;
    }
    cursorRulerY = e.clientY;
    if (cursorRulerRaf !== null) return;
    cursorRulerRaf = requestAnimationFrame(() => {
      cursorRulerRaf = null;
      if (!state.cursorRuler || state.inLibrary) {
        if (cursorRulerEl) cursorRulerEl.style.display = 'none';
        return;
      }
      if (!cursorRulerEl || !cursorRulerEl.isConnected) {
        cursorRulerEl = ensureRulerEl('cursor-reading-ruler', 'cursor-ruler');
        cursorRulerEl.style.height = '34px';
      }
      cursorRulerEl.style.transform = 'translate3d(0,' + Math.max(0, cursorRulerY - 17) + 'px,0)';
      cursorRulerEl.style.display = 'block';
    });
  }

  function onCursorRulerLeave() {
    if (cursorRulerEl) cursorRulerEl.style.display = 'none';
  }

  function setCursorRulerEnabled(enabled) {
    state.cursorRuler = Boolean(enabled);
    if (state.cursorRuler && !cursorRulerBound) {
      document.addEventListener('mousemove', onCursorRulerMove, { passive: true });
      document.addEventListener('mouseleave', onCursorRulerLeave);
      cursorRulerBound = true;
    } else if (!state.cursorRuler && cursorRulerBound) {
      document.removeEventListener('mousemove', onCursorRulerMove);
      document.removeEventListener('mouseleave', onCursorRulerLeave);
      cursorRulerBound = false;
      if (cursorRulerRaf !== null) {
        cancelAnimationFrame(cursorRulerRaf);
        cursorRulerRaf = null;
      }
    }
    if (!state.cursorRuler && cursorRulerEl) {
      cursorRulerEl.style.display = 'none';
    }
  }

  function applyBionicToRoot(root) {
    if (!root || !root.querySelectorAll) return;
    const words = root.querySelectorAll('.w:not([data-bionic="1"])');
    for (let i = 0; i < words.length; i++) {
      const el = words[i];
      if (el.closest('pre, code, .katex')) continue;
      if (el.childNodes.length !== 1 || el.firstChild.nodeType !== 3) continue;
      const txt = el.firstChild.nodeValue || '';
      const trimmed = txt.trim();
      if (trimmed.length < 2) continue;
      const leadIdx = txt.indexOf(trimmed);
      const cut = trimmed.length <= 3 ? 1 : Math.ceil(trimmed.length * 0.42);
      const head = txt.slice(0, leadIdx + cut);
      const tail = txt.slice(leadIdx + cut);
      const b = document.createElement('b');
      b.className = 'bionic-lead';
      b.textContent = head;
      el.dataset.bionic = '1';
      el.textContent = '';
      el.appendChild(b);
      if (tail) el.appendChild(document.createTextNode(tail));
    }
  }

  function clearBionicFromRoot(root) {
    if (!root || !root.querySelectorAll) return;
    const words = root.querySelectorAll('.w[data-bionic="1"]');
    for (let i = 0; i < words.length; i++) {
      const el = words[i];
      el.textContent = el.textContent || '';
      delete el.dataset.bionic;
    }
  }

  function clearSpotlight() {
    const canvas = getCanvas();
    if (canvas) canvas.classList.remove('tts-spotlight');
    if (state.spotActiveEl) {
      state.spotActiveEl.classList.remove('tts-spot-active');
      state.spotActiveEl = null;
    }
    if (state.spotHostEl) {
      state.spotHostEl.classList.remove('tts-spot-host');
      state.spotHostEl = null;
    }
  }

  function updateSpotlight(nextEl) {
    const canvas = getCanvas();
    if (!canvas || !nextEl) return;
    const paraEl = nextEl.closest(PARA_BLOCK_SELECTOR) || nextEl.parentElement;
    if (!paraEl) return;
    canvas.classList.add('tts-spotlight');
    if (state.spotActiveEl !== paraEl) {
      if (state.spotActiveEl) state.spotActiveEl.classList.remove('tts-spot-active');
      paraEl.classList.add('tts-spot-active');
      state.spotActiveEl = paraEl;
      let host = paraEl;
      while (host && host.parentElement && !host.parentElement.classList.contains('reader-section')) {
        host = host.parentElement;
      }
      const nextHost = (host && host.parentElement && host.parentElement.classList.contains('reader-section') && host !== paraEl) ? host : null;
      if (state.spotHostEl !== nextHost) {
        if (state.spotHostEl) state.spotHostEl.classList.remove('tts-spot-host');
        if (nextHost) nextHost.classList.add('tts-spot-host');
        state.spotHostEl = nextHost;
      }
    }
  }

  function clearTtsFollow() {
    if (state.activeWordEl) {
      state.activeWordEl.classList.remove('active-word', 'tts-underline');
    }
    const pList = state.paraWordEls;
    for (let i = 0; i < pList.length; i++) {
      pList[i].el.classList.remove('tts-pending');
    }
    state.paraWordEls = [];
    state.paraCursorIdx = 0;
    state.activeParaEl = null;
    const sList = state.sentenceWordEls;
    for (let i = 0; i < sList.length; i++) {
      sList[i].el.classList.remove('tts-pending', 'tts-sent-tint');
    }
    state.sentenceWordEls = [];
    state.sentCursorIdx = 0;
    state.sentenceKey = '';
    clearSpotlight();
    hideTtsLineRuler();
  }

  function paintParaPending(chapterIdx, wordId) {
    const list = state.paraWordEls;
    const n = list.length;
    if (!n) return;
    let cur = state.paraCursorIdx;
    if (cur < 0 || cur > n) cur = 0;
    // Fast O(1) incremental advance/rewind from the previous word cursor.
    while (cur < n && (list[cur].chapterIdx < chapterIdx || (list[cur].chapterIdx === chapterIdx && list[cur].wordId <= wordId))) {
      list[cur].el.classList.remove('tts-pending');
      cur++;
    }
    while (cur > 0 && (list[cur - 1].chapterIdx > chapterIdx || (list[cur - 1].chapterIdx === chapterIdx && list[cur - 1].wordId > wordId))) {
      cur--;
      list[cur].el.classList.add('tts-pending');
    }
    state.paraCursorIdx = cur;
  }

  function ensureParaEls(nextEl) {
    const paraEl = nextEl.closest(PARA_BLOCK_SELECTOR) || nextEl.parentElement;
    if (!paraEl) {
      if (state.paraWordEls.length) clearTtsFollow();
      return;
    }
    if (state.activeParaEl === paraEl && state.paraWordEls.length > 0 && state.paraWordEls[0].el.isConnected) {
      return;
    }
    clearTtsFollow();
    const nodes = paraEl.querySelectorAll('.w[id]');
    const els = [];
    for (let i = 0; i < nodes.length; i++) {
      const m = WORD_ID_RE.exec(nodes[i].id);
      if (m) {
        els.push({
          chapterIdx: parseInt(m[1], 10),
          wordId: parseInt(m[2], 10),
          el: nodes[i],
        });
      }
    }
    state.paraWordEls = els;
    state.paraCursorIdx = 0;
    state.activeParaEl = paraEl;
    for (let i = 0; i < els.length; i++) {
      els[i].el.classList.add('tts-pending');
    }
  }

  function ensureSentenceEls(chapterIdx, currentWordId) {
    const timings = state.timings;
    if (!timings || !timings.length) {
      if (state.sentenceWordEls.length) clearTtsFollow();
      return;
    }
    const firstId = timings[0].word_id;
    const lastId = timings[timings.length - 1].word_id;
    if (currentWordId < firstId || currentWordId > lastId) {
      if (state.sentenceWordEls.length) clearTtsFollow();
      return;
    }
    const key = chapterIdx + ':' + firstId + ':' + lastId;
    const stale = state.sentenceKey !== key
      || state.sentenceWordEls.length !== timings.length
      || (state.sentenceWordEls.length > 0 && !state.sentenceWordEls[0].el.isConnected);
    if (!stale) return;
    clearTtsFollow();
    const els = [];
    for (let i = 0; i < timings.length; i++) {
      const wid = timings[i].word_id;
      const el = document.getElementById('w' + chapterIdx + '-' + wid);
      if (el) els.push({ wordId: wid, el });
    }
    state.sentenceWordEls = els;
    state.sentCursorIdx = 0;
    state.sentenceKey = key;
    if (state.ttsFollowStyle === 'sent-reveal') {
      for (let i = 0; i < els.length; i++) els[i].el.classList.add('tts-pending');
    } else if (state.ttsFollowStyle === 'sentence-tint') {
      for (let i = 0; i < els.length; i++) els[i].el.classList.add('tts-sent-tint');
    }
  }

  function setHighlight(chapterIdx, wordId, shouldScroll) {
    if (
      chapterIdx === state.activeChapterIdx &&
      wordId === state.activeWordId &&
      (chapterIdx === null || (state.activeWordEl && state.activeWordEl.isConnected))
    ) {
      return;
    }
    const nextEl = (chapterIdx !== null && wordId !== null)
      ? document.getElementById('w' + chapterIdx + '-' + wordId)
      : null;
    // Read layout geometry BEFORE mutating classes to avoid forced synchronous reflow.
    let needScroll = false;
    let preRect = null;
    if (nextEl && (shouldScroll || (state.ttsFollowStyle === 'line-ruler'))) {
      preRect = nextEl.getBoundingClientRect();
      if (shouldScroll) {
        const now = performance.now();
        if (now - state.lastScrollTime > 250) {
          const vh = window.innerHeight || document.documentElement.clientHeight;
          if (preRect.top < 110 || preRect.bottom > vh - 150) {
            state.lastScrollTime = now;
            needScroll = true;
          }
        }
      }
    }
    if (!nextEl) {
      clearTtsFollow();
      state.activeWordEl = null;
      state.activeChapterIdx = null;
      state.activeWordId = null;
      return;
    }
    const style = state.ttsFollowStyle || 'para-reveal';
    const prevWordEl = state.activeWordEl;
    state.activeChapterIdx = chapterIdx;
    state.activeWordId = wordId;
    state.activeWordEl = nextEl;

    if (style === 'off') {
      clearTtsFollow();
    } else if (style === 'para-reveal') {
      ensureParaEls(nextEl);
      paintParaPending(chapterIdx, wordId);
    } else if (style === 'spotlight-para') {
      updateSpotlight(nextEl);
    } else if (style === 'spotlight-reveal') {
      ensureParaEls(nextEl);
      updateSpotlight(nextEl);
      paintParaPending(chapterIdx, wordId);
    } else if (style === 'spotlight-reveal-word') {
      if (prevWordEl && prevWordEl !== nextEl) prevWordEl.classList.remove('active-word');
      ensureParaEls(nextEl);
      updateSpotlight(nextEl);
      paintParaPending(chapterIdx, wordId);
      nextEl.classList.add('active-word');
    } else if (style === 'line-ruler') {
      positionTtsLineRuler(nextEl, preRect);
    } else if (style === 'sent-reveal') {
      ensureSentenceEls(chapterIdx, wordId);
      const list = state.sentenceWordEls;
      let cur = state.sentCursorIdx;
      while (cur < list.length && list[cur].wordId <= wordId) {
        list[cur].el.classList.remove('tts-pending');
        cur++;
      }
      while (cur > 0 && list[cur - 1].wordId > wordId) {
        cur--;
        list[cur].el.classList.add('tts-pending');
      }
      state.sentCursorIdx = cur;
    } else if (style === 'sentence-tint') {
      if (prevWordEl && prevWordEl !== nextEl) prevWordEl.classList.remove('active-word');
      ensureSentenceEls(chapterIdx, wordId);
      nextEl.classList.add('active-word');
    } else if (style === 'underline') {
      if (prevWordEl && prevWordEl !== nextEl) prevWordEl.classList.remove('tts-underline');
      nextEl.classList.add('tts-underline');
    } else {
      // 'word-pill'
      if (prevWordEl && prevWordEl !== nextEl) prevWordEl.classList.remove('active-word');
      nextEl.classList.add('active-word');
    }

    if (needScroll) {
      nextEl.scrollIntoView({ block: 'center', behavior: 'smooth' });
    }
  }

  function findTimingAtTime(t) {
    const timings = state.timings;
    const n = timings ? timings.length : 0;
    if (!n) return null;
    if (t <= timings[0].start_sec) return timings[0];
    if (t >= timings[n - 1].start_sec) return timings[n - 1];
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
        return item;
      }
    }
    return timings[Math.max(0, Math.min(n - 1, lo))];
  }

  function startSyncLoop() {
    if (state.rafId !== null) return;
    function tick() {
      if (!wa.playing || !wa.ctx) {
        state.rafId = null;
        return;
      }
      if (state.timings.length > 0) {
        const hit = findTimingAtTime(waCurrentTime());
        if (hit !== null) {
          const chIdx = typeof hit.chapter_idx === 'number' ? hit.chapter_idx : state.playingChapterIdx;
          if (chIdx !== state.playingChapterIdx) {
            state.playingChapterIdx = chIdx;
          }
          setHighlight(chIdx, hit.word_id, true);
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
    loadAndPlay(url, timings, startSec, chapterIdx, wordId, autoPlay, playbackRate, gen) {
      const ctx = getWaCtx();
      if (!ctx) return;
      state.timings = timings || [];
      state.playingChapterIdx = chapterIdx;
      if (typeof gen === 'number') state.audioGen = gen;
      const myAudioGen = state.audioGen;

      ensureChapterReady(chapterIdx, 3, 5).then(() => {
        if (state.audioGen === myAudioGen) setHighlight(chapterIdx, wordId, true);
      });

      applyPlaybackRate(playbackRate);
      cancelWaFetch();
      stopWaSource();
      wa.playing = false;
      wa.offset = Math.max(0, startSec || 0);
      stopSyncLoop();

      if (wa.url === url && wa.buffer) {
        if (autoPlay && state.audioGen === myAudioGen) startWaAt(wa.offset, myAudioGen);
        return;
      }

      const ctrl = new AbortController();
      wa.fetchCtrl = ctrl;
      fetch(url, { signal: ctrl.signal })
        .then((res) => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return res.arrayBuffer();
        })
        .then((ab) => ctx.decodeAudioData(ab))
        .then((buf) => {
          if (wa.fetchCtrl === ctrl) wa.fetchCtrl = null;
          if (state.audioGen !== myAudioGen) return;
          wa.url = url;
          wa.buffer = buf;
          if (autoPlay) startWaAt(Math.max(0, startSec || 0), myAudioGen);
        })
        .catch((err) => {
          if (wa.fetchCtrl === ctrl) wa.fetchCtrl = null;
          if (err && err.name === 'AbortError') return;
          if (state.audioGen === myAudioGen) emit('audio-error', { gen: myAudioGen });
        });
    },

    setPlaybackRate(playbackRate) {
      applyPlaybackRate(playbackRate);
    },

    seekWithinCurrent(startSec, chapterIdx, wordId, autoPlay, gen) {
      state.playingChapterIdx = chapterIdx;
      if (typeof gen === 'number') state.audioGen = gen;
      const myAudioGen = state.audioGen;
      ensureChapterReady(chapterIdx, 3, 5).then(() => {
        if (state.audioGen === myAudioGen) setHighlight(chapterIdx, wordId, true);
      });
      const target = Math.max(0, startSec || 0);
      wa.offset = target;
      if (wa.buffer && (autoPlay || wa.playing)) {
        startWaAt(target, myAudioGen);
      }
    },

    play(gen) {
      if (typeof gen === 'number') state.audioGen = gen;
      if (wa.buffer) startWaAt(wa.offset, state.audioGen);
    },

    pause() {
      cancelWaFetch();
      if (wa.playing) {
        wa.offset = waCurrentTime();
        wa.playing = false;
      }
      stopWaSource();
      stopSyncLoop();
      clearTtsFollow();
      state.activeChapterIdx = null;
      state.activeWordId = null;
      state.activeWordEl = null;
    },

    stop() {
      stopSyncLoop();
      state.audioGen += 1;
      cancelWaFetch();
      stopWaSource();
      wa.playing = false;
      wa.offset = 0;
      wa.buffer = null;
      wa.url = '';
      state.timings = [];
      setHighlight(null, null, false);
    },

    async highlightOnly(chapterIdx, wordId, gen) {
      state.playingChapterIdx = chapterIdx;
      if (typeof gen === 'number') state.audioGen = gen;
      const myAudioGen = state.audioGen;
      await ensureChapterReady(chapterIdx, 3, 5);
      if (state.audioGen === myAudioGen) setHighlight(chapterIdx, wordId, true);
    },

    async jumpToWord(chapterIdx, wordId) {
      state.navGen += 1;
      const myNavGen = state.navGen;
      state.suppressObserverUntil = performance.now() + 900;
      state.requestedChapters.clear();
      state.playingChapterIdx = chapterIdx;
      state.lastReportedChapter = chapterIdx;
      await ensureChapterReady(chapterIdx, 3, 5);
      if (state.navGen !== myNavGen) return;
      state.suppressObserverUntil = performance.now() + 500;
      const apply = () => {
        if (state.navGen !== myNavGen) return;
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

    async scrollToChapter(chapterIdx) {
      state.navGen += 1;
      const myNavGen = state.navGen;
      state.suppressObserverUntil = performance.now() + 900;
      state.requestedChapters.clear();
      state.lastReportedChapter = chapterIdx;
      await ensureChapterReady(chapterIdx, 2, 4);
      if (state.navGen !== myNavGen) return;
      const el = document.getElementById('chapter-' + chapterIdx);
      if (el) {
        state.suppressObserverUntil = performance.now() + 450;
        el.scrollIntoView({ block: 'start', behavior: 'auto' });
      }
      // Expand buffer lazily after landing so jump feels instantaneous.
      hydrateWindowAround(chapterIdx, HYDRATE_BACK, HYDRATE_AHEAD, chapterIdx);
    },

    mountContinuous(sessionId, totalChapters, targetIdx, parsedBits) {
      const canvas = getCanvas();
      if (!canvas) return;
      state.mountGen += 1;
      state.navGen += 1;
      const gen = state.mountGen;
      state.sessionId = sessionId;
      state.mode = 'continuous';
      state.playingChapterIdx = targetIdx;
      resetHydrationState(targetIdx);
      state.suppressObserverUntil = performance.now() + 1200;

      const frag = document.createDocumentFragment();
      for (let i = 0; i < totalChapters; i++) {
        const sec = document.createElement('section');
        sec.id = 'chapter-' + i;
        sec.dataset.chapter = String(i);
        sec.dataset.parsed = (parsedBits && parsedBits.charAt(i) === '1') ? '1' : '0';
        sec.dataset.hydrated = '0';
        sec.className = 'reader-section';
        sec.style.minHeight = '420px';
        frag.appendChild(sec);
      }
      canvas.replaceChildren(frag);
      state.sections = canvas.querySelectorAll('.reader-section');

      // Phase 1: hydrate only the immediate viewport [targetIdx-1 .. targetIdx+2] for instant paint,
      // then snap to targetIdx and lazily fill the surrounding buffer anchored to targetIdx.
      const p = hydrateWindowAround(targetIdx, 1, 2, -1).then(() => {
        if (gen !== state.mountGen) return;
        const snap = () => {
          if (gen !== state.mountGen) return;
          state.suppressObserverUntil = performance.now() + 600;
          if (targetIdx > 0) {
            const sec = document.getElementById('chapter-' + targetIdx);
            if (sec) sec.scrollIntoView({ block: 'start', behavior: 'auto' });
          } else {
            window.scrollTo({ top: 0, behavior: 'auto' });
          }
        };
        snap();
        requestAnimationFrame(() => {
          snap();
          setTimeout(() => {
            if (gen === state.mountGen) hydrateWindowAround(targetIdx, HYDRATE_BACK, HYDRATE_AHEAD, targetIdx);
          }, 80);
        });
      });
      state.pendingMountPromise = p;
    },

    mountSinglePage(sessionId, chapterIdx) {
      const canvas = getCanvas();
      if (!canvas) return;
      state.mountGen += 1;
      const gen = state.mountGen;
      state.sessionId = sessionId;
      state.mode = 'page';
      state.playingChapterIdx = chapterIdx;
      state.sections = null;
      resetHydrationState(chapterIdx);

      const p = (async () => {
        try {
          const data = await fetchChaptersJson(sessionId, [chapterIdx], gen);
          if (!data) return;
          const entry = data[String(chapterIdx)];
          if (entry && typeof entry.html === 'string') {
            const sec = document.createElement('section');
            sec.id = 'chapter-' + chapterIdx;
            sec.dataset.chapter = String(chapterIdx);
            sec.dataset.parsed = entry.parsed ? '1' : '0';
            sec.dataset.hydrated = '1';
            sec.className = 'reader-section';
            sec.innerHTML = entry.html;
            canvas.replaceChildren(sec);
            enhanceContent(sec, chapterIdx);
            window.scrollTo({ top: 0, behavior: 'auto' });
          }
        } catch (e) {}
      })();
      state.pendingMountPromise = p;
    },

    setCanvasHtml(htmlStr) {
      const canvas = getCanvas();
      if (!canvas) return;
      state.mountGen += 1;
      state.pendingMountPromise = null;
      state.mode = 'page';
      state.sections = null;
      resetHydrationState(null);
      canvas.innerHTML = htmlStr || '';
      enhanceContent(canvas, null);
    },

    clearCanvas() {
      state.mountGen += 1;
      state.navGen += 1;
      state.pendingMountPromise = null;
      state.sessionId = '';
      state.mode = 'none';
      state.sections = null;
      state.highlightsByChapter.clear();
      resetHydrationState(null);
      setHighlight(null, null, false);
      const canvas = getCanvas();
      if (canvas) canvas.innerHTML = '';
    },

    notifyPageParsed(chapterIdx) {
      state.requestedChapters.delete(chapterIdx);
      if (state.mode !== 'continuous' || !state.sections) return;
      const sec = state.sections[chapterIdx];
      if (!sec) return;
      sec.dataset.parsed = '1';
      const center = state.lastReportedChapter !== null ? state.lastReportedChapter : (state.playingChapterIdx || 0);
      if (
        state.hydratedSet.has(chapterIdx) ||
        state.inflightHydrate.has(chapterIdx) ||
        Math.abs(chapterIdx - center) <= HYDRATE_AHEAD + 2
      ) {
        // When the current target/active page finishes parsing, pin it as the scroll anchor so
        // expanding its placeholder height never scrolls it off-screen above the next page.
        fetchAndHydrate([chapterIdx], null, true, chapterIdx === center ? chapterIdx : undefined);
      }
    },

    notifyPageFailed(chapterIdx) {
      state.requestedChapters.delete(chapterIdx);
    },

    applyHighlights(list) {
      state.highlightsByChapter.clear();
      if (Array.isArray(list)) {
        for (let i = 0; i < list.length; i++) {
          const hl = list[i];
          if (!hl || typeof hl.chapter_idx !== 'number') continue;
          let bucket = state.highlightsByChapter.get(hl.chapter_idx);
          if (!bucket) {
            bucket = [];
            state.highlightsByChapter.set(hl.chapter_idx, bucket);
          }
          bucket.push(hl);
        }
      }
      const canvas = getCanvas();
      if (!canvas) return;
      canvas.querySelectorAll('.w.hl-mark').forEach((el) => {
        el.classList.remove('hl-mark', 'hl-amber', 'hl-green', 'hl-blue', 'hl-pink');
      });
      paintHighlightsIn(canvas, null);
    },

    setProgress(pct) {
      if (!cachedProgressBar || !cachedProgressBar.isConnected) {
        cachedProgressBar = document.querySelector('.reading-progress-fill');
      }
      if (cachedProgressBar) cachedProgressBar.style.width = Math.max(0, Math.min(100, Number(pct) || 0)).toFixed(2) + '%';
    },

    downloadTextFile(filename, content) {
      try {
        const blob = new Blob([content || ''], { type: 'text/markdown;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        triggerDownload(url, filename || 'notes.md');
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch (e) {}
    },

    downloadUrl(url) {
      try {
        triggerDownload(url, '');
      } catch (e) {}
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

    applyTheme(theme) {
      document.documentElement.setAttribute('data-theme', theme);
    },

    applyTypographyBundle(fontCss, fontSizePx, maxWidth, lineHeight, textAlign, followStyle, assistOpts) {
      this.applyTypography(fontCss, fontSizePx, maxWidth, lineHeight, textAlign);
      this.setTtsFollowStyle(followStyle);
      this.applyReadingAssist(assistOpts);
    },

    applyTypography(fontCss, fontSizePx, maxWidth, lineHeight, textAlign) {
      const root = document.documentElement.style;
      root.setProperty('--reader-font-family', fontCss);
      root.setProperty('--reader-font-size', fontSizePx + 'px');
      if (maxWidth) root.setProperty('--reader-max-width', maxWidth);
      if (lineHeight) root.setProperty('--reader-line-height', String(lineHeight));
      if (textAlign) root.setProperty('--reader-text-align', textAlign);
    },

    setTtsFollowStyle(style) {
      const next = style || 'para-reveal';
      if (state.ttsFollowStyle === next) return;
      const curCh = state.activeChapterIdx;
      const curWid = state.activeWordId;
      clearTtsFollow();
      state.activeChapterIdx = null;
      state.activeWordId = null;
      state.activeWordEl = null;
      state.ttsFollowStyle = next;
      const audio = getAudio();
      if (curCh !== null && curWid !== null && audio && !audio.paused && !audio.ended) {
        setHighlight(curCh, curWid, false);
      }
    },

    applyReadingAssist(opts) {
      const o = opts || {};
      const root = document.documentElement.style;
      if (typeof o.letterSpacing === 'number') {
        root.setProperty('--reader-letter-spacing', o.letterSpacing.toFixed(3) + 'em');
      }
      if (typeof o.wordSpacing === 'number') {
        root.setProperty('--reader-word-spacing', o.wordSpacing.toFixed(3) + 'em');
      }
      setCursorRulerEnabled(Boolean(o.cursorRuler));
      if (typeof o.colorOverlay === 'string') {
        state.colorOverlay = o.colorOverlay;
        applyColorOverlay(o.colorOverlay);
      }
      if (typeof o.textContrast === 'string') {
        const pct = o.textContrast === 'muted' ? '68%' : (o.textContrast === 'soft' ? '82%' : '100%');
        root.setProperty('--reader-text-pct', pct);
      }
      if (typeof o.revealDim === 'string') {
        const op = o.revealDim === 'strong' ? '0.20' : (o.revealDim === 'subtle' ? '0.52' : '0.34');
        root.setProperty('--reader-pending-opacity', op);
      }
      if (typeof o.dimImages === 'boolean') {
        document.body.classList.toggle('dim-images', o.dimImages);
      }
      if (typeof o.warmth === 'number') {
        state.warmth = o.warmth;
        applyWarmthOverlay(o.warmth);
      }
      const wantBionic = Boolean(o.bionic);
      if (wantBionic !== state.bionicReading) {
        state.bionicReading = wantBionic;
        const canvas = getCanvas();
        if (canvas) {
          if (wantBionic) applyBionicToRoot(canvas);
          else clearBionicFromRoot(canvas);
        }
      }
    },

    setInLibrary(inLib) {
      state.inLibrary = Boolean(inLib);
      if (state.inLibrary) {
        onCursorRulerLeave();
        hideTtsLineRuler();
        if (colorOverlayEl) colorOverlayEl.style.display = 'none';
        if (warmthOverlayEl) warmthOverlayEl.style.display = 'none';
      } else {
        if (state.colorOverlay) applyColorOverlay(state.colorOverlay);
        if (state.warmth) applyWarmthOverlay(state.warmth);
      }
    },

    focusSearchInput() {
      focusInput('.book-search-input input');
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

  function checkVisibleUnparsed(isTrailing) {
    if (performance.now() < state.suppressObserverUntil) return;
    if (!state.sections || !state.sections.length) return;
    const sections = state.sections;
    const n = sections.length;

    const vh = window.innerHeight || document.documentElement.clientHeight;
    const margin = 900;
    const lo = findFirstSectionAtY(vh * 0.30);
    if (lo < 0) return;
    const center = vh / 2;
    const activeSec = sections[lo];
    const activeIdx = parseInt(activeSec.dataset.chapter, 10);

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

    if (!Number.isNaN(activeIdx) && activeIdx !== state.lastReportedChapter) {
      state.lastReportedChapter = activeIdx;
      emit('chapter-active', { chapter_idx: activeIdx });
    }
    hydrateWindowAround(lo, HYDRATE_BACK, HYDRATE_AHEAD);
    if (isTrailing) evictFarSections(lo);
    if (bestUnparsedIdx !== null) {
      state.requestedChapters.add(bestUnparsedIdx);
      emit('chapter-visible', { chapter_idx: bestUnparsedIdx });
    }
  }

  // Throttled + trailing scroll check: updates active page and unparsed lookahead.
  let lastScrollCheck = 0;
  window.addEventListener('scroll', function() {
    hideExplainBtn();
    if (state.inLibrary || !state.sections || !state.sections.length) return;
    const now = performance.now();
    if (now - lastScrollCheck >= 150) {
      lastScrollCheck = now;
      checkVisibleUnparsed(false);
    }
    if (state.scrollCheckTimer) clearTimeout(state.scrollCheckTimer);
    state.scrollCheckTimer = setTimeout(function() {
      state.scrollCheckTimer = null;
      lastScrollCheck = performance.now();
      checkVisibleUnparsed(true);
    }, 150);
  }, { passive: true });

  function paintHighlightsList(root, list) {
    if (!list || !list.length) return;
    for (let i = 0; i < list.length; i++) {
      const hl = list[i];
      if (typeof hl.start_wid !== 'number' || typeof hl.end_wid !== 'number') continue;
      const colorCls = 'hl-' + (hl.color || 'amber');
      for (let w = hl.start_wid; w <= hl.end_wid; w++) {
        const el = document.getElementById('w' + hl.chapter_idx + '-' + w);
        if (el && root.contains(el)) el.classList.add('hl-mark', colorCls);
      }
    }
  }

  function paintHighlightsIn(root, onlyChapterIdx) {
    if (!root || !state.highlightsByChapter.size) return;
    if (onlyChapterIdx !== null) {
      paintHighlightsList(root, state.highlightsByChapter.get(onlyChapterIdx));
      return;
    }
    if (state.mode === 'continuous' && state.hydratedSet.size) {
      state.hydratedSet.forEach((chIdx) => {
        paintHighlightsList(root, state.highlightsByChapter.get(chIdx));
      });
      return;
    }
    if (state.mode === 'page') {
      paintHighlightsList(root, state.highlightsByChapter.get(state.playingChapterIdx));
      return;
    }
    state.highlightsByChapter.forEach((list) => paintHighlightsList(root, list));
  }

  function parseWordSpanId(el) {
    if (!el || !el.id || el.id.charAt(0) !== 'w') return null;
    const dash = el.id.indexOf('-');
    if (dash <= 1) return null;
    const ch = parseInt(el.id.slice(1, dash), 10);
    const wid = parseInt(el.id.slice(dash + 1), 10);
    return (!Number.isNaN(ch) && !Number.isNaN(wid)) ? { ch, wid } : null;
  }

  function closestWordSpan(node) {
    const el = node && (node.nodeType === 1 ? node : node.parentElement);
    return (el && el.closest) ? el.closest('.w') : null;
  }

  function getSelectionWordRange(range) {
    if (!range) return null;
    // Fast O(1) boundary lookup when both endpoints lie inside .w spans (99% of user selections).
    const startW = closestWordSpan(range.startContainer);
    const endW = closestWordSpan(range.endContainer);
    if (startW && endW) {
      const p1 = parseWordSpanId(startW);
      const p2 = parseWordSpanId(endW);
      if (p1 && p2 && p1.ch === p2.ch) {
        return { chapter_idx: p1.ch, start_wid: Math.min(p1.wid, p2.wid), end_wid: Math.max(p1.wid, p2.wid) };
      }
    }
    const root = range.commonAncestorContainer.nodeType === 1
      ? range.commonAncestorContainer
      : range.commonAncestorContainer.parentElement;
    if (!root) return null;
    const spans = root.querySelectorAll ? root.querySelectorAll('.w') : [];
    let first = null;
    let last = null;
    for (let i = 0; i < spans.length; i++) {
      if (!range.intersectsNode(spans[i])) continue;
      const p = parseWordSpanId(spans[i]);
      if (!p) continue;
      if (!first) first = p;
      if (p.ch === first.ch) last = p;
    }
    return (first && last) ? { chapter_idx: first.ch, start_wid: first.wid, end_wid: last.wid } : null;
  }

  const COPY_ICON_SVG = '<svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  const CHECK_ICON_SVG = '<svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
  const HIGHLIGHT_ICON_SVG = '<svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m9 11-6 6v3h9l3-3"/><path d="m22 12-4.6 4.6a2 2 0 0 1-2.8 0l-5.2-5.2a2 2 0 0 1 0-2.8L14 4"/></svg>';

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
    el.appendChild(btn);
  }

  // Floating "Copy | Explain" pill for text selection.
  let explainBtn = null;
  let pendingLookup = null;

  function hideExplainBtn() {
    if (explainBtn && explainBtn.style.display !== 'none') explainBtn.style.display = 'none';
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

    const hlBtn = document.createElement('button');
    hlBtn.type = 'button';
    hlBtn.className = 'selection-pill-btn';
    hlBtn.innerHTML = HIGHLIGHT_ICON_SVG + '<span>Highlight</span>';
    hlBtn.addEventListener('click', function(ev) {
      ev.preventDefault();
      ev.stopPropagation();
      if (pendingLookup) {
        const payload = {
          text: pendingLookup.text,
          chapter_idx: pendingLookup.chapter_idx,
          start_wid: pendingLookup.start_wid,
          end_wid: pendingLookup.end_wid,
          color: 'amber',
        };
        if (typeof payload.chapter_idx === 'number' && typeof payload.start_wid === 'number') {
          let bucket = state.highlightsByChapter.get(payload.chapter_idx);
          if (!bucket) {
            bucket = [];
            state.highlightsByChapter.set(payload.chapter_idx, bucket);
          }
          bucket.push(payload);
          paintHighlightsIn(getCanvas(), payload.chapter_idx);
        }
        emit('add-highlight', payload);
      }
      hideExplainBtn();
      try { window.getSelection().removeAllRanges(); } catch (e) {}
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
      if (pendingLookup) emit('lookup-request', pendingLookup);
      hideExplainBtn();
      try { window.getSelection().removeAllRanges(); } catch (e) {}
    });

    explainBtn.appendChild(hlBtn);
    explainBtn.appendChild(copyBtn);
    explainBtn.appendChild(expBtn);
    document.body.appendChild(explainBtn);
    return explainBtn;
  }

  function collectChainedBlockText(box) {
    if (!box) return '';
    // Walk back to the chain head so Explain / Copy from any segment sees the full multi-page block.
    let head = box;
    const seenBack = new Set();
    while (head && head.dataset && head.dataset.contPrevIdx && !seenBack.has(head)) {
      seenBack.add(head);
      const prevSec = document.getElementById('chapter-' + head.dataset.contPrevIdx);
      if (!prevSec) break;
      const prevEl = prevSec.querySelector(head.tagName.toLowerCase() + '.is-continued-next');
      if (!prevEl) break;
      head = prevEl;
    }
    const parts = [];
    let cur = head;
    const visited = new Set();
    while (cur && !visited.has(cur)) {
      visited.add(cur);
      if (cur.tagName === 'PRE') {
        const codeEl = cur.querySelector('code');
        parts.push((codeEl ? (codeEl.textContent || '') : (cur.textContent || '')).replace(/^\n+|\n+$/g, ''));
      } else {
        parts.push((cur.innerText || cur.textContent || '').trim());
      }
      const nextIdx = cur.dataset && cur.dataset.contNextIdx;
      if (!nextIdx) break;
      const nextSec = document.getElementById('chapter-' + nextIdx);
      if (!nextSec) break;
      cur = nextSec.querySelector(cur.tagName.toLowerCase() + '.is-continued-from-prev');
    }
    if (head.tagName === 'PRE') return parts.join('\n');
    if (head.tagName === 'P') {
      return parts.reduce((acc, part) => {
        if (!acc) return part;
        return /[A-Za-z]-$/.test(acc) ? acc.slice(0, -1) + part : acc + ' ' + part;
      }, '');
    }
    return parts.join('\n\n');
  }

  function getBlockContext(node) {
    const el = (node && node.nodeType === 1) ? node : (node ? node.parentElement : null);
    if (!el) return '';
    const block = el.closest('p, li, blockquote, pre, h1, h2, h3, h4, figcaption, td, th, dt, dd, .toc-row-item, .idx-entry');
    if (!block) return '';
    if (block.classList.contains('is-continued-next') || block.classList.contains('is-continued-from-prev')) {
      return collectChainedBlockText(block);
    }
    return (block.innerText || block.textContent || '').trim();
  }

  document.addEventListener('mouseup', function(e) {
    if (state.inLibrary || e.detail === 2) return;
    if (explainBtn && explainBtn.contains(e.target)) return;
    if (e.target && e.target.closest && !e.target.closest('.reader-canvas')) {
      hideExplainBtn();
      return;
    }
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
      const startEl = range.startContainer.nodeType === 1
        ? range.startContainer
        : range.startContainer.parentElement;
      const wRange = getSelectionWordRange(range);
      const secEl = anchorEl.closest('.reader-section') || (startEl && startEl.closest ? startEl.closest('.reader-section') : null);
      const fallbackCh = secEl ? parseInt(secEl.dataset.chapter, 10) : null;
      const ctxText = getBlockContext(anchorEl) || getBlockContext(startEl);
      pendingLookup = {
        text: text,
        context: ctxText,
        chapter_idx: wRange ? wRange.chapter_idx : (Number.isNaN(fallbackCh) ? null : fallbackCh),
        start_wid: wRange ? wRange.start_wid : null,
        end_wid: wRange ? wRange.end_wid : null,
      };
      const btn = ensureExplainBtn();
      const pillW = 148;
      const left = Math.max(12, Math.min(window.innerWidth - pillW - 12, rect.left + rect.width / 2 - pillW / 2));
      const top = Math.max(60, rect.top - 38);
      btn.style.left = left + 'px';
      btn.style.top = top + 'px';
      btn.style.display = 'inline-flex';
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

  // Double-click: reset sidebar/PDF resizer handles, or instant word definition inside .reader-canvas.
  document.addEventListener('dblclick', function(e) {
    const el = e.target && e.target.closest ? e.target : null;
    if (!el) return;
    const sbHandle = el.closest('.sidebar-resizer');
    if (sbHandle) {
      const ctx = getSidebarContext(sbHandle);
      if (ctx) {
        applySidebarWidth(ctx, 320);
        emit('sidebar-resize', { width: 320 });
      }
      return;
    }
    if (el.closest('.pdf-resizer')) {
      applyPdfWidth(document.querySelector('.pdf-preview-card'), 32);
      emit('pdf-preview-resize', { width_vw: 32 });
      return;
    }
    const target = el.closest('.w');
    if (!target || !target.closest('.reader-canvas')) return;
    cancelPendingWordClick();
    hideExplainBtn();
    const sel = window.getSelection ? window.getSelection().toString().trim() : '';
    const word = sel || (target.textContent || '').trim();
    if (word) emit('lookup-request', { text: word, context: getBlockContext(target) });
  });

  // Single delegated click handler: copy buttons, file picker, image lightbox, TOC/Index jumps, and .w word seeking.
  document.addEventListener('click', function(e) {
    const el = e.target && e.target.closest ? e.target : null;
    if (!el) return;
    const copyBtn = el.closest('.block-copy-btn');
    if (copyBtn) {
      const box = copyBtn.parentElement;
      if (box) {
        e.preventDefault();
        e.stopPropagation();
        const txt = collectChainedBlockText(box);
        copyToClipboard(txt).then((ok) => {
          if (!ok) return;
          copyBtn.classList.add('is-copied');
          copyBtn.innerHTML = CHECK_ICON_SVG;
          setTimeout(() => {
            copyBtn.classList.remove('is-copied');
            copyBtn.innerHTML = COPY_ICON_SVG;
          }, 1400);
        });
      }
      return;
    }
    const uploader = el.closest('.compact-upload');
    if (uploader) {
      if (!el.closest('.q-uploader__input, .q-btn')) {
        const fileInput = uploader.querySelector('input[type="file"]');
        if (fileInput) fileInput.click();
      }
      return;
    }
    const img = el.closest('.reader-figure img, .pdf-preview-img');
    if (img && img.src) {
      e.preventDefault();
      openLightbox(img);
      return;
    }
    const jumpEl = el.closest('[data-jump-page]');
    if (jumpEl && jumpEl.closest('.reader-canvas')) {
      if (wasDragSelect) return;
      const sel = window.getSelection ? window.getSelection().toString().trim() : '';
      if (sel) return;
      const targetIdx = parseInt(jumpEl.dataset.jumpPage, 10);
      if (!Number.isNaN(targetIdx)) {
        e.preventDefault();
        e.stopPropagation();
        emit('jump-page', { chapter_idx: targetIdx });
      }
      return;
    }
    const target = el.closest('.w');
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
      if (word) emit('lookup-request', { text: word, context: getBlockContext(target) });
      return;
    }
    const parsed = parseWordSpanId(target);
    if (parsed) {
      const ae = document.activeElement;
      if (ae && ae !== document.body && typeof ae.blur === 'function') {
        const aeTag = (ae.tagName || '').toLowerCase();
        if (aeTag === 'button' || aeTag === 'a' || ae.getAttribute('role') === 'button') {
          ae.blur();
        }
      }
      cancelPendingWordClick();
      wordClickTimer = setTimeout(function() {
        wordClickTimer = null;
        const activeSel = window.getSelection ? window.getSelection().toString().trim() : '';
        if (activeSel) return;
        emit('word-click', { chapter_idx: parsed.ch, word_id: parsed.wid });
      }, 180);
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
    if (!rawCodeMap.has(codeEl)) rawCodeMap.set(codeEl, raw);
    if (!raw || raw.length > 20000) return;
    const pre = codeEl.parentElement;
    if (pre && !origLangMap.has(pre)) {
      origLangMap.set(pre, pre.getAttribute('data-lang') || '');
    }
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

  // --- Cross-Page Continuation Stitching (Code Blocks, Callouts & Mid-Sentence Prose in Continuous PDF Mode) ---
  const CALLOUT_CLASSES = ['callout-note', 'callout-tip', 'callout-warning', 'callout-exercise'];
  const CALLOUT_START_RE = /^(?:note|tip|pro\s+tip|hint|warning|caution|important|info|danger|try\s+it|exercise|summary|key\s+takeaway)\b/i;
  const SENT_END_RE = /[.!?:\u2026]["”’')\]]*$/;
  const LIST_START_RE = /^(?:(?:\([a-z0-9]+\)|[a-z0-9]+[.)])\s|[•▪▸◦‣\-*]\s)/i;

  function shiftCodeLines(raw, spaces) {
    if (!spaces) return raw;
    const pad = ' '.repeat(spaces);
    return raw.split('\n').map((ln) => (ln.trim() ? pad + ln : ln)).join('\n');
  }

  function scanUnclosedBrackets(src) {
    const stack = [];
    const lines = src.split('\n');
    let inStr = null; // "'", '"', '`', '"""', "'''"
    let inBlockCmt = false;
    const openToClose = { '(': ')', '[': ']', '{': '}' };
    const closeToOpen = { ')': '(', ']': '[', '}': '{' };
    for (let li = 0; li < lines.length; li++) {
      const ln = lines[li];
      const indent = ln.length - ln.trimStart().length;
      for (let i = 0; i < ln.length; i++) {
        const c = ln[i];
        const tri = ln.slice(i, i + 3);
        const two = ln.slice(i, i + 2);
        if (inBlockCmt) {
          if (two === '*/') { inBlockCmt = false; i++; }
          continue;
        }
        if (inStr) {
          if (c === '\\') { i++; continue; }
          if (inStr.length === 3) {
            if (tri === inStr) { inStr = null; i += 2; }
          } else if (c === inStr) {
            inStr = null;
          }
          continue;
        }
        if (c === '#' || two === '//') break;
        if (two === '/*') { inBlockCmt = true; i++; continue; }
        if (tri === '"""' || tri === "'''") { inStr = tri; i += 2; continue; }
        if (c === '"' || c === "'" || c === '`') { inStr = c; continue; }
        if (openToClose[c]) {
          stack.push({ ch: c, close: openToClose[c], indent });
        } else if (closeToOpen[c]) {
          for (let k = stack.length - 1; k >= 0; k--) {
            if (stack[k].ch === closeToOpen[c]) {
              stack.length = k;
              break;
            }
          }
        }
      }
      if (inStr && inStr.length === 1 && inStr !== '`') inStr = null;
    }
    return stack;
  }

  function computeContinuationIndent(prevCode, nextCode) {
    const nextLines = nextCode.split('\n').filter((ln) => ln.trim().length > 0);
    if (!nextLines.length) return 0;
    let minIndentB = Infinity;
    for (let i = 0; i < nextLines.length; i++) {
      const ind = nextLines[i].length - nextLines[i].trimStart().length;
      if (ind < minIndentB) minIndentB = ind;
    }
    if (minIndentB > 0) return 0;

    const stack = scanUnclosedBrackets(prevCode);
    if (stack.length > 0) {
      const top = stack[stack.length - 1];
      for (let i = 0; i < nextLines.length; i++) {
        const trimmed = nextLines[i].trimStart();
        const firstCh = trimmed.charAt(0);
        if (firstCh === ')' || firstCh === ']' || firstCh === '}') {
          for (let k = stack.length - 1; k >= 0; k--) {
            if (stack[k].close === firstCh) {
              const closeInd = nextLines[i].length - trimmed.length;
              return closeInd < stack[k].indent ? Math.min(20, stack[k].indent - closeInd) : 0;
            }
          }
        }
      }
      return Math.min(16, top.indent + 4);
    }

    const prevLines = prevCode.split('\n').filter((ln) => ln.trim().length > 0);
    if (!prevLines.length) return 0;
    const lastPrev = prevLines[prevLines.length - 1];
    const lastIndentA = lastPrev.length - lastPrev.trimStart().length;
    if (lastIndentA < 2) return 0;
    const firstNextTrim = nextLines[0].trimStart();
    if (/^(?:def\s|async\s+def\s|class\s|import\s|from\s|@|#)/.test(firstNextTrim)) return 0;

    if (/^(?:elif\b|else\s*:|except\b|finally\s*:)/.test(firstNextTrim)) {
      for (let i = prevLines.length - 1; i >= 0; i--) {
        const t = prevLines[i].trimStart();
        if (/^(?:if\b|for\b|while\b|try\s*:)/.test(t)) {
          return Math.min(16, prevLines[i].length - t.length);
        }
      }
      return Math.max(0, lastIndentA - 4);
    }
    const hasTopLevelBodyStmt = nextLines.some((ln) => {
      const ind = ln.length - ln.trimStart().length;
      return ind === 0 && /^(?:return\b|yield\b|elif\b|else\s*:|except\b|finally\s*:)/.test(ln);
    });
    if (hasTopLevelBodyStmt) {
      for (let i = prevLines.length - 1; i >= 0; i--) {
        const t = prevLines[i].trimStart();
        if (/^(?:async\s+)?def\s/.test(t)) {
          return Math.min(16, (prevLines[i].length - t.length) + 4);
        }
      }
      return Math.min(16, lastIndentA);
    }
    return 0;
  }

  function applyCodeContinuationState(preEl, targetLang, shift) {
    const codeEl = preEl.querySelector('code');
    if (!codeEl) return;
    if (!rawCodeMap.has(codeEl)) rawCodeMap.set(codeEl, codeEl.textContent || '');
    if (!origLangMap.has(preEl)) origLangMap.set(preEl, preEl.getAttribute('data-lang') || '');
    const curLang = preEl.getAttribute('data-lang') || '';
    const curShift = parseInt(codeEl.dataset.appliedShift || '0', 10);
    if (curLang === targetLang && curShift === shift) return;
    if (targetLang) preEl.setAttribute('data-lang', targetLang);
    else preEl.removeAttribute('data-lang');
    codeEl.textContent = shiftCodeLines(rawCodeMap.get(codeEl) || '', shift);
    codeEl.dataset.appliedShift = String(shift);
    codeEl.dataset.hl = '0';
    highlightCodeBlock(codeEl);
  }

  function unwrapCodePre(el, allowTitledWrap) {
    if (!el) return null;
    if (el.tagName === 'PRE') return el;
    if (allowTitledWrap && el.classList.contains('code-block-wrap')) return el.querySelector('pre');
    return null;
  }

  function getSectionContentEdges(sec) {
    const kids = sec.children;
    let firstEl = null;
    let lastEl = null;
    for (let i = 0; i < kids.length; i++) {
      const c = kids[i];
      if (
        c.classList.contains('reader-chapter-title') ||
        c.classList.contains('parse-source-row') ||
        c.classList.contains('reader-placeholder') ||
        (c.tagName === 'P' && !(c.textContent || '').trim() && !c.querySelector('img, svg'))
      ) {
        continue;
      }
      if (!firstEl) firstEl = c;
      lastEl = c;
    }
    return { firstEl, lastEl };
  }

  function getCalloutClass(bq) {
    for (let i = 0; i < CALLOUT_CLASSES.length; i++) {
      if (bq.classList.contains(CALLOUT_CLASSES[i])) return CALLOUT_CLASSES[i];
    }
    return '';
  }

  function collectAffectedStitchIndices(affectedIndices) {
    if (!affectedIndices || !affectedIndices.length) return [];
    const target = new Set();
    const queue = [];
    const enqueue = (idx) => {
      if (state.hydratedSet.has(idx) && !target.has(idx)) {
        target.add(idx);
        queue.push(idx);
      }
    };
    for (let i = 0; i < affectedIndices.length; i++) {
      const idx = affectedIndices[i];
      enqueue(idx - 1);
      enqueue(idx);
      enqueue(idx + 1);
    }
    // Expand along any existing continuation links so multi-page chains stay completely consistent.
    while (queue.length) {
      const idx = queue.pop();
      const sec = document.getElementById('chapter-' + idx);
      if (!sec) continue;
      if (
        sec.classList.contains('has-cont-prev-code') ||
        sec.classList.contains('has-cont-prev-quote') ||
        sec.classList.contains('has-cont-prev-prose')
      ) {
        enqueue(idx - 1);
      }
      if (
        sec.classList.contains('has-cont-next-code') ||
        sec.classList.contains('has-cont-next-quote') ||
        sec.classList.contains('has-cont-next-prose')
      ) {
        enqueue(idx + 1);
      }
    }
    return Array.from(target).sort((a, b) => a - b);
  }

  function stitchCrossPageBlocks(affectedIndices) {
    const canvas = getCanvas();
    if (!canvas || state.mode !== 'continuous' || !canvas.classList.contains('is-pdf')) return;
    if (!state.hydratedSet.size) return;

    const indices = collectAffectedStitchIndices(affectedIndices);
    if (!indices.length) return;
    const secMap = new Map();
    const edgeMap = new Map();
    const touchedPres = new Set();
    const touchedQuotes = new Set();

    // 1. Reset transient continuation markers on affected hydrated sections and their connected neighbours.
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      const sec = document.getElementById('chapter-' + idx);
      if (!sec || sec.dataset.hydrated !== '1') continue;
      sec.classList.remove(...SECTION_CONT_CLASSES);
      const prevMarked = sec.querySelectorAll('.is-continued-next, .is-continued-from-prev');
      for (let j = 0; j < prevMarked.length; j++) {
        const el = prevMarked[j];
        el.classList.remove('is-continued-next', 'is-continued-from-prev');
        delete el.dataset.contNextIdx;
        delete el.dataset.contPrevIdx;
        if (el.tagName === 'PRE') touchedPres.add(el);
        if (el.tagName === 'BLOCKQUOTE') touchedQuotes.add(el);
        const btn = el.querySelector(':scope > .block-copy-btn');
        if (btn) btn.title = 'Copy';
      }
      if (sec.dataset.parsed === '1') {
        secMap.set(idx, sec);
        edgeMap.set(idx, getSectionContentEdges(sec));
      }
    }

    // Track chained state across 2, 3, or N consecutive pages.
    const chainCodeByEl = new Map();
    const chainHeadByEl = new Map();
    const chainEndPageByHead = new Map();
    const stitchedPres = new Set();
    const stitchedQuotes = new Set();

    // 2. Stitch adjacent hydrated, parsed PDF sections in ascending page order.
    for (let i = 0; i < indices.length; i++) {
      const idxA = indices[i];
      const idxB = idxA + 1;
      const secA = secMap.get(idxA);
      const secB = secMap.get(idxB);
      if (!secA || !secB) continue;
      const edgesA = edgeMap.get(idxA);
      const edgesB = edgeMap.get(idxB);
      if (!edgesA.lastEl || !edgesB.firstEl) continue;

      const lastPreA = unwrapCodePre(edgesA.lastEl, true);
      const firstPreB = unwrapCodePre(edgesB.firstEl, false);
      const lastA = edgesA.lastEl;
      const firstB = edgesB.firstEl;

      // Case A: Split code block (<pre> -> bare <pre> without a new listing title)
      if (lastPreA && firstPreB) {
        if (touchedPres.has(lastPreA) && !stitchedPres.has(lastPreA)) {
          const origLangA = origLangMap.has(lastPreA) ? origLangMap.get(lastPreA) : (lastPreA.getAttribute('data-lang') || '');
          applyCodeContinuationState(lastPreA, origLangA, 0);
        }
        const langA = lastPreA.getAttribute('data-lang') || '';
        const origLangB = origLangMap.has(firstPreB) ? origLangMap.get(firstPreB) : (firstPreB.getAttribute('data-lang') || '');
        const cA = langA.toLowerCase().trim();
        const cB = origLangB.toLowerCase().trim();
        if (!cA || !cB || cA === cB) {
          const effLang = langA || origLangB;
          if (!langA && effLang) {
            applyCodeContinuationState(lastPreA, effLang, 0);
          }
          const codeElA = lastPreA.querySelector('code');
          const codeElB = firstPreB.querySelector('code');
          const prevAccum = chainCodeByEl.get(lastPreA) || (codeElA ? (codeElA.textContent || '') : '');
          const rawB = codeElB
            ? (rawCodeMap.has(codeElB) ? rawCodeMap.get(codeElB) : (codeElB.textContent || ''))
            : '';
          const shift = computeContinuationIndent(prevAccum, rawB);
          applyCodeContinuationState(firstPreB, effLang, shift);
          stitchedPres.add(firstPreB);

          secA.classList.add('has-cont-next-code');
          secB.classList.add('has-cont-prev-code');
          lastPreA.classList.add('is-continued-next');
          firstPreB.classList.add('is-continued-from-prev');
          lastPreA.dataset.contNextIdx = String(idxB);
          firstPreB.dataset.contPrevIdx = String(idxA);

          const shiftedB = shiftCodeLines(rawB, shift);
          chainCodeByEl.set(firstPreB, prevAccum + '\n' + shiftedB);
          const head = chainHeadByEl.get(lastPreA) || lastPreA;
          chainHeadByEl.set(firstPreB, head);
          chainEndPageByHead.set(head, { start: (chainEndPageByHead.get(head) || { start: idxA + 1 }).start, end: idxB + 1, kind: 'code block' });
          continue;
        }
      }

      // Case B: Split callout / blockquote card
      if (lastA && lastA.tagName === 'BLOCKQUOTE' && firstB.tagName === 'BLOCKQUOTE') {
        if (touchedQuotes.has(lastA) && !stitchedQuotes.has(lastA) && lastA.dataset.origCallout !== undefined) {
          lastA.classList.remove(...CALLOUT_CLASSES);
          if (lastA.dataset.origCallout) lastA.classList.add(lastA.dataset.origCallout);
        }
        const clsA = getCalloutClass(lastA);
        const origClsB = firstB.dataset.origCallout !== undefined ? firstB.dataset.origCallout : getCalloutClass(firstB);
        if (firstB.dataset.origCallout === undefined) firstB.dataset.origCallout = origClsB;
        const firstChildB = firstB.querySelector('h1, h2, h3, h4, p');
        const firstTxtB = firstChildB ? (firstChildB.textContent || '').trim() : '';
        const startsNewTitledCallout = Boolean(firstTxtB && CALLOUT_START_RE.test(firstTxtB) && firstTxtB.length <= 40);
        if (!startsNewTitledCallout && (!origClsB || !clsA || origClsB === clsA)) {
          const effCls = clsA || origClsB;
          if (effCls && !firstB.classList.contains(effCls)) firstB.classList.add(effCls);
          stitchedQuotes.add(firstB);

          secA.classList.add('has-cont-next-quote');
          secB.classList.add('has-cont-prev-quote');
          secB.classList.add(effCls ? ('cont-quote-' + effCls.replace('callout-', '')) : 'cont-quote-plain');
          lastA.classList.add('is-continued-next');
          firstB.classList.add('is-continued-from-prev');
          lastA.dataset.contNextIdx = String(idxB);
          firstB.dataset.contPrevIdx = String(idxA);

          const head = chainHeadByEl.get(lastA) || lastA;
          chainHeadByEl.set(firstB, head);
          chainEndPageByHead.set(head, { start: (chainEndPageByHead.get(head) || { start: idxA + 1 }).start, end: idxB + 1, kind: 'callout' });
          continue;
        }
      }

      // Case C: Mid-sentence prose paragraph split across page boundary
      if (lastA && lastA.tagName === 'P' && firstB.tagName === 'P') {
        const txtA = (lastA.textContent || '').trim();
        const txtB = (firstB.textContent || '').trim();
        if (txtA.length >= 12 && txtB.length >= 2 && !LIST_START_RE.test(txtB)) {
          const endsMid = !SENT_END_RE.test(txtA) || /[A-Za-z]-$/.test(txtA);
          const startsMid = /^[a-z,;)\]]/.test(txtB);
          if (endsMid || startsMid) {
            secA.classList.add('has-cont-next-prose');
            secB.classList.add('has-cont-prev-prose');
            lastA.classList.add('is-continued-next');
            firstB.classList.add('is-continued-from-prev');
            lastA.dataset.contNextIdx = String(idxB);
            firstB.dataset.contPrevIdx = String(idxA);
          }
        }
      }
    }

    // 3. Restore any previously stitched blocks whose predecessor was evicted or changed.
    touchedPres.forEach((preEl) => {
      if (!stitchedPres.has(preEl) && preEl.isConnected) {
        const origLang = origLangMap.has(preEl) ? origLangMap.get(preEl) : (preEl.getAttribute('data-lang') || '');
        applyCodeContinuationState(preEl, origLang, 0);
      }
    });
    touchedQuotes.forEach((bqEl) => {
      if (!stitchedQuotes.has(bqEl) && bqEl.isConnected && bqEl.dataset.origCallout !== undefined) {
        bqEl.classList.remove(...CALLOUT_CLASSES);
        if (bqEl.dataset.origCallout) bqEl.classList.add(bqEl.dataset.origCallout);
      }
    });

    // 4. Label every copy button in a stitched chain (head + continuations) with the spanned page range.
    chainEndPageByHead.forEach((info, headEl) => {
      const tip = 'Copy full ' + info.kind + ' (pp. ' + info.start + '–' + info.end + ')';
      let cur = headEl;
      const seen = new Set();
      while (cur && !seen.has(cur)) {
        seen.add(cur);
        const btn = cur.querySelector(':scope > .block-copy-btn');
        if (btn) btn.title = tip;
        const nextIdx = cur.dataset && cur.dataset.contNextIdx;
        if (!nextIdx) break;
        const nextSec = document.getElementById('chapter-' + nextIdx);
        if (!nextSec) break;
        cur = nextSec.querySelector(cur.tagName.toLowerCase() + '.is-continued-from-prev');
      }
    });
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

  function enhanceContent(root, onlyChapterIdx = null) {
    if (!root || !root.querySelectorAll) return;
    const codes = root.querySelectorAll('pre > code:not([data-hl="1"])');
    for (let i = 0; i < codes.length; i++) {
      highlightCodeBlock(codes[i]);
    }
    const copyTargets = root.querySelectorAll('pre:not([data-copy="1"]), blockquote:not([data-copy="1"])');
    for (let i = 0; i < copyTargets.length; i++) {
      attachCopyButton(copyTargets[i]);
    }
    if (root.closest && root.closest('.reader-canvas')) {
      paintHighlightsIn(root, onlyChapterIdx);
      if (state.bionicReading) applyBionicToRoot(root);
    }
    renderMathIn(root);
  }

  function attachContentObservers() {
    // Only observe the small .lookup-body card; .reader-canvas is enhanced explicitly on HTTP hydration.
    const targets = document.querySelectorAll('.lookup-body');
    targets.forEach((el) => {
      if (el.dataset.obsAttached) return;
      el.dataset.obsAttached = '1';
      enhanceContent(el);
      let rafPending = false;
      const obs = new MutationObserver(() => {
        el.dataset.katex = '0';
        if (rafPending) return;
        rafPending = true;
        requestAnimationFrame(() => {
          rafPending = false;
          obs.disconnect();
          try {
            if (el.isConnected) enhanceContent(el);
          } finally {
            obs.observe(el, { childList: true, subtree: true });
          }
        });
      });
      obs.observe(el, { childList: true, subtree: true });
    });
  }

  function initOnce() {
    attachContentObservers();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initOnce);
  else initOnce();
  window.addEventListener('load', () => {
    document.querySelectorAll('.reader-canvas, .lookup-body').forEach(renderMathIn);
  });

  // Keyboard shortcuts: Space, ArrowLeft/Right, Shift+ArrowLeft/Right, Alt+ArrowLeft/Right, [ / ], P, O, B, / or Ctrl+K, ?, Esc.
  document.addEventListener('keydown', function(e) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      if (state.inLibrary) return;
      e.preventDefault();
      emit('open-search', {});
      return;
    }
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target && e.target.isContentEditable)) {
      if (
        e.key === 'Escape' &&
        e.target &&
        typeof e.target.blur === 'function' &&
        !(e.target.closest && e.target.closest('.note-edit-input'))
      ) {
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
      emit('close-lookup', {});
      return;
    }
    if (state.inLibrary) return;
    if (!e.ctrlKey && !e.metaKey && !e.altKey) {
      const k = e.key.toLowerCase();
      if (k === 'o') { e.preventDefault(); emit('toggle-pdf-preview', {}); return; }
      if (k === 'p') {
        const inp = document.querySelector('.page-jump-input input');
        if (inp && inp.offsetParent !== null) {
          e.preventDefault();
          inp.focus();
          inp.select();
        }
        return;
      }
      if (k === 'b') { e.preventDefault(); emit('toggle-bookmark', {}); return; }
      if (e.key === '?') { e.preventDefault(); emit('toggle-shortcuts', {}); return; }
      if (k === '/') { e.preventDefault(); emit('open-search', {}); return; }
    }
    const noMods = !e.ctrlKey && !e.metaKey && !e.altKey;
    if (noMods && e.code === 'Space') {
      const ae = document.activeElement;
      if (ae && ae !== document.body && typeof ae.blur === 'function') {
        const aeTag = (ae.tagName || '').toLowerCase();
        if (aeTag === 'button' || aeTag === 'a' || ae.getAttribute('role') === 'button') {
          ae.blur();
        }
      }
      e.preventDefault();
      e.stopPropagation();
      emit('reader-key', { action: 'toggle' });
    } else if (e.altKey && !e.ctrlKey && !e.metaKey && e.code === 'ArrowLeft') {
      e.preventDefault();
      emit('reader-key', { action: 'nav-back' });
    } else if (e.altKey && !e.ctrlKey && !e.metaKey && e.code === 'ArrowRight') {
      e.preventDefault();
      emit('reader-key', { action: 'nav-forward' });
    } else if (noMods && e.code === 'ArrowRight') {
      e.preventDefault();
      emit('reader-key', {
        action: e.shiftKey ? 'next-sentence' : 'next-word',
        chapter_idx: state.activeChapterIdx,
        word_id: state.activeWordId,
      });
    } else if (noMods && e.code === 'ArrowLeft') {
      e.preventDefault();
      emit('reader-key', {
        action: e.shiftKey ? 'prev-sentence' : 'prev-word',
        chapter_idx: state.activeChapterIdx,
        word_id: state.activeWordId,
      });
    } else if (noMods && e.key === '[') {
      e.preventDefault();
      emit('reader-key', { action: 'prev-page' });
    } else if (noMods && e.key === ']') {
      e.preventDefault();
      emit('reader-key', { action: 'next-page' });
    }
  }, true);

  // Prevent Quasar buttons (e.g. Aa / Settings) from re-opening menus on Space keyup after closing a menu.
  document.addEventListener('keyup', function(e) {
    if (e.code !== 'Space' || e.ctrlKey || e.metaKey || e.altKey || state.inLibrary) return;
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target && e.target.isContentEditable)) return;
    if (tag === 'button' || tag === 'a' || (e.target && e.target.getAttribute && e.target.getAttribute('role') === 'button')) {
      e.preventDefault();
      e.stopPropagation();
    }
  }, true);

  // Click-to-zoom lightbox for book figures and original PDF preview images
  let lightboxEl = null;
  function closeLightbox() {
    if (!lightboxEl) return false;
    lightboxEl.remove();
    lightboxEl = null;
    return true;
  }

  function openLightbox(img) {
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
  }

  // Unified drag-to-resize engine for sidebar edge (.sidebar-resizer) and Original PDF panel (.pdf-resizer)
  let activeResize = null;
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

  let resizeRaf = null;
  let resizePendingX = 0;

  document.addEventListener('pointerdown', function(e) {
    const handle = e.target && e.target.closest ? e.target.closest('.sidebar-resizer, .pdf-resizer') : null;
    if (!handle) return;
    const vw = window.innerWidth || 1200;
    if (handle.classList.contains('sidebar-resizer')) {
      const ctx = getSidebarContext(handle);
      if (!ctx) return;
      const startW = ctx.drawerEl.getBoundingClientRect().width;
      const maxW = Math.max(320, Math.round(vw * 0.55));
      activeResize = { kind: 'sidebar', handle, ctx, maxW, startX: e.clientX, startW, value: Math.round(startW) };
    } else {
      const card = handle.closest('.pdf-preview-card');
      if (!card) return;
      const startW = card.getBoundingClientRect().width;
      activeResize = { kind: 'pdf', handle, card, vw, startX: e.clientX, startW, value: Math.round((startW / vw) * 100) };
    }
    e.preventDefault();
    handle.classList.add('is-dragging');
    document.body.classList.add('is-resizing-sidebar');
    if (handle.setPointerCapture) {
      try { handle.setPointerCapture(e.pointerId); } catch (_) {}
    }
  });

  document.addEventListener('pointermove', function(e) {
    if (!activeResize) return;
    resizePendingX = e.clientX;
    if (resizeRaf !== null) return;
    resizeRaf = requestAnimationFrame(function() {
      resizeRaf = null;
      if (!activeResize) return;
      if (activeResize.kind === 'sidebar') {
        const nextW = Math.round(
          Math.max(200, Math.min(activeResize.maxW, activeResize.startW + (resizePendingX - activeResize.startX)))
        );
        activeResize.value = nextW;
        applySidebarWidth(activeResize.ctx, nextW);
      } else {
        const nextPx = activeResize.startW + (activeResize.startX - resizePendingX);
        activeResize.value = applyPdfWidth(activeResize.card, Math.round((nextPx / activeResize.vw) * 100));
      }
    });
  });

  function finishResize() {
    if (!activeResize) return;
    if (resizeRaf !== null) {
      cancelAnimationFrame(resizeRaf);
      resizeRaf = null;
    }
    const r = activeResize;
    activeResize = null;
    r.handle.classList.remove('is-dragging');
    document.body.classList.remove('is-resizing-sidebar');
    if (r.kind === 'sidebar') emit('sidebar-resize', { width: r.value });
    else emit('pdf-preview-resize', { width_vw: r.value });
  }
  document.addEventListener('pointerup', finishResize);
  document.addEventListener('pointercancel', finishResize);
})();
