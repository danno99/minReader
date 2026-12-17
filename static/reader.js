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
    inLibrary: true,
    pendingMetaHandler: null,
    lastReportedChapter: null,
    sections: null,
    sessionId: '',
    mode: 'none',
    singlePageIdx: null,
    mountGen: 0,
    navGen: 0,
    audioGen: 0,
    pendingMountPromise: null,
    requestedChapters: new Set(),
    hydratedSet: new Set(),
    inflightHydrate: new Map(),
    chapterSeq: new Map(),
    suppressObserverUntil: 0,
    highlights: [],
  };

  const HYDRATE_BACK = 8;
  const HYDRATE_AHEAD = 10;
  const EVICT_RADIUS = 20;

  function getCanvas() {
    return document.querySelector('.reader-canvas');
  }

  function applyPlaybackRate(audio, playbackRate) {
    const rate = Math.max(0.5, Math.min(3.0, Number(playbackRate) || 1.0));
    audio.preservesPitch = true;
    audio.playbackRate = rate;
  }

  function clearPendingMeta(audio) {
    if (audio && state.pendingMetaHandler) {
      audio.removeEventListener('loadedmetadata', state.pendingMetaHandler);
      state.pendingMetaHandler = null;
    }
  }

  function evictFarSections(centerIdx) {
    if (!state.sections || state.sections.length <= 40 || state.hydratedSet.size <= 32) return;
    // Batched read pass first to avoid interleaved read/write layout thrashing.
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
    for (let i = 0; i < toEvict.length; i++) {
      const { idx, sec, height } = toEvict[i];
      sec.style.minHeight = Math.max(40, height || 420) + 'px';
      sec.innerHTML = '';
      sec.dataset.hydrated = '0';
      state.hydratedSet.delete(idx);
    }
  }

  function findViewportAnchor() {
    if (!state.sections || !state.sections.length) return null;
    const sections = state.sections;
    const n = sections.length;
    const anchorY = 80;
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
    return sections[lo] || null;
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
        const url = '/api/chapters/' + encodeURIComponent(state.sessionId) + '?indices=' + toFetch.join(',');
        const resp = await fetch(url, { cache: 'no-store' });
        if (!resp.ok || gen !== state.mountGen) return;
        const data = await resp.json();
        if (gen !== state.mountGen) return;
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
          }
        }
        if (typeof centerIdx === 'number') evictFarSections(centerIdx);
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

  function getAudio() {
    return document.getElementById('reader-audio');
  }

  function emit(name, payload) {
    if (typeof emitEvent === 'function') emitEvent(name, payload);
  }

  function setHighlight(chapterIdx, wordId, shouldScroll) {
    if (
      chapterIdx === state.activeChapterIdx &&
      wordId === state.activeWordId &&
      (chapterIdx === null || (state.activeWordEl && state.activeWordEl.isConnected))
    ) {
      return;
    }
    if (state.activeWordEl) {
      state.activeWordEl.classList.remove('active-word');
      state.activeWordEl = null;
    }
    if (chapterIdx === null || wordId === null) {
      state.activeChapterIdx = null;
      state.activeWordId = null;
      return;
    }
    const el = document.getElementById('w' + chapterIdx + '-' + wordId);
    if (!el) {
      state.activeChapterIdx = null;
      state.activeWordId = null;
      return;
    }
    state.activeChapterIdx = chapterIdx;
    state.activeWordId = wordId;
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
    loadAndPlay(url, timings, startSec, chapterIdx, wordId, autoPlay, playbackRate, gen) {
      const audio = getAudio();
      if (!audio) return;
      state.timings = timings || [];
      state.playingChapterIdx = chapterIdx;
      if (typeof gen === 'number') state.audioGen = gen;
      const myAudioGen = state.audioGen;

      ensureChapterReady(chapterIdx, 3, 5).then(() => {
        if (state.audioGen === myAudioGen) setHighlight(chapterIdx, wordId, true);
      });

      const startPlayback = () => {
        if (state.audioGen !== myAudioGen) return;
        try {
          applyPlaybackRate(audio, playbackRate);
          audio.currentTime = Math.max(0, startSec || 0);
        } catch (e) {}
        if (autoPlay) {
          audio.play().catch(() => {
            if (state.audioGen === myAudioGen) emit('audio-error', { gen: myAudioGen });
          });
        }
      };

      clearPendingMeta(audio);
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
      try {
        applyPlaybackRate(audio, playbackRate);
      } catch (e) {}
    },

    seekWithinCurrent(startSec, chapterIdx, wordId, autoPlay) {
      const audio = getAudio();
      if (!audio) return;
      state.playingChapterIdx = chapterIdx;
      const myAudioGen = state.audioGen;
      ensureChapterReady(chapterIdx, 3, 5).then(() => {
        if (state.audioGen === myAudioGen) setHighlight(chapterIdx, wordId, true);
      });
      try {
        audio.currentTime = Math.max(0, startSec || 0);
      } catch (e) {}
      if (autoPlay && audio.paused) {
        audio.play().catch(() => {
          if (state.audioGen === myAudioGen) emit('audio-error', { gen: myAudioGen });
        });
      }
    },

    play() {
      const audio = getAudio();
      if (audio && audio.src) {
        const myAudioGen = state.audioGen;
        audio.play().catch(() => {
          if (state.audioGen === myAudioGen) emit('audio-error', { gen: myAudioGen });
        });
      }
    },

    pause() {
      const audio = getAudio();
      clearPendingMeta(audio);
      if (audio) audio.pause();
    },

    stop() {
      stopSyncLoop();
      state.audioGen += 1;
      const audio = getAudio();
      clearPendingMeta(audio);
      if (audio) {
        audio.pause();
        audio.removeAttribute('src');
        audio.dataset.srcUrl = '';
      }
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

    getActivePosition() {
      return { chapter_idx: state.activeChapterIdx, word_id: state.activeWordId };
    },

    async scrollToChapter(chapterIdx, instant) {
      state.navGen += 1;
      const myNavGen = state.navGen;
      if (instant) {
        state.suppressObserverUntil = performance.now() + 900;
        state.requestedChapters.clear();
        state.lastReportedChapter = chapterIdx;
      }
      await ensureChapterReady(chapterIdx, 2, 4);
      if (state.navGen !== myNavGen) return;
      const el = document.getElementById('chapter-' + chapterIdx);
      if (el) {
        if (instant) state.suppressObserverUntil = performance.now() + 450;
        el.scrollIntoView({ block: 'start', behavior: instant ? 'auto' : 'smooth' });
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
      state.singlePageIdx = null;
      state.playingChapterIdx = targetIdx;
      state.requestedChapters.clear();
      state.hydratedSet.clear();
      state.inflightHydrate.clear();
      state.chapterSeq.clear();
      state.lastReportedChapter = targetIdx;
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
      attachContentObservers();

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
      state.singlePageIdx = chapterIdx;
      state.playingChapterIdx = chapterIdx;
      state.sections = null;
      state.requestedChapters.clear();
      state.hydratedSet.clear();
      state.inflightHydrate.clear();
      state.chapterSeq.clear();
      state.lastReportedChapter = chapterIdx;

      const p = (async () => {
        try {
          const url = '/api/chapters/' + encodeURIComponent(sessionId) + '?indices=' + chapterIdx;
          const resp = await fetch(url, { cache: 'no-store' });
          if (!resp.ok || gen !== state.mountGen) return;
          const data = await resp.json();
          if (gen !== state.mountGen) return;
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
      canvas.innerHTML = htmlStr || '';
      enhanceContent(canvas, null);
    },

    clearCanvas() {
      state.mountGen += 1;
      state.navGen += 1;
      state.pendingMountPromise = null;
      state.sessionId = '';
      state.mode = 'none';
      state.singlePageIdx = null;
      state.sections = null;
      state.highlights = [];
      state.requestedChapters.clear();
      state.hydratedSet.clear();
      state.inflightHydrate.clear();
      state.chapterSeq.clear();
      state.lastReportedChapter = null;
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
        fetchAndHydrate([chapterIdx], null, true);
      }
    },

    notifyPageFailed(chapterIdx) {
      state.requestedChapters.delete(chapterIdx);
    },

    applyHighlights(list) {
      state.highlights = Array.isArray(list) ? list : [];
      document.querySelectorAll('.reader-canvas .w.hl-mark').forEach((el) => {
        el.classList.remove('hl-mark', 'hl-amber', 'hl-green', 'hl-blue', 'hl-pink');
      });
      paintHighlightsIn(document.querySelector('.reader-canvas'), null);
    },

    setProgress(pct) {
      const bar = document.querySelector('.reading-progress-fill');
      if (bar) bar.style.width = Math.max(0, Math.min(100, Number(pct) || 0)).toFixed(2) + '%';
    },

    setPdfPreviewWidth(vw) {
      const card = document.querySelector('.pdf-preview-card');
      if (!card) return;
      const clamped = Math.max(22, Math.min(62, Number(vw) || 32));
      card.style.flexBasis = clamped + 'vw';
      card.style.width = clamped + 'vw';
    },

    downloadTextFile(filename, content) {
      try {
        const blob = new Blob([content || ''], { type: 'text/markdown;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename || 'notes.md';
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch (e) {}
    },

    downloadUrl(url) {
      try {
        const a = document.createElement('a');
        a.href = url;
        a.download = '';
        document.body.appendChild(a);
        a.click();
        a.remove();
      } catch (e) {}
    },

    checkVisibleUnparsed() {
      if (performance.now() < state.suppressObserverUntil) return;
      if (!state.sections || !state.sections.length) return;
      const sections = state.sections;
      const n = sections.length;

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

      if (!Number.isNaN(activeIdx) && activeIdx !== state.lastReportedChapter) {
        state.lastReportedChapter = activeIdx;
        emit('chapter-active', { chapter_idx: activeIdx });
      }
      hydrateWindowAround(lo, HYDRATE_BACK, HYDRATE_AHEAD);
      evictFarSections(lo);
      if (bestUnparsedIdx !== null) {
        state.requestedChapters.add(bestUnparsedIdx);
        emit('chapter-visible', { chapter_idx: bestUnparsedIdx });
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

    clearScrollObserver() {
      state.sections = null;
      state.requestedChapters.clear();
      state.hydratedSet.clear();
      state.inflightHydrate.clear();
      state.chapterSeq.clear();
      state.lastReportedChapter = null;
    },

    applyTheme(theme) {
      document.documentElement.setAttribute('data-theme', theme);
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

    setInLibrary(inLib) {
      state.inLibrary = Boolean(inLib);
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

  function isInLibrary() {
    return state.inLibrary;
  }

  // Throttled + trailing scroll check: updates active page and unparsed lookahead.
  let lastScrollCheck = 0;
  window.addEventListener('scroll', function() {
    hideExplainBtn();
    if (state.inLibrary || !state.sections || !state.sections.length) return;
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

  function paintHighlightsIn(root, onlyChapterIdx) {
    if (!root || !state.highlights.length) return;
    for (let i = 0; i < state.highlights.length; i++) {
      const hl = state.highlights[i];
      if (onlyChapterIdx !== null && hl.chapter_idx !== onlyChapterIdx) continue;
      if (typeof hl.start_wid !== 'number' || typeof hl.end_wid !== 'number') continue;
      const colorCls = 'hl-' + (hl.color || 'amber');
      for (let w = hl.start_wid; w <= hl.end_wid; w++) {
        const el = document.getElementById('w' + hl.chapter_idx + '-' + w);
        if (el && root.contains(el)) el.classList.add('hl-mark', colorCls);
      }
    }
  }

  function parseWordSpanId(el) {
    if (!el || !el.id || el.id.charAt(0) !== 'w') return null;
    const dash = el.id.indexOf('-');
    if (dash <= 1) return null;
    const ch = parseInt(el.id.slice(1, dash), 10);
    const wid = parseInt(el.id.slice(dash + 1), 10);
    return (!Number.isNaN(ch) && !Number.isNaN(wid)) ? { ch, wid } : null;
  }

  function getSelectionWordRange(range) {
    const canvas = document.querySelector('.reader-canvas');
    if (!canvas || !range) return null;
    const root = range.commonAncestorContainer.nodeType === 1
      ? range.commonAncestorContainer
      : range.commonAncestorContainer.parentElement;
    if (!root) return null;
    const single = root.closest ? root.closest('.w') : null;
    if (single) {
      const p = parseWordSpanId(single);
      return p ? { chapter_idx: p.ch, start_wid: p.wid, end_wid: p.wid } : null;
    }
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
          state.highlights.push(payload);
          paintHighlightsIn(document.querySelector('.reader-canvas'), payload.chapter_idx);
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

  function getBlockContext(node) {
    const el = (node && node.nodeType === 1) ? node : (node ? node.parentElement : null);
    if (!el) return '';
    const block = el.closest('p, li, blockquote, pre, h1, h2, h3, h4, figcaption, td, th, dt, dd, .toc-row-item, .idx-entry');
    return block ? (block.innerText || block.textContent || '').trim() : '';
  }

  document.addEventListener('mouseup', function(e) {
    if (e.detail === 2) return;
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
      const wRange = getSelectionWordRange(range);
      const secEl = anchorEl.closest('.reader-section');
      const fallbackCh = secEl ? parseInt(secEl.dataset.chapter, 10) : null;
      pendingLookup = {
        text: text,
        context: getBlockContext(anchorEl),
        chapter_idx: wRange ? wRange.chapter_idx : (Number.isNaN(fallbackCh) ? null : fallbackCh),
        start_wid: wRange ? wRange.start_wid : null,
        end_wid: wRange ? wRange.end_wid : null,
      };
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
      window.minReader.setPdfPreviewWidth(32);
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

  // Single delegated click handler: full-bar file picker, image lightbox, clickable TOC/Index jumps, and .w word seeking.
  document.addEventListener('click', function(e) {
    const el = e.target && e.target.closest ? e.target : null;
    if (!el) return;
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
    attachAudioEvents();
    attachContentObservers();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initOnce);
  else initOnce();
  window.addEventListener('load', () => {
    document.querySelectorAll('.reader-canvas, .lookup-body').forEach(renderMathIn);
  });
  function attachAudioEvents() {
    const audio = getAudio();
    if (!audio || audio.dataset.eventsAttached) return;
    audio.dataset.eventsAttached = '1';
    audio.addEventListener('play', startSyncLoop);
    audio.addEventListener('pause', stopSyncLoop);
    audio.addEventListener('ended', function() {
      stopSyncLoop();
      emit('audio-ended', { gen: state.audioGen });
    });
    audio.addEventListener('error', function() {
      stopSyncLoop();
      if (audio.src) emit('audio-error', { gen: state.audioGen });
    });
  }

  // Keyboard shortcuts: Space, ArrowLeft/Right, Shift+ArrowLeft/Right, Alt+ArrowLeft/Right, [ / ], P, O, B, / or Ctrl+K, ?, Esc.
  document.addEventListener('keydown', function(e) {
    const inLibrary = isInLibrary();
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      if (inLibrary) return;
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
    if (inLibrary) return;
    if (!e.ctrlKey && !e.metaKey && !e.altKey) {
      const k = e.key.toLowerCase();
      if (k === 'o') { e.preventDefault(); emit('toggle-pdf-preview', {}); return; }
      if (k === 'p') { e.preventDefault(); emit('open-page-jump', {}); return; }
      if (k === 'b') { e.preventDefault(); emit('toggle-bookmark', {}); return; }
      if (e.key === '?') { e.preventDefault(); emit('toggle-shortcuts', {}); return; }
      if (k === '/') { e.preventDefault(); emit('open-search', {}); return; }
    }
    const noMods = !e.ctrlKey && !e.metaKey && !e.altKey;
    if (noMods && e.code === 'Space') {
      e.preventDefault();
      emit('reader-key', { action: 'toggle' });
    } else if (e.altKey && !e.ctrlKey && !e.metaKey && e.code === 'ArrowLeft') {
      e.preventDefault();
      emit('reader-key', { action: 'nav-back' });
    } else if (e.altKey && !e.ctrlKey && !e.metaKey && e.code === 'ArrowRight') {
      e.preventDefault();
      emit('reader-key', { action: 'nav-forward' });
    } else if (noMods && e.code === 'ArrowRight') {
      e.preventDefault();
      emit('reader-key', { action: e.shiftKey ? 'next-sentence' : 'next-word' });
    } else if (noMods && e.code === 'ArrowLeft') {
      e.preventDefault();
      emit('reader-key', { action: e.shiftKey ? 'prev-sentence' : 'prev-word' });
    } else if (noMods && e.key === '[') {
      e.preventDefault();
      emit('reader-key', { action: 'prev-page' });
    } else if (noMods && e.key === ']') {
      e.preventDefault();
      emit('reader-key', { action: 'next-page' });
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

  document.addEventListener('pointerdown', function(e) {
    const handle = e.target && e.target.closest ? e.target.closest('.sidebar-resizer, .pdf-resizer') : null;
    if (!handle) return;
    if (handle.classList.contains('sidebar-resizer')) {
      const ctx = getSidebarContext(handle);
      if (!ctx) return;
      const startW = ctx.drawerEl.getBoundingClientRect().width;
      activeResize = { kind: 'sidebar', handle, ctx, startX: e.clientX, startW, value: Math.round(startW) };
    } else {
      const card = handle.closest('.pdf-preview-card');
      if (!card) return;
      const vw = window.innerWidth || 1200;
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
    if (activeResize.kind === 'sidebar') {
      const maxW = Math.max(320, Math.round(window.innerWidth * 0.55));
      const nextW = Math.round(Math.max(200, Math.min(maxW, activeResize.startW + (e.clientX - activeResize.startX))));
      activeResize.value = nextW;
      applySidebarWidth(activeResize.ctx, nextW);
    } else {
      const nextPx = activeResize.startW + (activeResize.startX - e.clientX);
      const nextVw = Math.round(Math.max(22, Math.min(62, (nextPx / activeResize.vw) * 100)));
      activeResize.value = nextVw;
      activeResize.card.style.flexBasis = nextVw + 'vw';
      activeResize.card.style.width = nextVw + 'vw';
    }
  });

  function finishResize() {
    if (!activeResize) return;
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
