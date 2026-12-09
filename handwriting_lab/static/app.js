(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const canvas = $('writing-canvas');
  const ctx = canvas.getContext('2d');
  const params = new URLSearchParams(location.search);
  const studyMode = params.get('experiment') === 'traj';
  const hanziModels = ['resnet18', 'vit', 'swin', 'strokeformer', 'traj_only'];
  const clientId = (globalThis.crypto && crypto.randomUUID) ? crypto.randomUUID() : `browser-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const modes = {
    digit: { title: '课程数字实验', glyph: '0—9', description: '在这里写一个数字', hint: '单个数字 · 保留真实书写轨迹', model: 'knn', models: ['knn', 'perceptron', 'fnn'] },
    character: { title: '数字与英文', glyph: 'Aa 09', description: '写一个数字或英文字母', hint: '0—9 · A—Z · a—z', model: 'emnist', models: ['emnist'] },
    hanzi: { title: '汉字单字', glyph: '字', description: '在这里写一个汉字', hint: '单字符 · 按正常笔顺书写', model: 'swin', models: hanziModels },
    multi: { title: '汉字多字', glyph: '你好世界', description: '从左向右写一行汉字', hint: '横向书写 · 字间留空 · 最多 6 字', model: 'yolo_swin', models: hanziModels.map(id => `yolo_${id}`) },
  };
  const fallbackModels = [
    { id: 'knn', name: 'KNN · 3 近邻', modes: ['digit'], available: true },
    { id: 'perceptron', name: '感知机', modes: ['digit'], available: true },
    { id: 'fnn', name: 'FNN · 全连接网络', modes: ['digit'], available: true },
    { id: 'emnist', name: 'EMNIST CharNet', modes: ['character'], available: true },
    { id: 'resnet18', name: 'ResNet18', modes: ['hanzi'], available: true },
    { id: 'vit', name: 'ViT', modes: ['hanzi'], available: true },
    { id: 'swin', name: 'Swin', modes: ['hanzi'], available: true },
    { id: 'strokeformer', name: 'StrokeFormer', modes: ['hanzi'], available: true },
    { id: 'traj_only', name: 'TrajOnly · 纯轨迹', modes: ['hanzi'], available: true },
  ];
  fallbackModels.push(...fallbackModels.filter(model => model.modes.includes('hanzi')).map(model => ({
    id: `yolo_${model.id}`, name: `YOLO ＋ ${model.name}`, modes: ['multi'], available: true,
  })));
  let models = fallbackModels;
  let state = { room_id: '', revision: 0, mode: 'digit', model: 'knn', detector: 'yolo_dense', strokes: [], active: null, result: null, busy: false, clients: 1 };
  let roomId = params.get('room') || '';
  let displayMode = params.get('view') === 'display';
  let socket = null;
  let connected = false;
  let reconnectTimer = null;
  let reconnectDelay = 500;
  let drawingPointer = null;
  let localStroke = null;
  // Keep finished local strokes visible until the server snapshot includes them.
  let pendingStrokes = [];
  let strokeSequence = 0;
  let pendingPoints = [];
  let flushTimer = null;
  let autoTimer = null;
  let autoDue = null;
  let requestPending = false;
  let frame = null;
  let currentMode = null;
  let lastResultKey = '';
  let networkAddresses = [];
  let currentShareUrl = '';
  let networkLoaded = false;
  let study = null;
  let studyPending = false;

  const escapeHTML = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const safeImage = (value) => typeof value === 'string' && value.startsWith('data:image/') ? escapeHTML(value) : '';
  function notify(message) { $('status-message').textContent = message; }
  function hasLocalInk() { return localStroke !== null || pendingStrokes.length > 0; }
  function remoteStroke() { return state.active?.owner === clientId ? null : state.active?.points; }
  function cancelAuto() {
    if (autoTimer !== null) clearTimeout(autoTimer);
    autoTimer = null;
    autoDue = null;
  }
  function scheduleAuto() {
    if (autoDue === null || autoTimer !== null || !connected || displayMode ||
        hasLocalInk() || state.active || state.busy || requestPending) return;
    autoTimer = setTimeout(() => {
      autoTimer = null;
      if (!hasLocalInk() && !state.active && !state.busy && !requestPending && !displayMode) recognize(false);
    }, Math.max(0, autoDue - performance.now()));
  }
  function setConnection(value) {
    connected = value;
    $('connection').classList.toggle('online', value);
    $('connection').querySelector('span').textContent = value ? '已同步' : '正在连接';
    $('canvas-unavailable').hidden = value;
    $('canvas-unavailable').querySelector('span').textContent = value ? '' : '连接已断开，正在重新连接…';
    refreshControls();
  }
  function send(payload) {
    if (!connected || !socket || socket.readyState !== WebSocket.OPEN) return false;
    socket.send(JSON.stringify(payload));
    return true;
  }
  function modelName(id) { return (models.find((m) => m.id === id) || fallbackModels.find((m) => m.id === id) || {}).name || id; }
  function detectorName(id) { return id === 'yolo' ? '旧版 YOLO' : '密集 YOLO'; }
  function modeModels(mode) { return models.filter((m) => (m.modes || []).includes(mode) || modes[mode].models.includes(m.id)); }

  function applyMode() {
    const mode = modes[state.mode] || modes.digit;
    if (currentMode !== state.mode) {
      currentMode = state.mode;
      for (const button of document.querySelectorAll('[data-mode]')) button.classList.toggle('active', button.dataset.mode === state.mode);
      $('placeholder-glyph').textContent = mode.glyph;
      $('placeholder-description').textContent = mode.description;
      $('canvas-hint').textContent = mode.hint;
      $('canvas-wrap').classList.toggle('multi', state.mode === 'multi');
      $('model-select').replaceChildren();
      for (const model of modeModels(state.mode)) {
        const option = document.createElement('option');
        option.value = model.id;
        option.textContent = model.name + (model.available === false ? '（不可用）' : '');
        option.disabled = model.available === false;
        $('model-select').append(option);
      }
      if (state.mode === 'digit') $('result-footer-text').textContent = 'KNN 使用课程固定训练集；感知机与 FNN 使用原项目权重。';
      else if (state.mode === 'character') $('result-footer-text').textContent = '62 个类别 · 0—9、A—Z、a—z · 保留原始大小写判断。';
      else if (state.mode === 'hanzi') $('result-footer-text').textContent = '原始 7356 类字符表 · 图像和真实笔顺分别送入适用模型。';
      else $('result-footer-text').textContent = 'YOLO 检测字框，由所选模型逐字识别并按从左到右拼接。';
      requestAnimationFrame(resizeCanvas);
    }
    $('model-select').value = state.model;
    $('detector-control').hidden = state.mode !== 'multi';
    $('detector-select').value = state.detector;
    $('model-help').textContent = state.model === 'knn' ? '课程要求' : ['strokeformer', 'traj_only'].includes(state.model.replace(/^yolo_/, '')) ? '使用真实笔顺' : '原项目权重';
  }

  function refreshControls() {
    const otherWriting = !!state.active && state.active.owner !== clientId;
    const hasInk = state.strokes.length > 0;
    const blocked = !connected || displayMode;
    const syncing = hasLocalInk() || !!state.active;
    $('recognize-button').disabled = blocked || state.busy || requestPending || !hasInk || syncing;
    $('compare-button').disabled = $('recognize-button').disabled || modeModels(state.mode).filter((m) => m.available !== false).length < 2;
    $('undo-button').disabled = blocked || syncing || !hasInk;
    $('clear-button').disabled = blocked || syncing || !hasInk;
    $('model-select').disabled = blocked || syncing;
    $('detector-select').disabled = blocked || state.busy || requestPending || syncing;
    for (const button of document.querySelectorAll('[data-mode]')) button.disabled = blocked || syncing;
    $('source-label').textContent = otherWriting ? '另一台设备正在书写' : displayMode ? '大屏同步展示' : '实时笔迹';
    $('source-label').style.color = otherWriting ? '#b18b5e' : '';
    $('client-count').textContent = `${state.clients || 1} 台设备`;
    $('stroke-count').textContent = `${state.strokes.length + pendingStrokes.length + Number(!!localStroke) + Number(!!remoteStroke())} 笔`;
    $('room-label').textContent = roomId;
    $('recognize-button').querySelector('span').textContent = state.busy || requestPending ? '正在识别…' : '识别文字';
    $('result-badge').textContent = state.busy ? '模型推理中' : state.result && state.result.revision === state.revision && !hasLocalInk() ? '识别完成' : '等待书写';
    if (studyMode) {
      $('traj-submit').disabled = blocked || studyPending || !study || (study.next && (!hasInk || syncing || state.mode !== 'hanzi'));
      $('model-select').disabled = true;
    }
  }

  async function studyRequest(suffix = '', payload = null) {
    const url = '/api/traj-study' + suffix + '?room_id=' + encodeURIComponent(roomId);
    const response = await fetch(url, payload === null ? {cache: 'no-store'} : {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '实验请求失败，请重试。');
    return data;
  }

  function showStudyProgress() {
    $('traj-prompt').textContent = study.next
      ? `第 ${study.count + 1} / ${study.total} 个字　请写「${study.next}」`
      : `${study.total} 个字已提交。点击下方按钮运行两组识别。`;
    $('traj-submit').textContent = study.next ? '提交并写下一个' : '查看配对结果';
    refreshControls();
  }

  async function submitStudy() {
    if ($('traj-submit').disabled) return;
    studyPending = true;
    refreshControls();
    try {
      if (study.next) {
        study = await studyRequest('', {room_id: roomId, revision: state.revision, index: study.count});
        showStudyProgress();
      } else {
        $('traj-result').hidden = false;
        $('traj-result').textContent = '正在用同一权重跑两组推理…';
        const r = await studyRequest('/results');
        const percent = n => `${n}/${r.n}（${(100 * n / r.n).toFixed(1)}%）`;
        $('traj-result').textContent = `Top-1 原始 ${percent(r.raw_top1)} → 等距 ${percent(r.spaced_top1)}。Top-5 原始 ${percent(r.raw_top5)} → 等距 ${percent(r.spaced_top5)}。救回 ${r.rescued} 个，变错 ${r.lost} 个。`;
      }
    } catch (error) {
      notify(error.message);
      try {
        study = await studyRequest();
        showStudyProgress();
      } catch (_) { /* 保留当前进度，允许重试。 */ }
    } finally {
      studyPending = false;
      refreshControls();
    }
  }

  function applyDisplay() {
    document.body.classList.toggle('display-mode', displayMode);
    $('display-button').querySelector('span').textContent = displayMode ? '退出展示' : '大屏展示';
    $('display-button').title = displayMode ? '切回书写模式' : '同步观看平板笔迹与识别结果';
    $('display-notice').hidden = !displayMode;
    $('empty-result').querySelector('p').innerHTML = displayMode ? '等待书写端输入。<br>笔迹和模型结果会在这里同步出现。' : '在左侧写下文字，再点击“识别文字”。<br>模型的判断和处理后的图像会显示在这里。';
    $('writing-canvas').setAttribute('aria-label', displayMode ? '大屏展示画板，只读同步书写端笔迹' : '手写画板，按住鼠标或用手写笔书写数字、英文或汉字');
    refreshControls();
    requestAnimationFrame(resizeCanvas);
  }

  function path(points) {
    if (!points || points.length === 0) return;
    const { width, height } = canvas.getBoundingClientRect();
    const scale = Math.min(width, height);
    const base = state.mode === 'digit' || state.mode === 'character' ? .055 : state.mode === 'multi' ? .018 : .026;
    ctx.strokeStyle = '#172b4b';
    ctx.fillStyle = '#172b4b';
    ctx.lineWidth = Math.max(2, scale * base);
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    if (points.length === 1) {
      ctx.beginPath(); ctx.arc(points[0].x * width, points[0].y * height, ctx.lineWidth / 2, 0, Math.PI * 2); ctx.fill(); return;
    }
    ctx.beginPath(); ctx.moveTo(points[0].x * width, points[0].y * height);
    for (let i = 1; i < points.length; i += 1) ctx.lineTo(points[i].x * width, points[i].y * height);
    ctx.stroke();
  }
  function draw() {
    frame = null;
    const rect = canvas.getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width, rect.height);
    state.strokes.forEach(path);
    pendingStrokes.forEach(stroke => path(stroke.points));
    const remote = remoteStroke();
    if (remote) path(remote);
    if (localStroke) path(localStroke);
    $('canvas-placeholder').hidden = !!(state.strokes.length || hasLocalInk() || remote);
    showPointCount(remote);
  }
  function showPointCount(remote) {
    const confirmed = state.strokes.reduce((sum, stroke) => sum + stroke.length, 0);
    const pending = pendingStrokes.reduce((sum, stroke) => sum + stroke.points.length, 0);
    const total = confirmed + pending + (localStroke?.length || 0) + (remote?.length || 0);
    let text = `采集到 ${total} 点`;
    if (!remote && !hasLocalInk() && state.result?.revision === state.revision) {
      const result = state.result.results?.find((item) => item.model_id === state.model);
      if (state.model === 'traj_only' && result?.point_counts) {
        text += `，实际压缩到 ${result.point_counts.used} 点`;
      } else if (state.model === 'yolo_traj_only') {
        result?.items?.forEach((item, index) => {
          if (item.point_counts) {
            text += ` · 第 ${index + 1} 字框内 ${item.point_counts.collected} 点，实际压缩到 ${item.point_counts.used} 点`;
          }
        });
      }
    }
    const label = $('point-count');
    if (label.textContent !== text) label.textContent = text;
  }
  function requestDraw() { if (frame === null) frame = requestAnimationFrame(draw); }
  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 3);
    canvas.width = Math.max(1, Math.round(rect.width * ratio));
    canvas.height = Math.max(1, Math.round(rect.height * ratio));
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    requestDraw();
  }
  new ResizeObserver(resizeCanvas).observe($('canvas-wrap'));

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return { x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)), y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)), p: event.pointerType === 'pen' && Number.isFinite(event.pressure) ? event.pressure : .5, t: Math.max(0, event.timeStamp) };
  }
  function flushPoints() {
    if (flushTimer !== null) clearTimeout(flushTimer);
    flushTimer = null;
    if (pendingPoints.length) { send({ type: 'points', points: pendingPoints }); pendingPoints = []; }
  }
  canvas.addEventListener('pointerdown', (event) => {
    if (!connected || displayMode || drawingPointer !== null || (state.active && state.active.owner !== clientId)) return;
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    if ($('pen-only').checked && event.pointerType !== 'pen') { notify('当前仅接收手写笔；使用鼠标或手指时请取消“仅手写笔”。'); return; }
    event.preventDefault(); canvas.focus({ preventScroll: true });
    cancelAuto();
    const first = point(event);
    if (!send({ type: 'begin', point: first })) return;
    drawingPointer = event.pointerId;
    localStroke = [first];
    canvas.setPointerCapture(event.pointerId);
    notify('正在书写… 可以抬笔后继续补笔。');
    showResult(); refreshControls(); requestDraw();
  });
  canvas.addEventListener('pointermove', (event) => {
    if (drawingPointer !== event.pointerId || !localStroke) return;
    event.preventDefault();
    let events = [event];
    if (event.getCoalescedEvents) { try { const collected = event.getCoalescedEvents(); if (collected.length) events = collected; } catch (_) { /* HTTP局域网不依赖该可选接口。 */ } }
    for (const item of events) {
      const next = point(item); const prev = localStroke[localStroke.length - 1];
      if (Math.hypot(next.x - prev.x, next.y - prev.y) < .0008) continue;
      localStroke.push(next); pendingPoints.push(next);
    }
    if (flushTimer === null) flushTimer = setTimeout(flushPoints, 30);
    requestDraw();
  });
  canvas.addEventListener('pointerup', (event) => {
    if (drawingPointer !== event.pointerId || !localStroke) return;
    event.preventDefault();
    const last = point(event); const prev = localStroke[localStroke.length - 1];
    if (Math.hypot(last.x - prev.x, last.y - prev.y) > .0008) { localStroke.push(last); pendingPoints.push(last); }
    flushPoints();
    // The next begin can follow this end on the same ordered WebSocket.
    const sequence = ++strokeSequence;
    if (send({ type: 'end', stroke_sequence: sequence })) pendingStrokes.push({ sequence, points: localStroke });
    drawingPointer = null;
    localStroke = null;
    if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    notify('可继续补笔，写完点击“识别文字”。');
    refreshControls(); requestDraw();
    if ($('auto-recognize').checked) autoDue = performance.now() + 1200;
  });
  function resetLocalStroke() {
    if (flushTimer !== null) clearTimeout(flushTimer);
    const pointer = drawingPointer;
    flushTimer = null; pendingPoints = []; drawingPointer = null; localStroke = null;
    if (pointer !== null && canvas.hasPointerCapture(pointer)) canvas.releasePointerCapture(pointer);
  }
  function cancelStroke() {
    if (drawingPointer === null) return;
    resetLocalStroke();
    send({ type: 'cancel' }); cancelAuto(); requestDraw(); refreshControls();
    notify('本次笔画已取消，之前的笔迹已保留。');
  }
  canvas.addEventListener('pointercancel', (event) => { if (event.pointerId === drawingPointer) cancelStroke(); });
  canvas.addEventListener('lostpointercapture', (event) => {
    if (event.pointerId === drawingPointer && !canvas.hasPointerCapture(event.pointerId)) cancelStroke();
  });
  canvas.addEventListener('contextmenu', (event) => event.preventDefault());
  window.addEventListener('blur', () => { if (drawingPointer !== null) cancelStroke(); });

  function candidatesHTML(result) {
    return `<div class="candidate-list">${(result.candidates || []).slice(0, 5).map((candidate) => {
      const score = Number(candidate.score || 0);
      const votes = candidate.votes;
      const text = votes !== undefined && votes !== null ? `${votes} / 3 票` : `${(score * 100).toFixed(1)}%`;
      return `<div class="candidate"><span class="candidate-char">${escapeHTML(candidate.char)}</span><div class="candidate-track"><div class="candidate-fill" style="width:${Math.max(0, Math.min(100, score * 100))}%"></div></div><span class="candidate-score">${text}</span></div>`;
    }).join('')}</div>`;
  }
  function errorHTML(result) { return `<div class="result-error"><strong>${escapeHTML(result.model_name || modelName(result.model_id))} 暂未完成识别</strong>${escapeHTML(result.error)}</div>`; }
  function backendLabel(result) {
    const classifier = result.inference_backend === 'hybrid' ? 'NPU + CPU' :
      result.inference_backend === 'npu' ? 'NPU' : 'CPU';
    if (!result.detector_backend) return classifier + ' 推理';
    const detector = result.detector_backend === 'npu' ? 'NPU' : 'CPU';
    return '字框 ' + detector + ' · 分类 ' + classifier;
  }
  function singleHTML(result) {
    if (result.error) return errorHTML(result);
    const multi = state.mode === 'multi';
    const text = result.text || result.candidates?.[0]?.char || '';
    let html = `<div class="result-main"><div class="recognized"><small>${escapeHTML(result.model_name || modelName(result.model_id))} 识别为</small><strong class="${multi ? 'multi-text' : ''}">${escapeHTML(text || '—')}</strong><span>${Number(result.time_ms || 0).toFixed(0)} ms · ${backendLabel(result)}</span></div>${result.preview ? `<div class="preview-block"><img alt="模型预处理后的输入图像" src="${safeImage(result.preview)}"><small>模型看到的图像</small></div>` : ''}</div>`;
    if (multi) {
      if (result.boxes_preview) html += `<div class="result-title">检测到的字框<span>${detectorName(result.detector_id)} · 从左到右</span></div><img class="multi-boxes" alt="多字检测与字框" src="${safeImage(result.boxes_preview)}">`;
      if (result.items?.length) html += `<div class="character-items">${result.items.map((item) => `<span>${escapeHTML(item.char)} · ${(Number(item.score || 0) * 100).toFixed(1)}%</span>`).join('')}</div>`;
      if (result.message) html += `<div class="result-error">${escapeHTML(result.message)}</div>`;
    } else {
      html += `<div class="result-title">${result.model_id === 'knn' ? '近邻投票' : '前 5 个候选'}<span>${result.model_id === 'knn' ? '3 个样本等权投票' : '模型分数'}</span></div>${candidatesHTML(result)}`;
      if (result.neighbors?.length) html += `<div class="result-title">最相似的训练样本<span>按距离排序</span></div><div class="neighbor-grid">${result.neighbors.map((item, index) => `<div class="neighbor"><img alt="第${index + 1}个近邻数字${escapeHTML(item.char)}" src="${safeImage(item.image)}"><span>数字 ${escapeHTML(item.char)} · 第 ${index + 1} 近</span></div>`).join('')}</div>`;
    }
    return html;
  }
  function comparisonHTML(results) {
    const multi = state.mode === 'multi';
    const boxed = multi && results.find(result => result.boxes_preview);
    const shared = boxed ? `<div class="result-title">共享${detectorName(boxed.detector_id)}字框<span>从左到右</span></div><img class="multi-boxes" alt="各模型共用的字框" src="${safeImage(boxed.boxes_preview)}">` : '';
    return `<div class="result-title">同一份笔迹，多种判断<span>结果不按分数跨模型排名</span></div>${shared}${results.map((result) => {
      if (result.error) return errorHTML(result);
      const entries = multi ? (result.items || []) : (result.candidates || []).slice(0, 5);
      const note = multi && result.message ? `<p class="input-note">${escapeHTML(result.message)}</p>` : '';
      return `<article class="comparison-card"><header><strong>${escapeHTML(result.model_name || modelName(result.model_id))}</strong><span>${Number(result.time_ms || 0).toFixed(0)} ms</span></header><div class="comparison-top"><strong class="comparison-answer">${escapeHTML(result.text || result.candidates?.[0]?.char || '—')}</strong><span class="muted">首选结果</span>${!multi && result.preview ? `<img src="${safeImage(result.preview)}" alt="${escapeHTML(result.model_name || result.model_id)}模型输入">` : ''}</div><div class="comparison-candidates">${entries.map((c) => `<span>${escapeHTML(c.char)} · ${c.votes !== undefined && c.votes !== null ? `${c.votes}票` : `${(Number(c.score || 0) * 100).toFixed(1)}%`}</span>`).join('')}</div>${note}</article>`;
    }).join('')}`;
  }
  function showResult() {
    const valid = state.result && state.result.revision === state.revision && !hasLocalInk();
    const busy = state.busy || requestPending;
    $('empty-result').hidden = !!valid || busy;
    $('loading-result').hidden = !!valid || !busy;
    $('result-content').hidden = !valid;
    document.querySelector('.result-panel').setAttribute('aria-busy', String(busy));
    if (!valid) { lastResultKey = ''; return; }
    const key = JSON.stringify(state.result);
    if (key === lastResultKey) return;
    lastResultKey = key;
    const results = state.result.results || [];
    $('result-content').innerHTML = state.result.compare || results.length > 1 ? comparisonHTML(results) : results.length ? singleHTML(results[0]) : '<div class="result-error">识别没有返回候选结果，请重试。</div>';
  }

  async function recognize(compare) {
    cancelAuto();
    if (!connected || displayMode || state.busy || requestPending) return;
    if (hasLocalInk() || state.active) { notify('请先完成当前笔画，等待笔迹同步后再识别。'); return; }
    if (!state.strokes.length) { notify('先在画板上写一个完整字符，再进行识别。'); return; }
    const revision = state.revision;
    requestPending = true; refreshControls(); showResult();
    notify(compare ? '正在用同一份笔迹比较各个模型…' : '模型正在识别，首次使用会先加载权重。');
    try {
      const detector = state.mode === 'multi' ? $('detector-select').value : undefined;
      const response = await fetch('/api/recognize', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ room_id: roomId, revision, mode: state.mode, model: state.model, detector, compare, strokes: state.strokes }) });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '提交失败，请稍候重试。');
    } catch (error) { notify(error.message || '识别请求失败，请检查连接。'); }
    finally { requestPending = false; refreshControls(); showResult(); scheduleAuto(); }
  }

  function connect() {
    if (reconnectTimer) clearTimeout(reconnectTimer);
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/ws/${encodeURIComponent(roomId)}?client_id=${encodeURIComponent(clientId)}`);
    socket = ws;
    ws.onopen = () => { reconnectDelay = 500; };
    ws.onmessage = (event) => {
      if (socket !== ws) return;
      let message; try { message = JSON.parse(event.data); } catch (_) { return; }
      if (message.type === 'error') {
        resetLocalStroke(); pendingStrokes = []; requestPending = false;
        if (state.active && state.active.owner === clientId) send({ type: 'cancel' });
        cancelAuto(); notify(message.message || '操作未能完成，请重试。'); refreshControls(); requestDraw(); showResult(); return;
      }
      if (message.type !== 'state' || !message.state) return;
      const incoming = message.state;
      const oldResult = state.result;
      const initial = !connected;
      state = { ...state, ...incoming };
      state.strokes = Array.isArray(state.strokes) ? state.strokes : [];
      roomId = state.room_id || roomId;
      if (pendingStrokes.length && Number.isSafeInteger(message.stroke_ack)) {
        pendingStrokes = pendingStrokes.filter(stroke => stroke.sequence > message.stroke_ack);
      }
      setConnection(true); applyMode(); requestDraw(); showResult();
      scheduleAuto();
      if (initial && studyMode && state.mode !== 'hanzi') send({type: 'config', mode: 'hanzi', model: 'traj_only'});
      if (initial) notify(displayMode ? '大屏已连接，等待平板书写。' : '准备好了。写下文字，点击识别；平板可通过右上角加入。');
      else if (state.result && state.result !== oldResult && state.result.revision === state.revision) notify(state.result.compare ? '模型对比已完成，每个结果都来自同一份输入。' : '识别完成。可继续补笔，或清空后写下一个。');
      else if (oldResult && !state.result && !state.active && !hasLocalInk()) notify(state.strokes.length ? '笔迹已更新，旧识别结果已清除。' : '画板已清空，等待新的书写。');
    };
    ws.onclose = () => {
      if (socket !== ws) return;
      resetLocalStroke(); pendingStrokes = []; requestPending = false;
      setConnection(false); cancelAuto();
      requestDraw(); showResult(); notify('连接暂时断开，正在恢复画板…');
      reconnectTimer = setTimeout(connect, reconnectDelay);
      reconnectDelay = Math.min(5000, reconnectDelay * 1.6);
    };
    ws.onerror = () => { /* close事件负责恢复，避免重复弹窗。 */ };
  }

  document.querySelectorAll('[data-mode]').forEach((button) => button.addEventListener('click', () => {
    const next = button.dataset.mode;
    if (next === state.mode || displayMode || !connected) return;
    cancelAuto(); send({ type: 'config', mode: next, model: modes[next].model });
    notify(`已切换至${modes[next].title}，写下新的笔迹。`);
  }));
  $('model-select').addEventListener('change', () => { cancelAuto(); send({ type: 'config', mode: state.mode, model: $('model-select').value }); notify('模型已切换，现有笔迹可重新识别。'); });
  $('detector-select').addEventListener('change', () => {
    cancelAuto();
    const detector = $('detector-select').value;
    if (send({ type: 'config', mode: state.mode, model: state.model, detector })) {
      notify(`已选择${detectorName(detector)}，现有笔迹可重新识别。`);
    } else {
      $('detector-select').value = state.detector;
    }
  });
  $('recognize-button').addEventListener('click', () => recognize(false));
  $('compare-button').addEventListener('click', () => recognize(true));
  $('traj-submit').addEventListener('click', submitStudy);
  $('undo-button').addEventListener('click', () => { cancelAuto(); if (send({ type: 'undo' })) notify('已撤销上一笔。'); });
  $('clear-button').addEventListener('click', () => { cancelAuto(); if (send({ type: 'clear' })) notify('画板已清空，可以开始新的书写。'); });
  $('auto-recognize').addEventListener('change', () => { cancelAuto(); notify($('auto-recognize').checked ? '自动识别已开启：最后一笔结束 1.2 秒后提交。' : '已切换为手动识别，适合多笔汉字。'); });
  document.addEventListener('keydown', (event) => {
    if ($('share-dialog').open || ['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName) || displayMode) return;
    if (event.key === 'Enter') { event.preventDefault(); studyMode ? submitStudy() : recognize(false); }
    if (event.key === 'Escape' && !state.active && !hasLocalInk()) { event.preventDefault(); $('clear-button').click(); }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z' && !state.active && !hasLocalInk()) { event.preventDefault(); $('undo-button').click(); }
  });
  $('display-button').addEventListener('click', () => {
    if (drawingPointer !== null) cancelStroke();
    cancelAuto();
    displayMode = !displayMode;
    const url = new URL(location.href); url.searchParams.set('room', roomId);
    if (displayMode) url.searchParams.set('view', 'display'); else url.searchParams.delete('view');
    history.replaceState(null, '', url); applyDisplay();
    notify(displayMode ? '大屏展示已开启。用平板书写，这里会自动同步。' : '已切回书写模式。');
  });

  function setShareAddress() {
    const selected = networkAddresses[Number($('network-select').value) || 0];
    if (!selected) return;
    currentShareUrl = selected.url;
    $('share-url').value = currentShareUrl;
    $('share-qr').src = selected.qr_url || `/api/qr?url=${encodeURIComponent(currentShareUrl)}`;
    $('open-display').href = selected.display_url || (() => { const url = new URL(currentShareUrl, location.origin); url.searchParams.set('view', 'display'); return url.href; })();
    $('network-note').textContent = selected.ip === '127.0.0.1' ? '当前只找到本机地址。请先将电脑连接到与平板相同的热点，再重新打开此窗口。' : '如果无法访问，请确认选择了对应热点的网卡地址；可使用项目内的局域网端口放行脚本。';
  }
  async function openShare() {
    const dialog = $('share-dialog');
    if (!dialog.open) dialog.showModal();
    $('network-select').replaceChildren(new Option('正在读取网络地址…', '0'));
    try {
      const response = await fetch(`/api/network?room_id=${encodeURIComponent(roomId)}`);
      if (!response.ok) throw new Error('网络地址读取失败');
      const data = await response.json();
      networkAddresses = data.addresses || [];
      if (!networkAddresses.length) networkAddresses = [{ name: '本机地址', ip: '127.0.0.1', url: data.local_url || `${location.origin}/?room=${encodeURIComponent(roomId)}` }];
      $('network-select').replaceChildren(...networkAddresses.map((address, index) => new Option(`${address.name || '局域网'} · ${address.ip || new URL(address.url).hostname}`, String(index))));
      const sameHost = networkAddresses.findIndex((address) => address.ip === location.hostname);
      if (sameHost >= 0) $('network-select').value = String(sameHost);
      networkLoaded = true; setShareAddress();
    } catch (error) { $('network-note').textContent = error.message; }
  }
  $('share-button').addEventListener('click', openShare);
  $('close-share').addEventListener('click', () => $('share-dialog').close());
  $('share-dialog').addEventListener('click', (event) => { if (event.target === $('share-dialog')) { const rect = event.target.getBoundingClientRect(); if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) event.target.close(); } });
  $('network-select').addEventListener('change', setShareAddress);
  $('copy-link').addEventListener('click', async () => {
    if (!currentShareUrl || !networkLoaded) return;
    try {
      if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(currentShareUrl);
      else { $('share-url').select(); if (!document.execCommand('copy')) throw new Error('copy unavailable'); }
      $('copy-link').textContent = '已复制'; setTimeout(() => { $('copy-link').textContent = '复制地址'; }, 1800);
    } catch (_) { $('share-url').select(); $('network-note').textContent = '请长按或手动复制上方网址。'; }
  });

  async function boot() {
    applyDisplay(); resizeCanvas(); refreshControls();
    $('canvas-unavailable').hidden = false;
    try {
      const response = await fetch('/api/status');
      if (!response.ok) throw new Error('服务状态读取失败');
      const data = await response.json();
      if (Array.isArray(data.models) && data.models.length) models = data.models;
      else {
        try { const modelResponse = await fetch('/api/models'); const modelData = await modelResponse.json(); if (Array.isArray(modelData.models) && modelData.models.length) models = modelData.models; } catch (_) { /*服务会在识别时检查模型可用性。*/ }
      }
      $('model-count').textContent = String(models.length);
      roomId = roomId || data.room_id || 'demo';
      const url = new URL(location.href); url.searchParams.set('room', roomId); history.replaceState(null, '', url);
      if (studyMode) {
        $('traj-study').hidden = false;
        $('traj-submit').hidden = false;
        $('recognize-button').hidden = true;
        $('compare-button').hidden = true;
        $('auto-recognize').closest('label').hidden = true;
        $('display-button').hidden = true;
        document.querySelector('.mode-nav').hidden = true;
        $('input-note').textContent = '按 Enter 提交，Esc 清空，Ctrl+Z 撤销。';
        study = await studyRequest();
        showStudyProgress();
      }
      applyMode(); connect();
    } catch (error) { notify(`${error.message}，2 秒后重试。`); setTimeout(boot, 2000); }
  }
  boot();
})();
