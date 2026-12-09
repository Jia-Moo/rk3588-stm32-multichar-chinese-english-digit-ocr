const els = {
  portSelect: document.getElementById("portSelect"),
  baudSelect: document.getElementById("baudSelect"),
  connectBtn: document.getElementById("connectBtn"),
  refreshBtn: document.getElementById("refreshBtn"),
  modelSelect: document.getElementById("modelSelect"),
  connectionLabel: document.getElementById("connectionLabel"),
  manualCommand: document.getElementById("manualCommand"),
  sendManualBtn: document.getElementById("sendManualBtn"),
  debugLog: document.getElementById("debugLog"),
  statusText: document.getElementById("statusText"),
  statusCount: document.getElementById("statusCount"),
  chatStatus: document.getElementById("chatStatus"),
  statusCommand: document.getElementById("statusCommand"),
  testResult: document.getElementById("testResult"),
  testDetail: document.getElementById("testDetail"),
  btnRecognize: document.getElementById("btnRecognize"),
  btnGetResult: document.getElementById("btnGetResult"),
  btnClear: document.getElementById("btnClear"),
  btnTestMnist: document.getElementById("btnTestMnist"),
  btnTestUser: document.getElementById("btnTestUser"),
  btnMulti: document.getElementById("btnMulti"),
  closeMultiBtn: document.getElementById("closeMultiBtn"),
  digitPreview: document.getElementById("digitPreview"),
  hanziPreview: document.getElementById("hanziPreview"),
  resultBig: document.getElementById("resultBig"),
  resultInfo: document.getElementById("resultInfo"),
  topkContent: document.getElementById("topkContent"),
  hanziCandidates: document.getElementById("hanziCandidates"),
  scoreChart: document.getElementById("scoreChart"),
  historyBody: document.getElementById("historyBody"),
  multiModal: document.getElementById("multi-hanzi-modal"),
  multiFullPreview: document.getElementById("multiFullPreview"),
  multiYoloPreview: document.getElementById("multiYoloPreview"),
  multiChars: document.getElementById("multiChars"),
  multiResultText: document.getElementById("multiResultText"),
  headerConnectionLamp: document.getElementById("headerConnectionLamp"),
  headerConnectionText: document.getElementById("headerConnectionText"),
  headerPort: document.getElementById("headerPort"),
  headerBaud: document.getElementById("headerBaud"),
  headerClock: document.getElementById("headerClock"),
};

let ws = null;
let reconnectTimer = null;
let pingTimer = null;
let clockTimer = null;

function appendDebugLine(direction, line, protocol = "raw", note = "") {
  const row = document.createElement("div");
  row.className = `log-line ${direction || "sys"}`;
  const suffix = note ? ` | ${note}` : "";
  row.textContent = `[${new Date().toLocaleTimeString("zh-CN", { hour12: false })}] [${protocol}] ${line}${suffix}`;
  els.debugLog.appendChild(row);
  els.debugLog.scrollTop = els.debugLog.scrollHeight;

  if (direction === "tx") {
    els.statusCommand.textContent = line;
  } else if (direction === "err") {
    els.statusCommand.textContent = `ERROR: ${line}`;
  }
}

function setResultInfo(confidenceText, modelName, timeText) {
  els.resultInfo.innerHTML = `置信度: ${confidenceText}<br>模型: ${modelName}<br>耗时: ${timeText}`;
}

function formatTestSetName(name) {
  const upper = String(name || "").toUpperCase();
  if (upper === "MNIST") {
    return "MNIST";
  }
  if (upper === "USER") {
    return "用户样本";
  }
  if (upper === "EMNIST") {
    return "EMNIST";
  }
  return upper || "测试集";
}

function formatTestResultLine(line) {
  if (!line) {
    return "未开始";
  }

  const parts = String(line).trim().split(/\s+/);
  if (parts[0] !== "TEST_RESULT" || parts.length < 6) {
    return line;
  }

  const setName = formatTestSetName(parts[1]);
  const total = parts[2];
  const correct = parts[3];
  const accuracy = parts[4];
  const avgTime = parts[5];
  return `${setName} 测试完成：共 ${total} 张，正确 ${correct} 张，成功率 ${accuracy}%，平均耗时 ${avgTime} us`;
}

function formatTestLogLine(line) {
  if (!line) {
    return "";
  }

  const parts = String(line).trim().split(/\s+/);
  if (!parts.length) {
    return line;
  }

  if (parts[0] === "TEST_PROGRESS" && parts.length >= 4) {
    return `${formatTestSetName(parts[1])} 测试进度：${parts[2]} / ${parts[3]}`;
  }

  if (parts[0] === "TEST_DETAIL" && parts.length >= 6) {
    const setName = formatTestSetName(parts[1]);
    const index = parts[2];
    const truth = parts[3];
    const predicted = parts[4];
    const passed = parts[5].toUpperCase() === "OK";
    return `${setName} 第 ${index} 张：真实值 ${truth}，预测值 ${predicted}，${passed ? "识别正确" : "识别错误"}`;
  }

  if (parts[0] === "TEST_RESULT") {
    return formatTestResultLine(line);
  }

  return line;
}

function setTestDetailLines(lines) {
  els.testDetail.textContent = lines.join("\n");
  els.testDetail.scrollTop = els.testDetail.scrollHeight;
}

function appendTestDetailLine(line) {
  const formatted = formatTestLogLine(line);
  if (!formatted) {
    return;
  }

  els.testDetail.textContent += `${els.testDetail.textContent ? "\n" : ""}${formatted}`;
  els.testDetail.scrollTop = els.testDetail.scrollHeight;
}

function renderChatStatus(chatStatus) {
  const configured = Boolean(chatStatus.configured);
  const model = chatStatus.model || "--";
  const historyCount = chatStatus.history_count || 0;
  const lastError = chatStatus.last_error || "";
  let text = `Chat: ${configured ? "ready" : "not configured"} | model=${model} | ctx=${historyCount}`;
  if (lastError) {
    text += ` | err=${lastError}`;
  }
  els.chatStatus.textContent = text;
}

function renderTopk(items) {
  if (!items.length) {
    els.topkContent.innerHTML = `<div class="empty-cell">尚未识别</div>`;
    els.scoreChart.innerHTML = "";
    return;
  }

  els.topkContent.innerHTML = items
    .slice(0, 5)
    .map((item, index) => `
      <div class="topk-item">
        <div class="topk-rank">TOP ${index + 1}</div>
        <div class="topk-score">
          <div class="topk-char">${item.label}</div>
          <div class="topk-bar"><span style="width:${Math.max(item.percent, 2)}%"></span></div>
        </div>
        <div class="topk-percent">${item.percent.toFixed(1)}%</div>
      </div>
    `)
    .join("");

  els.scoreChart.innerHTML = items
    .map((item) => `
      <div class="score-bar-wrap">
        <div class="score-bar" style="height:${Math.max(item.percent * 1.55, 4)}px"></div>
        <div class="score-label">${item.label}</div>
        <div class="score-value">${item.percent.toFixed(1)}%</div>
      </div>
    `)
    .join("");
}

function renderCandidates(items) {
  if (!items.length) {
    els.hanziCandidates.innerHTML = "";
    return;
  }

  els.hanziCandidates.innerHTML = items
    .map((item, index) => `<div class="candidate-chip">Top${index + 1}: ${item.char} ${Number(item.conf).toFixed(1)}%</div>`)
    .join("");
}

function renderHistory(history) {
  if (!history.length) {
    els.historyBody.innerHTML = `<tr><td colspan="7" class="empty-cell">暂无记录</td></tr>`;
    return;
  }

  els.historyBody.innerHTML = history
    .map((row, index) => `
      <tr>
        <td>${index + 1}</td>
        <td>${row.time || ""}</td>
        <td>${row.result || ""}</td>
        <td>${row.confidence != null ? `${Number(row.confidence).toFixed(1)}%` : ""}</td>
        <td>${row.model || ""}</td>
        <td>${row.time_us || ""}</td>
        <td class="history-top3">${(row.top3 || "").replaceAll("\n", "<br>")}</td>
      </tr>
    `)
    .join("");
}

function renderMultiResult(message) {
  els.multiResultText.textContent = `结果: ${message.text || ""} | 耗时: ${message.time_ms || 0} ms`;
  if (message.previews?.full_render) {
    els.multiFullPreview.src = message.previews.full_render;
  }
  if (message.previews?.yolo_boxes) {
    els.multiYoloPreview.src = message.previews.yolo_boxes;
  }

  const charPreviews = message.previews?.chars || [];
  const items = message.items || [];
  els.multiChars.innerHTML = charPreviews
    .map((url, index) => {
      const item = items[index] || {};
      const charText = item.char || "--";
      const confText = item.conf != null ? `${Number(item.conf).toFixed(1)}%` : "--";
      return `
        <div class="multi-char-card">
          <img src="${url}" alt="char">
          <div class="multi-char-meta">${charText} | ${confText}</div>
        </div>
      `;
    })
    .join("");
}

function applyStatus(status) {
  const connected = Boolean(status.connected);
  const portText = status.port || "--";
  const baudText = status.baudrate || 115200;

  els.connectionLabel.textContent = connected ? "已连接" : "未连接";
  els.connectionLabel.classList.toggle("online", connected);
  els.connectionLabel.classList.toggle("offline", !connected);
  els.connectBtn.textContent = connected ? "断开" : "连接";

  els.headerConnectionLamp.classList.toggle("online", connected);
  els.headerConnectionText.textContent = connected ? "在线" : "离线";
  els.headerPort.textContent = portText;
  els.headerBaud.textContent = String(baudText);

  if (connected) {
    els.statusText.textContent = `已连接 ${portText} @ ${baudText}`;
  } else {
    els.statusText.textContent = "未连接";
  }

  if (status.last_error) {
    els.statusText.textContent += ` | 错误: ${status.last_error}`;
  }

  els.statusCount.textContent = `RX: ${status.rx_lines || 0} / TX: ${status.tx_lines || 0} / 累计识别: ${status.recognize_count || 0}`;
  renderChatStatus(status.chat_status || {});

  const availableModels = status.available_models || [];
  const selectedModel = status.selected_model || "";
  const previousValue = els.modelSelect.value;
  els.modelSelect.innerHTML = "";

  if (!availableModels.length) {
    els.modelSelect.innerHTML = `<option value="">No model</option>`;
  } else {
    for (const name of availableModels) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      els.modelSelect.appendChild(option);
    }
  }

  if (availableModels.includes(selectedModel)) {
    els.modelSelect.value = selectedModel;
  } else if (availableModels.includes(previousValue)) {
    els.modelSelect.value = previousValue;
  }

  els.btnMulti.classList.toggle("active", Boolean(status.multi_mode));

  if (status.current_result) {
    const result = status.current_result;
    els.resultBig.textContent = result.char || "--";
    const confidence = result.confidence != null ? `${(result.confidence * 100.0).toFixed(2)}%` : "--";
    const modelName = result.model_name || "--";
    const timeUs = result.time_us != null ? `${result.time_us} us` : "--";
    setResultInfo(confidence, modelName, timeUs);
  }

  if (status.current_image?.url) {
    els.digitPreview.src = status.current_image.url;
  }

  if (status.hanzi_result?.previews?.raw) {
    els.hanziPreview.src = status.hanzi_result.previews.raw;
  }

  renderTopk(status.current_topk || []);
  renderHistory(status.history || []);
  renderCandidates(status.hanzi_candidates || []);

  if (status.multi_hanzi_result) {
    renderMultiResult(status.multi_hanzi_result);
  }

  if (status.test_status) {
    els.testResult.textContent = formatTestResultLine(status.test_status.summary || "");
    setTestDetailLines((status.test_status.details || []).map((line) => formatTestLogLine(line)).filter(Boolean));
  }
}

function openMultiModal() {
  els.multiModal.classList.remove("hidden");
}

function closeMultiModal() {
  els.multiModal.classList.add("hidden");
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || `HTTP ${response.status}`);
  }

  return response.json();
}

async function refreshPorts() {
  const data = await api("/api/ports");
  const ports = data.ports || [];
  const currentValue = els.portSelect.value;
  els.portSelect.innerHTML = "";

  if (!ports.length) {
    els.portSelect.innerHTML = `<option value="">No COM port</option>`;
    return;
  }

  for (const port of ports) {
    const option = document.createElement("option");
    option.value = port;
    option.textContent = port;
    if (port === currentValue) {
      option.selected = true;
    }
    els.portSelect.appendChild(option);
  }
}

async function connectSerial() {
  const data = await api("/api/serial/open", {
    method: "POST",
    body: JSON.stringify({
      port: els.portSelect.value,
      baudrate: Number(els.baudSelect.value || 115200),
    }),
  });
  applyStatus(data.status);
  appendDebugLine("sys", data.message, "system");
}

async function disconnectSerial() {
  const data = await api("/api/serial/close", { method: "POST" });
  applyStatus(data.status);
  appendDebugLine("sys", "Serial disconnected", "system");
}

async function sendManualCommand() {
  const line = els.manualCommand.value.trim();
  if (!line) {
    return;
  }

  const data = await api("/api/serial/write", {
    method: "POST",
    body: JSON.stringify({ line }),
  });
  appendDebugLine("sys", data.message, "system");
  els.manualCommand.value = "";
}

async function sendQtCommand(command) {
  const data = await api("/api/serial/write", {
    method: "POST",
    body: JSON.stringify({ line: command }),
  });
  appendDebugLine("sys", data.message, "qt_button");
}

async function applyModel() {
  const data = await api("/api/model/select", {
    method: "POST",
    body: JSON.stringify({ name: els.modelSelect.value }),
  });
  applyStatus(data.status);
  appendDebugLine("sys", `Model selected: ${els.modelSelect.value}`, "model");
}

async function toggleMultiMode() {
  const enable = !els.btnMulti.classList.contains("active");
  const data = await api("/api/model/multi-mode", {
    method: "POST",
    body: JSON.stringify({ enabled: enable }),
  });
  applyStatus(data.status);
  appendDebugLine("sys", enable ? "Multi-hanzi mode enabled" : "Multi-hanzi mode disabled", "multi_mode");
  if (enable) {
    openMultiModal();
  }
}

function updateClock() {
  const now = new Date();
  els.headerClock.textContent = now.toLocaleTimeString("zh-CN", { hour12: false });
}

function connectWebSocket() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${protocol}://${location.host}/ws`);

  ws.onopen = () => {
    appendDebugLine("sys", "WebSocket connected", "system");
    if (reconnectTimer !== null) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  };

  ws.onclose = () => {
    appendDebugLine("err", "WebSocket disconnected, retry in 2s", "system");
    if (reconnectTimer === null) {
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connectWebSocket();
      }, 2000);
    }
  };

  ws.onerror = () => {
    appendDebugLine("err", "WebSocket error", "system");
  };

  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);

    if (message.type === "status") {
      applyStatus(message);
      return;
    }

    if (message.type === "serial_log") {
      appendDebugLine(message.direction, message.line, message.protocol, message.note);
      return;
    }

    if (message.type === "digit_result") {
      const result = message.result;
      els.resultBig.textContent = result.char || "--";
      setResultInfo(`${(result.confidence * 100.0).toFixed(2)}%`, result.model_name, `${result.time_us} us`);
      return;
    }

    if (message.type === "digit_image") {
      els.digitPreview.src = message.url;
      return;
    }

    if (message.type === "score_update") {
      renderTopk(message.scores || []);
      return;
    }

    if (message.type === "history_update") {
      renderHistory(message.history || []);
      return;
    }

    if (message.type === "hanzi_result") {
      els.resultBig.textContent = message.candidates?.[0]?.char || "--";
      setResultInfo(`${(message.candidates?.[0]?.conf || 0).toFixed(1)}%`, message.model_name, `${message.time_ms} ms`);
      renderCandidates(message.candidates || []);
      return;
    }

    if (message.type === "hanzi_preview") {
      if (message.previews?.raw) {
        els.hanziPreview.src = message.previews.raw;
      }
      return;
    }

    if (message.type === "multi_hanzi_result") {
      renderMultiResult(message);
      openMultiModal();
      return;
    }

    if (message.type === "test_result") {
      els.testResult.textContent = formatTestResultLine(message.line);
      return;
    }

    if (message.type === "test_progress" || message.type === "test_detail") {
      appendTestDetailLine(message.line);
    }
  };

  if (pingTimer === null) {
    pingTimer = setInterval(() => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send("ping");
      }
    }, 15000);
  }
}

function bindEvents() {
  els.refreshBtn.onclick = () => refreshPorts().catch((err) => appendDebugLine("err", err.message, "system"));
  els.connectBtn.onclick = () => {
    const action = els.connectBtn.textContent === "断开" ? disconnectSerial() : connectSerial();
    action.catch((err) => appendDebugLine("err", err.message, "system"));
  };
  els.sendManualBtn.onclick = () => sendManualCommand().catch((err) => appendDebugLine("err", err.message, "system"));
  els.modelSelect.onchange = () => applyModel().catch((err) => appendDebugLine("err", err.message, "model"));
  els.btnRecognize.onclick = () => sendQtCommand("RECOGNIZE").catch((err) => appendDebugLine("err", err.message, "qt_button"));
  els.btnGetResult.onclick = () => sendQtCommand("GET_RESULT").catch((err) => appendDebugLine("err", err.message, "qt_button"));
  els.btnClear.onclick = () => sendQtCommand("CLEAR").catch((err) => appendDebugLine("err", err.message, "qt_button"));
  els.btnTestMnist.onclick = () => {
    setTestDetailLines([]);
    els.testResult.textContent = "MNIST 测试中...";
    sendQtCommand("TEST_MNIST").catch((err) => appendDebugLine("err", err.message, "qt_button"));
  };
  els.btnTestUser.onclick = () => {
    setTestDetailLines([]);
    els.testResult.textContent = "用户样本测试中...";
    sendQtCommand("TEST_USER").catch((err) => appendDebugLine("err", err.message, "qt_button"));
  };
  els.btnMulti.onclick = () => toggleMultiMode().catch((err) => appendDebugLine("err", err.message, "multi_mode"));
  els.closeMultiBtn.onclick = closeMultiModal;
}

async function init() {
  updateClock();
  if (clockTimer === null) {
    clockTimer = setInterval(updateClock, 1000);
  }
  await refreshPorts();
  const status = await api("/api/status");
  applyStatus(status);
  bindEvents();
  connectWebSocket();
}

init().catch((err) => appendDebugLine("err", err.message, "system"));
