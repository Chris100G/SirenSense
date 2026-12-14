(function () {
  'use strict';

  var runtime = window.SirenSenseModelRuntime;
  var audio = window.SirenSenseAudio;
  var canvas = document.getElementById('board-canvas');
  var context = canvas && canvas.getContext('2d');
  var stageTitle = document.getElementById('stage-title');
  var stageDescription = document.getElementById('stage-description');
  var stageKicker = document.getElementById('stage-kicker');
  var stageMetrics = document.getElementById('stage-metrics');
  var modelSelect = document.getElementById('sim-model');
  var audioInput = document.getElementById('sim-audio');
  var analyzeButton = document.getElementById('sim-analyze');
  var resultElement = document.getElementById('sim-result');
  var componentInfo = document.getElementById('component-info');
  var stage = 0;
  var timer = null;
  var yaw = -0.55;
  var pitch = 0.48;
  var zoom = 1;
  var dragging = false;
  var pointer = null;
  var dragOrigin = null;
  var loadedModels = [];
  var activeMetadata = null;
  var actualPrediction = null;
  var actualFeature = null;
  var audioSamples = null;
  var audioOrigin = 'No audio loaded; simulation only';
  var lastFrameAt = 0;
  var reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var stages = [
    { title: 'AUDIO INPUT', component: 'microphone', description: 'The microphone module is the conceptual input. Upload a local clip to use real browser audio; otherwise this animated data path is illustrative only.' },
    { title: 'PREPROCESSING', component: 'mcu', description: 'The browser converts audio to mono 16 kHz, uses a 1-second window, and applies the same per-window feature normalization as training.' },
    { title: 'FEATURE EXTRACTION', component: 'feature', description: 'The shared browser preprocessing generates the actual 64 × 64 log-Mel tensor from an uploaded sample. The visualization is sampled from that tensor.' },
    { title: 'MODEL / QUANTIZATION', component: 'flash', description: 'Model file size and quantization are read from registry metadata. TensorFlow.js weight quantization does not imply full-INT8 browser activations.' },
    { title: 'TINYML INFERENCE', component: 'mcu', description: 'The selected TensorFlow.js model can run locally in the browser. Hardware execution is not performed by this simulator.' },
    { title: 'PREDICTION', component: 'ram', description: 'Prediction and confidence are shown only after a real browser-model inference. Demonstration mode does not invent a class or confidence.' },
    { title: 'ACCESSIBLE ALERT', component: 'led', description: 'A simulated status LED visualizes the actual browser result if one exists. LED colors are interface conventions, not physical telemetry.' }
  ];

  var components = [
    { id: 'microphone', shortLabel: 'MIC', name: 'Microphone input', position: [-3.6, 0.25, 0.46], size: [0.85, 0.85, 0.48], color: '#416d76', description: 'Conceptual audio input. The digital twin has no physical microphone; uploaded audio is decoded and processed by the browser.' },
    { id: 'mcu', shortLabel: 'ESP32 MCU', name: 'ESP32-WROOM-32 / inference engine', position: [-0.75, 0, 0.58], size: [2.35, 1.65, 0.8], color: '#d8ff68', description: 'Conceptual MCU and model runtime. Any live prediction here runs in TensorFlow.js in this browser, not on an ESP32.' },
    { id: 'flash', shortLabel: 'FLASH', name: 'Flash / model storage', position: [1.35, 1.05, 0.48], size: [0.95, 0.65, 0.38], color: '#4778a8', description: 'Represents nonvolatile model storage. A model file size is shown only when registered model metadata provides it.' },
    { id: 'ram', shortLabel: 'RAM', name: 'RAM', position: [1.35, 0.15, 0.48], size: [0.95, 0.65, 0.38], color: '#647a9b', description: 'Represents working memory. Peak RAM and ESP32 tensor-arena requirements are not measured by this browser simulation.' },
    { id: 'arena', shortLabel: 'ARENA', name: 'Tensor arena', position: [1.35, -0.75, 0.48], size: [0.95, 0.65, 0.38], color: '#8b6a9c', description: 'Tensor arena is a TensorFlow Lite Micro runtime concept. This site does not run TFLite Micro or allocate an ESP32 arena.' },
    { id: 'feature', shortLabel: 'LOG-MEL', name: 'Log-Mel feature view', position: [-0.1, -1.55, 0.48], size: [1.35, 0.8, 0.18], color: '#3e7770', description: 'The tile grid uses real extracted features from the uploaded file when available; without a file, no feature values are drawn.' },
    { id: 'led', shortLabel: 'LED', name: 'Output / alert LED', position: [3.45, -0.35, 0.52], size: [0.45, 0.45, 0.42], color: '#607064', description: 'Simulated output indicator. Its state reflects an actual browser prediction when one has been run; otherwise it remains idle.' }
  ];

  var faceIndices = [
    [0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
    [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]
  ];

  function project(point) {
    var cosYaw = Math.cos(yaw), sinYaw = Math.sin(yaw);
    var rotatedX = point[0] * cosYaw - point[1] * sinYaw;
    var rotatedY = point[0] * sinYaw + point[1] * cosYaw;
    var cosPitch = Math.cos(pitch), sinPitch = Math.sin(pitch);
    var cameraY = rotatedY * cosPitch - point[2] * sinPitch;
    var depth = rotatedY * sinPitch + point[2] * cosPitch;
    var scale = Math.min(canvas.width, canvas.height) * 0.105 * zoom;
    return {
      x: canvas.width * 0.49 + rotatedX * scale,
      y: canvas.height * 0.55 + cameraY * scale,
      depth: depth,
      scale: scale
    };
  }

  function drawWaveform() {
    var left = canvas.width * 0.05;
    var right = canvas.width * 0.35;
    var centerY = canvas.height * 0.87;
    context.fillStyle = '#d9e2dfb0';
    context.font = Math.max(10, canvas.width / 88) + 'px system-ui';
    if (!audioSamples) {
      context.fillText('UPLOAD AUDIO TO SHOW WAVEFORM', left, centerY);
      return;
    }
    context.beginPath();
    for (var index = 0; index < 280; index++) {
      var sourceIndex = Math.floor(index * audioSamples.length / 280);
      var x = left + (right - left) * index / 279;
      var y = centerY - audioSamples[sourceIndex] * canvas.height * 0.045;
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }
    context.strokeStyle = '#d8ff68';
    context.lineWidth = Math.max(1.5, canvas.width / 450);
    context.stroke();
    context.fillText('LOCAL AUDIO WAVEFORM · 16 kHz', left, centerY + canvas.height * 0.055);
  }

  function sirenThreshold() {
    try {
      var settings = JSON.parse(localStorage.getItem('sirensense-settings') || '{}');
      if (typeof settings.threshold === 'number') return Math.max(0.5, Math.min(0.95, settings.threshold));
    } catch (error) {
      console.warn('Siren threshold setting unavailable.', error);
    }
    return 0.75;
  }

  function sirenProbability() {
    if (!actualPrediction || !activeMetadata) return null;
    var sirenIndex = activeMetadata.class_labels.indexOf('siren');
    return sirenIndex < 0 ? null : actualPrediction.probabilities[sirenIndex];
  }

  function cubeFaces(item) {
    var x = item.position[0], y = item.position[1], z = item.position[2];
    var hx = item.size[0] / 2, hy = item.size[1] / 2, hz = item.size[2] / 2;
    var local = [
      [x - hx, y - hy, z - hz], [x + hx, y - hy, z - hz],
      [x + hx, y + hy, z - hz], [x - hx, y + hy, z - hz],
      [x - hx, y - hy, z + hz], [x + hx, y - hy, z + hz],
      [x + hx, y + hy, z + hz], [x - hx, y + hy, z + hz]
    ];
    var vertices = local.map(project);
    return faceIndices.map(function (indices, faceIndex) {
      var points = indices.map(function (index) { return vertices[index]; });
      var depth = points.reduce(function (sum, point) { return sum + point.depth; }, 0) / points.length;
      return { points: points, depth: depth, faceIndex: faceIndex, color: item.color };
    });
  }

  function shade(hex, amount) {
    var value = parseInt(hex.slice(1), 16);
    var red = Math.max(0, Math.min(255, ((value >> 16) & 255) + amount));
    var green = Math.max(0, Math.min(255, ((value >> 8) & 255) + amount));
    var blue = Math.max(0, Math.min(255, (value & 255) + amount));
    return 'rgb(' + red + ',' + green + ',' + blue + ')';
  }

  function drawCube(item) {
    cubeFaces(item).forEach(function (face) {
      var tone = face.faceIndex === 1 ? 34 : (face.faceIndex === 0 ? -25 : -8);
      context.beginPath();
      context.moveTo(face.points[0].x, face.points[0].y);
      for (var index = 1; index < face.points.length; index++) context.lineTo(face.points[index].x, face.points[index].y);
      context.closePath();
      context.fillStyle = shade(face.color, tone);
      context.fill();
      context.strokeStyle = '#9eaaa44d';
      context.lineWidth = Math.max(1, canvas.width / 900);
      context.stroke();
    });
  }

  function drawWire(from, to, color, width) {
    var a = project(from), b = project(to);
    context.beginPath();
    context.moveTo(a.x, a.y);
    context.lineTo(b.x, b.y);
    context.strokeStyle = color;
    context.lineWidth = width;
    context.lineCap = 'round';
    context.stroke();
  }

  function drawFeatureGrid() {
    var tile = components.find(function (item) { return item.id === 'feature'; });
    if (!actualFeature) {
      var center = project(tile.position);
      context.fillStyle = '#d9e2dfb0';
      context.font = Math.max(10, canvas.width / 78) + 'px system-ui';
      context.fillText('FEATURES: NO INPUT', center.x - 42, center.y);
      return;
    }
    var side = tile.size;
    var left = [-side[0] / 2, -side[1] / 2];
    var cols = 16, rows = 16;
    for (var row = 0; row < rows; row++) {
      for (var col = 0; col < cols; col++) {
        var featureIndex = (row * 4) * 64 + col * 4;
        var value = actualFeature[featureIndex];
        var normalized = Math.max(0, Math.min(1, (value + 3) / 6));
        var p1 = project([tile.position[0] + left[0] + col * side[0] / cols,
          tile.position[1] + left[1] + row * side[1] / rows, tile.position[2] + side[2] / 2 + 0.01]);
        var p2 = project([tile.position[0] + left[0] + (col + 1) * side[0] / cols,
          tile.position[1] + left[1] + row * side[1] / rows, tile.position[2] + side[2] / 2 + 0.01]);
        var p3 = project([tile.position[0] + left[0] + (col + 1) * side[0] / cols,
          tile.position[1] + left[1] + (row + 1) * side[1] / rows, tile.position[2] + side[2] / 2 + 0.01]);
        var p4 = project([tile.position[0] + left[0] + col * side[0] / cols,
          tile.position[1] + left[1] + (row + 1) * side[1] / rows, tile.position[2] + side[2] / 2 + 0.01]);
        context.beginPath();
        context.moveTo(p1.x, p1.y);
        context.lineTo(p2.x, p2.y);
        context.lineTo(p3.x, p3.y);
        context.lineTo(p4.x, p4.y);
        context.closePath();
        context.fillStyle = 'hsl(' + (145 + normalized * 80) + ' 82% ' + (22 + normalized * 38) + '%)';
        context.fill();
      }
    }
  }

  function drawWaveRings(time) {
    var mic = project(components[0].position);
    context.save();
    context.strokeStyle = '#78dcceaa';
    context.lineWidth = Math.max(1, canvas.width / 520);
    for (var ring = 0; ring < 3; ring++) {
      var radius = (8 + ((time / 35 + ring * 14) % 46)) * canvas.width / 900;
      context.beginPath();
      context.arc(mic.x + 22, mic.y, radius, -0.85, 0.85);
      context.stroke();
    }
    context.restore();
  }

  function drawFlow(time) {
    var route = [
      [-3.1, 0.15, 0.8], [-0.75, 0.05, 1.0], [-0.1, -1.4, 0.7],
      [1.35, 0.2, 0.85], [3.3, -0.35, 0.8]
    ];
    for (var index = 0; index < route.length - 1; index++) {
      drawWire(route[index], route[index + 1], '#8f9b8760', Math.max(2, canvas.width / 300));
    }
    var progress = ((time / 2200 + stage / stages.length) % 1) * (route.length - 1);
    var segment = Math.floor(progress);
    var fraction = progress - segment;
    var from = route[segment], to = route[Math.min(segment + 1, route.length - 1)];
    var point = [
      from[0] + (to[0] - from[0]) * fraction,
      from[1] + (to[1] - from[1]) * fraction,
      from[2] + (to[2] - from[2]) * fraction
    ];
    var projected = project(point);
    context.beginPath();
    context.arc(projected.x, projected.y, Math.max(4, canvas.width / 100), 0, Math.PI * 2);
    context.fillStyle = '#d8ff68';
    context.shadowColor = '#d8ff68';
    context.shadowBlur = 18;
    context.fill();
    context.shadowBlur = 0;
  }

  function drawBoard(time) {
    if (!context) return;
    var scale = window.devicePixelRatio || 1;
    var rect = canvas.getBoundingClientRect();
    var width = Math.max(1, Math.round(rect.width * scale));
    var height = Math.max(1, Math.round(rect.height * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.fillStyle = '#111718';
    context.fillRect(0, 0, canvas.width, canvas.height);
    var board = { id: 'board', name: 'ESP32 development board', position: [0, 0, 0.12], size: [8.6, 4.7, 0.24], color: '#35453d' };
    drawCube(board);
    for (var pin = 0; pin < 13; pin++) {
      var pinX = -3.8 + pin * 0.63;
      drawCube({ position: [pinX, -2.05, 0.35], size: [0.1, 0.24, 0.24], color: '#c4a767' });
      drawCube({ position: [pinX, 2.05, 0.35], size: [0.1, 0.24, 0.24], color: '#c4a767' });
    }
    var faces = [];
    components.forEach(function (item) {
      cubeFaces(item).forEach(function (face) {
        face.item = item;
        faces.push(face);
      });
    });
    faces.sort(function (a, b) { return a.depth - b.depth; }).forEach(function (face) {
      context.beginPath();
      context.moveTo(face.points[0].x, face.points[0].y);
      for (var pointIndex = 1; pointIndex < face.points.length; pointIndex++) {
        context.lineTo(face.points[pointIndex].x, face.points[pointIndex].y);
      }
      context.closePath();
      var sirenScore = sirenProbability();
      var isLed = face.item.id === 'led' && actualPrediction;
      var ledColor = !isLed ? face.item.color :
        (sirenScore >= sirenThreshold() ? '#ff4d55' :
          (sirenScore >= sirenThreshold() * 0.7 ? '#ffb84d' : '#77a9ff'));
      context.fillStyle = shade(ledColor, face.faceIndex === 1 ? 32 : (face.faceIndex === 0 ? -24 : -8));
      context.fill();
      context.strokeStyle = '#aab6ae70';
      context.lineWidth = Math.max(1, canvas.width / 900);
      context.stroke();
    });
    drawFlow(time);
    drawWaveRings(time);
    drawFeatureGrid();
    drawWaveform();

    components.forEach(function (item) {
      var position = project([item.position[0], item.position[1], item.position[2] + item.size[2] / 2 + 0.12]);
      context.font = '600 ' + Math.max(9, canvas.width / 92) + 'px system-ui';
      context.textAlign = 'center';
      context.fillStyle = '#f1f5ef';
      context.shadowColor = '#111718';
      context.shadowBlur = 4;
      context.fillText(item.shortLabel, position.x, position.y - 5);
      context.shadowBlur = 0;
    });
    context.textAlign = 'left';
    context.font = '700 ' + Math.max(10, canvas.width / 80) + 'px system-ui';
    context.fillStyle = '#d8ff68';
    context.fillText('SOFTWARE DIGITAL TWIN · NOT PHYSICAL TELEMETRY', 14 * scale, canvas.height - 16 * scale);

  }

  function setMetricRows(rows) {
    stageMetrics.textContent = '';
    rows.forEach(function (pair) {
      var row = document.createElement('div');
      var key = document.createElement('span');
      var value = document.createElement('strong');
      key.textContent = pair[0];
      value.textContent = pair[1];
      row.appendChild(key);
      row.appendChild(value);
      stageMetrics.appendChild(row);
    });
  }

  function render() {
    var item = stages[stage];
    stageKicker.textContent = (timer ? 'AUTO · ' : 'GUIDED · ') + 'STAGE ' + (stage + 1) + ' OF ' + stages.length;
    stageTitle.textContent = item.title;
    stageDescription.textContent = item.description;
    var modelName = activeMetadata ? activeMetadata.name : 'Demonstration only; no model loaded';
    var rows = [];
    if (stage === 0) rows = [['Audio source', audioOrigin], ['Channel/rate', actualFeature ? 'Mono · resampled to 16 kHz' : 'Not acquired'], ['Window', '1 second']];
    if (stage === 1) rows = [['Resampling', '16 kHz'], ['Windowing', '16,000 samples'], ['Normalization', 'Per-window']];
    if (stage === 2) rows = [['Feature format', '64 × 64 log-Mel'], ['Feature values', actualFeature ? 'Computed from uploaded audio' : 'Waiting for audio input']];
    if (stage === 3) rows = [['Active model', modelName], ['Quantization', activeMetadata ? activeMetadata.quantization || 'Not recorded' : 'Not available'], ['Model file size', activeMetadata && activeMetadata.model_size_bytes ? (activeMetadata.model_size_bytes / 1048576).toFixed(2) + ' MB' : 'Not recorded'], ['ESP32 tensor arena', 'Not measured']];
    if (stage === 4) rows = actualPrediction
      ? [['Execution', 'Actual browser TensorFlow.js'], ['Architecture', activeMetadata ? activeMetadata.architecture || 'Not recorded' : 'Not loaded'], ['Browser latency', actualPrediction.latency_ms.toFixed(2) + ' ms']]
      : [['Prediction', 'Not run'], ['Confidence', 'Not available'], ['Execution', 'Demonstration only']];
    if (stage === 5) rows = actualPrediction
      ? [['Predicted class', actualPrediction.label], ['Top-class confidence', (actualPrediction.confidence * 100).toFixed(1) + '%'], ['Siren confidence', (sirenProbability() * 100).toFixed(1) + '%']]
      : [['Prediction', 'Not run'], ['Confidence', 'Not available'], ['Execution', 'Demonstration only']];
    if (stage === 6) rows = [['Alert output', actualPrediction ? (sirenProbability() >= sirenThreshold() ? 'Siren alert indicator' : (sirenProbability() >= sirenThreshold() * 0.7 ? 'Uncertain / amber indicator' : 'No siren / blue indicator')) : 'Idle / no prediction'],
      ['Model file', activeMetadata && activeMetadata.model_size_bytes ? (activeMetadata.model_size_bytes / 1048576).toFixed(2) + ' MB' : 'Not recorded'],
      ['ESP32 RAM / tensor arena', 'Not measured; hardware simulation']];
    setMetricRows(rows);
    analyzeButton.disabled = !loadedModels.length || !audioInput.files || !audioInput.files.length;
    drawBoard(performance.now());
  }

  function pointDistance(a, b) {
    return Math.sqrt(Math.pow(a.x - b.x, 2) + Math.pow(a.y - b.y, 2));
  }

  function componentAt(clientX, clientY) {
    var rect = canvas.getBoundingClientRect();
    var px = (clientX - rect.left) * canvas.width / rect.width;
    var py = (clientY - rect.top) * canvas.height / rect.height;
    var nearest = components.reduce(function (best, item) {
      var p = project(item.position);
      var distance = pointDistance({ x: px, y: py }, p);
      return distance < best.distance ? { item: item, distance: distance } : best;
    }, { item: null, distance: Math.max(canvas.width, canvas.height) });
    return nearest.distance < Math.min(canvas.width, canvas.height) * 0.11 ? nearest.item : null;
  }

  async function loadModels() {
    try {
      loadedModels = await runtime.getAvailableModels();
      var catalog = await runtime.getCatalog();
      loadedModels.forEach(function (item) {
        var option = document.createElement('option');
        option.value = item.id;
        option.textContent = item.name;
        modelSelect.appendChild(option);
      });
      var unavailable = catalog.filter(function (item) {
        return !loadedModels.some(function (model) { return model.id === item.id; });
      });
      if (unavailable.length) {
        var group = document.createElement('optgroup');
        group.label = 'Unavailable targets · not browser-loadable here';
        unavailable.forEach(function (item) {
          var option = document.createElement('option');
          option.value = item.id;
          option.disabled = true;
          option.textContent = item.name + ' — unavailable';
          option.title = item.reason;
          group.appendChild(option);
        });
        modelSelect.appendChild(group);
      }
      var savedId = localStorage.getItem('sirensense-active-model');
      if (loadedModels.some(function (item) { return item.id === savedId; })) modelSelect.value = savedId;
      if (!loadedModels.length) {
        resultElement.textContent = 'Demonstration scenario only. The disabled selector entries are unavailable targets; no trained browser model is installed and no prediction or confidence is fabricated.';
      } else {
        var selected = loadedModels.find(function (item) { return item.id === modelSelect.value; }) || loadedModels[0];
        modelSelect.value = selected.id;
        await activateModel(selected.id);
      }
    } catch (error) {
      resultElement.textContent = 'Model registry unavailable; simulator remains in demonstration mode: ' + error.message;
      console.warn('Simulator model registry unavailable.', error);
    }
    render();
  }

  async function activateModel(id) {
    var record = await runtime.loadModel(id);
    localStorage.setItem('sirensense-active-model', id);
    activeMetadata = record.metadata;
    resultElement.textContent = 'Selected model loaded: ' + activeMetadata.name + '. Browser inference runs only after you submit an audio clip.';
    render();
    return record;
  }

  async function runAudioInference() {
    var file = audioInput.files && audioInput.files[0];
    if (!file) throw new Error('Choose a local audio file first.');
    var contextClass = window.AudioContext || window.webkitAudioContext;
    if (!contextClass) throw new Error('Web Audio is unavailable in this browser.');
    var contextAudio = new contextClass();
    try {
      var decoded = await contextAudio.decodeAudioData(await file.arrayBuffer());
      var mono = new Float32Array(decoded.length);
      for (var channelIndex = 0; channelIndex < decoded.numberOfChannels; channelIndex++) {
        var channel = decoded.getChannelData(channelIndex);
        for (var i = 0; i < channel.length; i++) mono[i] += channel[i] / decoded.numberOfChannels;
      }
      var samples = audio.resample(mono, decoded.sampleRate);
      var windowSamples = new Float32Array(16000);
      windowSamples.set(samples.subarray(0, Math.min(samples.length, windowSamples.length)));
      audioSamples = windowSamples;
      actualFeature = audio.extractMel(windowSamples);
      audioOrigin = 'Local audio file: ' + file.name;
      var record = await activateModel(modelSelect.value);
      var prediction = await runtime.predict(record, windowSamples);
      actualPrediction = prediction;
      resultElement.textContent = 'ACTUAL BROWSER INFERENCE — ' + record.metadata.name + ': ' +
        prediction.label + ' (' + (prediction.confidence * 100).toFixed(1) +
        '%), inference ' + prediction.latency_ms.toFixed(2) + ' ms. ESP32 execution remains simulated.';
      render();
    } finally {
      await contextAudio.close();
    }
  }

  function updateStage(direction) {
    stage = (stage + direction + stages.length) % stages.length;
    render();
  }

  function startAnimation() {
    if (timer) return;
    timer = window.setInterval(function () { updateStage(1); }, 2200);
    render();
  }

  function stopAnimation() {
    if (timer) window.clearInterval(timer);
    timer = null;
    render();
  }

  document.getElementById('sim-start').addEventListener('click', startAnimation);
  document.getElementById('sim-pause').addEventListener('click', stopAnimation);
  document.getElementById('sim-next').addEventListener('click', function () { updateStage(1); });
  document.getElementById('sim-reset').addEventListener('click', function () {
    stopAnimation();
    stage = 0;
    actualPrediction = null;
    actualFeature = null;
    audioSamples = null;
    audioOrigin = 'No audio loaded; simulation only';
    resultElement.textContent = loadedModels.length
      ? 'Model is loaded, but no prediction has been run.'
      : 'Demonstration mode: no prediction or confidence is fabricated.';
    render();
  });
  document.getElementById('sim-zoom-in').addEventListener('click', function () {
    zoom = Math.min(1.8, zoom * 1.12);
    drawBoard(performance.now());
  });
  document.getElementById('sim-zoom-out').addEventListener('click', function () {
    zoom = Math.max(0.65, zoom / 1.12);
    drawBoard(performance.now());
  });
  document.getElementById('sim-reset-view').addEventListener('click', function () {
    yaw = -0.55;
    pitch = 0.48;
    zoom = 1;
    drawBoard(performance.now());
  });
  modelSelect.addEventListener('change', function () {
    activateModel(modelSelect.value).catch(function (error) {
      resultElement.textContent = 'Model switch failed; the prior active model remains selected: ' + error.message;
      console.error('Simulator model switch failed.', error);
      render();
    });
  });
  audioInput.addEventListener('change', function () {
    analyzeButton.disabled = !loadedModels.length || !audioInput.files || !audioInput.files.length;
    actualPrediction = null;
    actualFeature = null;
    audioSamples = null;
    if (audioInput.files && audioInput.files.length) resultElement.textContent = 'Audio selected. Run browser inference to populate actual prediction and feature display.';
    render();
  });
  analyzeButton.addEventListener('click', function () {
    analyzeButton.disabled = true;
    runAudioInference().catch(function (error) {
      resultElement.textContent = 'Browser inference failed: ' + error.message;
      console.error('Simulator audio inference failed.', error);
    }).finally(function () {
      analyzeButton.disabled = !loadedModels.length || !audioInput.files || !audioInput.files.length;
    });
  });
  canvas.addEventListener('pointerdown', function (event) {
    dragging = true;
    pointer = event.pointerId;
    dragOrigin = { x: event.clientX, y: event.clientY, yaw: yaw, pitch: pitch };
    canvas.setPointerCapture(pointer);
  });
  canvas.addEventListener('pointermove', function (event) {
    if (!dragging || event.pointerId !== pointer) return;
    yaw = dragOrigin.yaw + (event.clientX - dragOrigin.x) * 0.009;
    pitch = Math.max(-0.2, Math.min(1.05, dragOrigin.pitch + (event.clientY - dragOrigin.y) * 0.008));
    drawBoard(performance.now());
  });
  canvas.addEventListener('pointerup', function (event) {
    if (event.pointerId !== pointer) return;
    var moved = Math.abs(event.clientX - dragOrigin.x) + Math.abs(event.clientY - dragOrigin.y);
    dragging = false;
    pointer = null;
    if (moved < 6) {
      var item = componentAt(event.clientX, event.clientY);
      if (item) {
        componentInfo.textContent = item.name + ': ' + item.description;
        var matchingStage = stages.findIndex(function (entry) { return entry.component === item.id; });
        if (matchingStage >= 0) {
          stage = matchingStage;
          render();
        }
      }
    }
  });
  canvas.addEventListener('pointercancel', function () { dragging = false; pointer = null; });
  canvas.addEventListener('wheel', function (event) {
    event.preventDefault();
    zoom = Math.max(0.65, Math.min(1.8, zoom * (event.deltaY < 0 ? 1.08 : 0.92)));
    drawBoard(performance.now());
  }, { passive: false });
  canvas.addEventListener('dblclick', function () { yaw = -0.55; pitch = 0.48; zoom = 1; drawBoard(performance.now()); });
  window.addEventListener('resize', function () { drawBoard(performance.now()); });
  window.addEventListener('pagehide', stopAnimation);

  window.requestAnimationFrame(function animate(time) {
    if (time - lastFrameAt < 33) {
      window.requestAnimationFrame(animate);
      return;
    }
    lastFrameAt = time;
    drawBoard(time);
    if (!reducedMotion) window.requestAnimationFrame(animate);
  });
  render();
  loadModels();
}());
