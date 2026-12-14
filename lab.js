(function () {
  'use strict';

  var runtime = window.SirenSenseModelRuntime;
  var audio = window.SirenSenseAudio;
  var models = [];
  var catalog = [];
  var activeRecord = null;
  var select = document.getElementById('model-select');
  var compareSelect = document.getElementById('compare-select');
  var audioInput = document.getElementById('lab-audio');
  var loadButton = document.getElementById('model-load');
  var testButton = document.getElementById('model-test');
  var compareButton = document.getElementById('model-compare');
  var details = document.getElementById('model-details');
  var status = document.getElementById('model-status');
  var output = document.getElementById('prediction-output');
  var table = document.getElementById('model-table');

  function displayValue(value, unit) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return 'Not recorded';
    return value + (unit || '');
  }

  function sizeText(bytes) {
    if (!Number.isFinite(Number(bytes))) return 'Not recorded';
    return (Number(bytes) / 1048576).toFixed(2) + ' MB';
  }

  function percentage(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return 'Not recorded';
    return (Number(value) * 100).toFixed(1) + '%';
  }

  function renderDetails(item) {
    details.textContent = '';
    if (!item) {
      details.textContent = 'No trained browser model is currently installed.';
      return;
    }
    var metrics = item.metrics || {};
    var rows = [
      ['Architecture', item.architecture || 'Not recorded'],
      ['Input', '16 kHz mono · 1 s · 64 × 64 log-Mel'],
      ['Quantization', item.quantization || 'Not recorded'],
      ['Validation-selected alert threshold', percentage(item.decision_threshold)],
      ['Export size', sizeText(item.model_size_bytes)],
      ['Accuracy', percentage(metrics.accuracy)],
      ['Siren precision / recall / F1', [
        percentage(metrics.siren_precision),
        percentage(metrics.siren_recall),
        percentage(metrics.siren_f1)
      ].join(' / ')],
      ['Inference latency', displayValue(metrics.latency_ms, ' ms')],
      ['Latency environment', metrics.latency_environment || 'Not recorded'],
      ['Memory', item.memory_description || 'Not recorded']
    ];
    rows.forEach(function (pair) {
      var row = document.createElement('div');
      var key = document.createElement('span');
      var value = document.createElement('strong');
      key.textContent = pair[0];
      value.textContent = pair[1];
      row.appendChild(key);
      row.appendChild(value);
      details.appendChild(row);
    });
  }

  function renderTable() {
    table.textContent = '';
    if (!models.length) {
      if (!catalog.length) {
        var empty = document.createElement('tr');
        var cell = document.createElement('td');
        cell.colSpan = 7;
        cell.textContent = 'No validated TensorFlow.js model artifacts or model targets are registered.';
        empty.appendChild(cell);
        table.appendChild(empty);
        return;
      }
      catalog.forEach(function (item) {
        var row = document.createElement('tr');
        [
          item.name + ' (unavailable)',
          item.architecture || 'Not recorded',
          item.format || 'Not recorded',
          'Not exported',
          'Not measured',
          'Not measured',
          'Not measured'
        ].forEach(function (text) {
          var cell = document.createElement('td');
          cell.textContent = text;
          row.appendChild(cell);
        });
        table.appendChild(row);
      });
      return;
    }
    models.forEach(function (item) {
      var metrics = item.metrics || {};
      var row = document.createElement('tr');
      [
        item.name,
        item.architecture || 'Not recorded',
        item.quantization || 'Not recorded',
        sizeText(item.model_size_bytes),
        percentage(metrics.accuracy),
        percentage(metrics.siren_recall),
        displayValue(metrics.latency_ms, ' ms')
      ].forEach(function (text) {
        var cell = document.createElement('td');
        cell.textContent = text;
        row.appendChild(cell);
      });
      table.appendChild(row);
    });
  }

  function populateSelect(target, includeCurrent) {
    target.textContent = '';
    if (!models.length) {
      var placeholder = document.createElement('option');
      placeholder.value = '';
      placeholder.disabled = true;
      placeholder.selected = true;
      placeholder.textContent = 'No validated browser model exported — targets below are unavailable';
      target.appendChild(placeholder);
      var browserTargets = catalog.filter(function (item) { return item.target === 'browser'; });
      if (browserTargets.length) {
        var group = document.createElement('optgroup');
        group.label = 'Browser models · no validated browser export';
        browserTargets.forEach(function (item) {
          var option = document.createElement('option');
          option.value = item.id;
          option.disabled = true;
          option.textContent = item.name + ' — unavailable';
          option.title = item.reason;
          group.appendChild(option);
        });
        target.appendChild(group);
      }
    } else {
      models.forEach(function (item) {
        var option = document.createElement('option');
        option.value = item.id;
        option.textContent = item.name;
        target.appendChild(option);
      });
      if (includeCurrent && models.length > 1) {
        target.value = models.find(function (item) { return item.id !== select.value; }).id;
      }
    }
    target.disabled = false;
  }

  function renderCatalog() {
    var container = document.getElementById('model-catalog');
    container.textContent = '';
    var unavailable = catalog.filter(function (item) {
      return !models.some(function (model) { return model.id === item.id; });
    });
    if (!unavailable.length) return;

    var heading = document.createElement('h3');
    heading.textContent = 'Model targets';
    var note = document.createElement('p');
    note.textContent = 'Unavailable targets are not selectable here. TFLite files are exported for embedded runtimes, but this browser has no TFLite Web runtime; only validated TensorFlow.js models can be loaded.';
    container.appendChild(heading);
    container.appendChild(note);
    var list = document.createElement('div');
    list.className = 'model-catalog-list';
    unavailable.forEach(function (item) {
      var card = document.createElement('article');
      var title = document.createElement('h4');
      var architecture = document.createElement('p');
      var format = document.createElement('p');
      var reason = document.createElement('p');
      title.textContent = item.name + ' · unavailable';
      architecture.textContent = 'Architecture: ' + (item.architecture || 'Not recorded');
      format.textContent = 'Format: ' + (item.format || 'Not recorded');
      reason.textContent = item.reason;
      card.appendChild(title);
      card.appendChild(architecture);
      card.appendChild(format);
      card.appendChild(reason);
      list.appendChild(card);
    });
    container.appendChild(list);
  }

  async function loadSelectedModel() {
    var id = select.value;
    if (!id) return;
    loadButton.disabled = true;
    status.textContent = 'Loading model weights and validating input/output shapes…';
    try {
      var record = await runtime.loadModel(id);
      localStorage.setItem('sirensense-active-model', id);
      activeRecord = record;
      renderDetails(record.metadata);
      status.textContent = 'Loaded and validated ' + record.metadata.name + '. The Detector page will use this model next time it opens.';
      output.textContent = 'Model is ready. Choose a local audio file to run inference.';
    } catch (error) {
      status.textContent = 'Model load failed; the prior active model was kept: ' + error.message;
      console.error('Selected SirenSense model failed to load.', error);
    } finally {
      loadButton.disabled = models.length === 0;
      testButton.disabled = !activeRecord;
      compareButton.disabled = !activeRecord || models.length < 2;
    }
  }

  async function decodeAudioFile(file) {
    if (!file || !file.type || file.type.indexOf('audio/') !== 0) throw new Error('Choose a supported local audio file.');
    if (file.size > 30 * 1024 * 1024) throw new Error('Choose an audio file smaller than 30 MB.');
    var AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error('Web Audio decoding is not supported in this browser.');
    var context = new AudioContextClass();
    try {
      var decoded = await context.decodeAudioData(await file.arrayBuffer());
      var mono = new Float32Array(decoded.length);
      for (var channelIndex = 0; channelIndex < decoded.numberOfChannels; channelIndex++) {
        var channel = decoded.getChannelData(channelIndex);
        for (var sampleIndex = 0; sampleIndex < channel.length; sampleIndex++) {
          mono[sampleIndex] += channel[sampleIndex] / decoded.numberOfChannels;
        }
      }
      var samples = audio.resample(mono, decoded.sampleRate);
      var windows = [];
      var step = 8000;
      for (var start = 0; start < samples.length; start += step) {
        if (windows.length >= 120) throw new Error('Clip exceeds the 120-window analysis limit. Use a shorter sample.');
        var windowSamples = new Float32Array(16000);
        windowSamples.set(samples.subarray(start, Math.min(start + windowSamples.length, samples.length)));
        windows.push(windowSamples);
      }
      if (!windows.length) throw new Error('The audio file contains no samples.');
      return windows;
    } finally {
      await context.close();
    }
  }

  async function inferWindows(record, windows) {
    var probabilitySums = new Array(record.metadata.class_labels.length).fill(0);
    var totalLatency = 0;
    for (var index = 0; index < windows.length; index++) {
      var prediction = await runtime.predict(record, windows[index]);
      prediction.probabilities.forEach(function (value, classIndex) {
        probabilitySums[classIndex] += value;
      });
      totalLatency += prediction.latency_ms;
    }
    var probabilities = probabilitySums.map(function (sum) { return sum / windows.length; });
    var bestIndex = probabilities.reduce(function (best, value, index) {
      return value > probabilities[best] ? index : best;
    }, 0);
    var sirenIndex = record.metadata.class_labels.indexOf('siren');
    var notSirenIndex = record.metadata.class_labels.indexOf('not_siren');
    var decisionThreshold = Number.isFinite(record.metadata.decision_threshold)
      ? record.metadata.decision_threshold
      : 0.5;
    if (sirenIndex >= 0 && notSirenIndex >= 0) {
      bestIndex = probabilities[sirenIndex] >= decisionThreshold ? sirenIndex : notSirenIndex;
    }
    return {
      label: record.metadata.class_labels[bestIndex],
      confidence: probabilities[bestIndex],
      siren_probability: probabilities[sirenIndex],
      decision_threshold: decisionThreshold,
      latency_ms: totalLatency / windows.length
    };
  }

  function presentPrediction(modelName, result) {
    return modelName + ': ' + result.label + ' (' + (result.confidence * 100).toFixed(1) +
      '% confidence, siren probability ' + (result.siren_probability * 100).toFixed(1) +
      '%, threshold ' + (result.decision_threshold * 100).toFixed(0) +
      '%), mean inference ' + result.latency_ms.toFixed(2) + ' ms per window.';
  }

  async function testActiveModel(compare) {
    if (!activeRecord) throw new Error('Load a model before testing.');
    var file = audioInput.files && audioInput.files[0];
    if (!file) throw new Error('Choose an audio file first.');
    testButton.disabled = true;
    compareButton.disabled = true;
    output.textContent = 'Decoding audio locally and preparing identical 16 kHz windows…';
    try {
      var windows = await decodeAudioFile(file);
      var activeResult = await inferWindows(activeRecord, windows);
      if (!compare) {
        output.textContent = presentPrediction(activeRecord.metadata.name, activeResult);
        return;
      }
      var secondId = compareSelect.value;
      if (!secondId || secondId === activeRecord.metadata.id) throw new Error('Choose a different second model to compare.');
      var secondRecord = await runtime.loadModel(secondId);
      var secondResult = await inferWindows(secondRecord, windows);
      output.textContent = 'Same audio (' + windows.length + ' windows): ' +
        presentPrediction(activeRecord.metadata.name, activeResult) + ' ' +
        presentPrediction(secondRecord.metadata.name, secondResult);
    } catch (error) {
      output.textContent = 'Inference failed: ' + error.message;
      console.error('SirenSense Model Lab inference failed.', error);
    } finally {
      testButton.disabled = !activeRecord;
      compareButton.disabled = !activeRecord || models.length < 2;
    }
  }

  async function initialize() {
    try {
      models = await runtime.getAvailableModels();
      catalog = await runtime.getCatalog();
      renderTable();
      populateSelect(select, false);
      populateSelect(compareSelect, true);
      renderCatalog();
      if (!models.length) {
        status.textContent = 'No trained browser model is installed. Disabled targets are not loadable as TensorFlow.js models; check the Pages export or use the training notebooks to create weights.';
        renderDetails(null);
        return;
      }
      select.disabled = false;
      audioInput.disabled = false;
      loadButton.disabled = false;
      testButton.disabled = false;
      compareButton.disabled = models.length < 2;
      var selectedId = localStorage.getItem('sirensense-active-model');
      if (models.some(function (item) { return item.id === selectedId; })) select.value = selectedId;
      renderDetails(models.find(function (item) { return item.id === select.value; }));
      loadButton.addEventListener('click', loadSelectedModel);
      select.addEventListener('change', function () {
        renderDetails(models.find(function (item) { return item.id === select.value; }));
        if (models.length > 1 && compareSelect.value === select.value) {
          compareSelect.value = models.find(function (item) { return item.id !== select.value; }).id;
        }
      });
      testButton.addEventListener('click', function () {
        testActiveModel(false).catch(function (error) { output.textContent = error.message; });
      });
      compareButton.addEventListener('click', function () {
        testActiveModel(true).catch(function (error) { output.textContent = error.message; });
      });
      var current = models.find(function (item) { return item.id === selectedId; });
      testButton.disabled = !current;
      if (current) await loadSelectedModel();
      else status.textContent = 'Choose a model and load it to switch browser inference.';
    } catch (error) {
      status.textContent = 'Model registry could not be read: ' + error.message;
      console.error('SirenSense model registry unavailable.', error);
    }
  }

  document.addEventListener('DOMContentLoaded', initialize);
}());
