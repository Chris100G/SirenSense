(function () {
  'use strict';

  var registryUrl = './model/registry.json';
  var loadedModels = Object.create(null);

  async function getRegistry() {
    var response = await fetch(registryUrl, { cache: 'no-store' });
    if (!response.ok) throw new Error('Model registry request failed (' + response.status + ').');
    var registry = await response.json();
    if (!registry || !Array.isArray(registry.models)) throw new Error('Model registry format is invalid.');
    return registry;
  }

  function isBrowserModel(item) {
    return item && item.validated === true &&
      (item.runtime === 'tfjs_layers' || item.runtime === 'tensorflowjs') &&
      typeof item.url === 'string' && Array.isArray(item.input_shape) &&
      item.input_shape.join(',') === '64,64,1' &&
      item.sample_rate === 16000 && item.window_duration_seconds === 1 &&
      item.feature_format === 'log_mel_64x64_per_window_standardized' &&
      Array.isArray(item.class_labels) && item.class_labels.length === 2 &&
      item.class_labels[1] === 'siren';
  }

  async function getAvailableModels() {
    var registry = await getRegistry();
    var candidates = registry.models.filter(isBrowserModel);
    var checks = await Promise.all(candidates.map(async function (metadata) {
      try {
        var modelUrl = new URL(metadata.url, document.baseURI);
        var response = await fetch(modelUrl.href, { cache: 'no-store' });
        if (!response.ok) return null;
        var spec = await response.json();
        if (!spec.modelTopology || !Array.isArray(spec.weightsManifest)) return null;
        var shards = [];
        spec.weightsManifest.forEach(function (group) {
          (group.paths || []).forEach(function (path) { shards.push(new URL(path, modelUrl).href); });
        });
        if (!shards.length) return null;
        var available = await Promise.all(shards.map(async function (shardUrl) {
          if ('caches' in window && await caches.match(shardUrl)) return true;
          var shardResponse = await fetch(shardUrl, { method: 'HEAD', cache: 'no-store' });
          return shardResponse.ok;
        }));
        return available.every(Boolean) ? metadata : null;
      } catch (error) {
        console.warn('Registered model artifact is unavailable: ' + metadata.name, error);
        return null;
      }
    }));
    return checks.filter(Boolean);
  }

  async function getCatalog() {
    var registry = await getRegistry();
    if (registry.catalog === undefined) return [];
    if (!Array.isArray(registry.catalog)) throw new Error('Model catalog format is invalid.');
    return registry.catalog.filter(function (item) {
      return item && item.available === false && typeof item.id === 'string' &&
        typeof item.name === 'string' && typeof item.reason === 'string';
    });
  }

  async function loadModel(id) {
    if (loadedModels[id]) return loadedModels[id];
    var models = await getAvailableModels();
    var metadata = models.find(function (item) { return item.id === id; });
    if (!metadata) throw new Error('This model is not a validated TensorFlow.js export in the registry.');
    if (!window.SirenSenseAudio || !window.SirenSenseAudio.loadTensorFlow) {
      throw new Error('The shared SirenSense audio runtime is unavailable.');
    }

    var tf = await window.SirenSenseAudio.loadTensorFlow();
    await tf.ready();
    var url = new URL(metadata.url, document.baseURI).href;
    var loaded = await tf.loadLayersModel(url);
    var inputShape = loaded.inputs[0].shape;
    var outputShape = loaded.outputs[0].shape;
    var validInput = inputShape && inputShape.length === 4 &&
      inputShape[1] === 64 && inputShape[2] === 64 && inputShape[3] === 1;
    if (!validInput || !outputShape || outputShape[outputShape.length - 1] !== metadata.class_labels.length) {
      loaded.dispose();
      throw new Error('Model tensor shapes do not match the registry feature shape or class labels.');
    }

    var record = { metadata: metadata, model: loaded };
    loadedModels[id] = record;
    return record;
  }

  async function predict(record, samples) {
    if (!record || !record.model || !window.tf || !window.SirenSenseAudio) {
      throw new Error('Load a compatible browser model before inference.');
    }
    if (!samples || samples.length !== 16000) throw new Error('Inference expects exactly 16,000 samples (one second at 16 kHz).');
    var features = window.SirenSenseAudio.extractMel(samples);
    var tf = window.tf;
    var input = tf.tensor4d(features, [1, 64, 64, 1]);
    var output;
    var started = performance.now();
    try {
      output = record.model.predict(input);
      var values = await output.data();
      var latencyMs = performance.now() - started;
      if (values.length !== record.metadata.class_labels.length) {
        throw new Error('Model output count does not match registered class labels.');
      }
      var probabilities = Array.prototype.map.call(values, Number);
      if (probabilities.some(function (value) { return !Number.isFinite(value); })) {
        throw new Error('Model returned a non-finite prediction.');
      }
      var bestIndex = probabilities.reduce(function (best, value, index) {
        return value > probabilities[best] ? index : best;
      }, 0);
      return {
        label: record.metadata.class_labels[bestIndex],
        confidence: probabilities[bestIndex],
        probabilities: probabilities,
        latency_ms: latencyMs
      };
    } finally {
      input.dispose();
      if (output) {
        if (Array.isArray(output)) output.forEach(function (tensor) { tensor.dispose(); });
        else output.dispose();
      }
    }
  }

  window.SirenSenseModelRuntime = {
    getAvailableModels: getAvailableModels,
    getCatalog: getCatalog,
    loadModel: loadModel,
    predict: predict
  };
}());
