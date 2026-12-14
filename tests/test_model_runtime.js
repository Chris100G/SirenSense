'use strict';

var assert = require('assert');
var fs = require('fs');
var path = require('path');
var vm = require('vm');

var root = path.resolve(__dirname, '..');
var source = fs.readFileSync(path.join(root, 'model-runtime.js'), 'utf8');
var requests = [];
var disposeCount = 0;
var model = {
  inputs: [{ shape: [null, 64, 64, 1] }],
  outputs: [{ shape: [null, 2] }],
  predict: function () {
    return {
      data: async function () { return new Float32Array([0.15, 0.85]); },
      dispose: function () { disposeCount++; }
    };
  },
  dispose: function () {}
};
var tf = {
  ready: async function () {},
  loadLayersModel: async function (url) {
    assert(url.endsWith('/model/model.json'), 'Expected model URL to resolve under the Pages base path');
    return model;
  },
  tensor4d: function (values, shape) {
    assert.deepStrictEqual(Array.from(shape), [1, 64, 64, 1]);
    return { dispose: function () { disposeCount++; } };
  }
};
var valid = {
  id: 'baseline',
  name: 'Baseline CNN',
  runtime: 'tfjs_layers',
  url: './model/model.json',
  validated: true,
  input_shape: [64, 64, 1],
  sample_rate: 16000,
  window_duration_seconds: 1,
  feature_format: 'log_mel_64x64_per_window_standardized',
  class_labels: ['not_siren', 'siren']
};
var registry = {
  models: [
    valid,
    Object.assign({}, valid, { id: 'tflite', runtime: 'tflite' }),
    Object.assign({}, valid, { id: 'wrong-input', input_shape: [32, 32, 1] }),
    Object.assign({}, valid, { id: 'missing-shard', url: './missing/model.json' })
  ],
  catalog: [{ id: 'future', name: 'Future model', available: false, reason: 'Not trained yet.' }]
};
var windowObject = {
  SirenSenseAudio: {
    loadTensorFlow: async function () { return tf; },
    extractMel: function (samples) {
      assert.strictEqual(samples.length, 16000);
      return new Float32Array(4096);
    }
  },
  tf: tf
};
var context = {
  window: windowObject,
  document: { baseURI: 'https://example.test/SirenSense/lab.html' },
  URL: URL,
  performance: { now: function () { return 1; } },
  fetch: async function (url, options) {
    requests.push({ url: String(url), method: options && options.method || 'GET' });
    if (String(url).endsWith('/model/registry.json')) {
      return { ok: true, json: async function () { return registry; } };
    }
    if (String(url).endsWith('/model/model.json')) {
      return { ok: true, json: async function () {
        return { modelTopology: {}, weightsManifest: [{ paths: ['weights.bin'] }] };
      } };
    }
    if (options && options.method === 'HEAD') return { ok: true };
    throw new Error('Unexpected request: ' + url);
  },
  console: console,
  Array: Array,
  Number: Number,
  Math: Math,
  Promise: Promise
};

async function main() {
  vm.runInNewContext(source, context, { filename: 'model-runtime.js' });
  var runtime = windowObject.SirenSenseModelRuntime;
  var models = await runtime.getAvailableModels();
  assert.deepStrictEqual(Array.from(models, function (item) { return item.id; }), ['baseline']);
  var catalog = await runtime.getCatalog();
  assert.strictEqual(catalog.length, 1, 'Unavailable model targets should be available to the UI catalog');
  assert.strictEqual(catalog[0].id, 'future');
  await assert.rejects(runtime.loadModel('tflite'), /not a validated TensorFlow.js export/);
  var loaded = await runtime.loadModel('baseline');
  var reused = await runtime.loadModel('baseline');
  assert.strictEqual(loaded, reused, 'Repeated selection should reuse the loaded model');
  var result = await runtime.predict(loaded, new Float32Array(16000));
  assert.strictEqual(result.label, 'siren');
  assert(Math.abs(result.confidence - 0.85) < 0.001);
  assert(result.latency_ms >= 0);
  assert.strictEqual(disposeCount, 2, 'Input and output tensors must be disposed');
  await assert.rejects(runtime.predict(loaded, new Float32Array(15999)), /exactly 16,000 samples/);
  assert(requests.some(function (item) { return item.method === 'HEAD'; }), 'Weight shard availability must be checked');
  console.log('PASS model runtime: registry filtering, base-relative loading, shape checks, inference and tensor cleanup');
}

main().catch(function (error) {
  console.error(error);
  process.exitCode = 1;
});
