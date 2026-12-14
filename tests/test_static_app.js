'use strict';

var fs = require('fs');
var path = require('path');
var assert = require('assert');

var root = path.resolve(__dirname, '..');
var required = ['index.html', 'app.js', 'styles.css', 'manifest.json', 'service-worker.js',
  'lab.html', 'lab.js', 'model-runtime.js', 'simulator.html', 'simulator/simulator.js',
  'model/registry.json', 'documentation/UPGRADE_PLAN.md',
  'samples/synthetic-siren-like-sweep.wav', 'samples/synthetic-ambient-noise.wav',
  'notebooks/01_train_and_evaluate.ipynb', 'notebooks/02_quantization_benchmark.ipynb',
  'notebooks/03_architecture_and_threshold_optimization.ipynb', 'notebooks/requirements.txt'];

required.forEach(function (file) {
  assert(fs.existsSync(path.join(root, file)), 'Missing required file: ' + file);
});

var index = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
var app = fs.readFileSync(path.join(root, 'app.js'), 'utf8');
var runtime = fs.readFileSync(path.join(root, 'model-runtime.js'), 'utf8');
var lab = fs.readFileSync(path.join(root, 'lab.js'), 'utf8');
var simulator = fs.readFileSync(path.join(root, 'simulator/simulator.js'), 'utf8');
var worker = fs.readFileSync(path.join(root, 'service-worker.js'), 'utf8');
var training = fs.readFileSync(path.join(root, 'training/train.py'), 'utf8');
var registry = JSON.parse(fs.readFileSync(path.join(root, 'model/registry.json'), 'utf8'));

assert(index.includes('lab.html'), 'Model Laboratory navigation missing');
assert(index.includes('simulator.html'), 'Simulator navigation missing');
assert(index.includes('model-runtime.js'), 'Shared model runtime is not loaded by the detector');
assert(app.includes('16000') && app.includes('WINDOW_SAMPLES'), '16 kHz feature contract missing');
assert(app.includes('applyModelThreshold') && app.includes('threshold_customized') &&
  index.includes('id="threshold" type="range" min="5"'),
  'Validation-selected model threshold must be applied unless the user customized it');
assert(runtime.includes("item.class_labels[1] === 'siren'") && app.includes('values[1]'),
  'Siren class order must be validated and consumed at index one');
assert(runtime.includes('loadModel: loadModel') && runtime.includes('predict: predict'), 'Runtime must load and infer with real models');
assert(lab.includes('sirensense-active-model') && lab.includes('runtime.loadModel(secondId)'),
  'Model Lab must persist the active model and load a second model for comparison');
assert(lab.includes('decision_threshold') && lab.includes('siren_probability'),
  'Model Lab predictions must use and display each model decision threshold');
assert(simulator.includes('canvas.addEventListener(\'pointermove\'') && simulator.includes('sim-next'), '3D workflow must support camera rotation and guided steps');
assert(simulator.includes('ACTUAL BROWSER INFERENCE'), 'Simulator must distinguish real inference from simulation');
assert(worker.includes('sirensense-v2-2026-12-15-r7'), 'Updated app-shell cache version missing');
assert(Array.isArray(registry.models), 'Model registry has invalid models field');
assert(Array.isArray(registry.catalog) && registry.catalog.length >= 6, 'Unavailable model target catalog missing');
assert(registry.catalog.filter(function (item) { return item.target === 'embedded'; })
  .every(function (item) { return item.reason.includes('not loadable here'); }),
  'Published TFLite artifacts must be distinguished from browser-loadable models');
assert(training.includes('def build_model(architecture') && training.includes('"ds_cnn"'),
  'Trainable architecture variants are missing');
assert(training.includes('args.architecture == "all"'),
  'One-pass export for all browser architectures is missing');
assert(index.includes('samples/synthetic-siren-like-sweep.wav') &&
  index.includes('samples/synthetic-ambient-noise.wav'), 'Downloadable sample audio links missing');
assert(lab.includes('model-catalog') && lab.includes('No trained browser model is installed'),
  'Model Lab must explain unavailable targets without presenting them as loadable');
assert(simulator.includes('runtime.getCatalog()') && simulator.includes('Unavailable targets'),
  'Simulator must show unavailable model choices transparently');

console.log('PASS static application: ' + required.length + ' required files and core contracts found');
