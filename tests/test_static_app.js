'use strict';

var fs = require('fs');
var path = require('path');
var assert = require('assert');

var root = path.resolve(__dirname, '..');
var required = ['index.html', 'app.js', 'styles.css', 'manifest.json', 'service-worker.js',
  'lab.html', 'lab.js', 'model-runtime.js', 'simulator.html', 'simulator/simulator.js',
  'model/registry.json', 'documentation/UPGRADE_PLAN.md',
  'samples/synthetic-siren-like-sweep.wav', 'samples/synthetic-ambient-noise.wav'];

required.forEach(function (file) {
  assert(fs.existsSync(path.join(root, file)), 'Missing required file: ' + file);
});

var index = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
var app = fs.readFileSync(path.join(root, 'app.js'), 'utf8');
var runtime = fs.readFileSync(path.join(root, 'model-runtime.js'), 'utf8');
var lab = fs.readFileSync(path.join(root, 'lab.js'), 'utf8');
var simulator = fs.readFileSync(path.join(root, 'simulator/simulator.js'), 'utf8');
var worker = fs.readFileSync(path.join(root, 'service-worker.js'), 'utf8');
var registry = JSON.parse(fs.readFileSync(path.join(root, 'model/registry.json'), 'utf8'));

assert(index.includes('lab.html'), 'Model Laboratory navigation missing');
assert(index.includes('simulator.html'), 'Simulator navigation missing');
assert(index.includes('model-runtime.js'), 'Shared model runtime is not loaded by the detector');
assert(app.includes('16000') && app.includes('WINDOW_SAMPLES'), '16 kHz feature contract missing');
assert(runtime.includes("item.class_labels[1] === 'siren'") && app.includes('values[1]'),
  'Siren class order must be validated and consumed at index one');
assert(runtime.includes('loadModel: loadModel') && runtime.includes('predict: predict'), 'Runtime must load and infer with real models');
assert(lab.includes('sirensense-active-model') && lab.includes('runtime.loadModel(secondId)'),
  'Model Lab must persist the active model and load a second model for comparison');
assert(simulator.includes('canvas.addEventListener(\'pointermove\'') && simulator.includes('sim-next'), '3D workflow must support camera rotation and guided steps');
assert(simulator.includes('ACTUAL BROWSER INFERENCE'), 'Simulator must distinguish real inference from simulation');
assert(worker.includes('sirensense-v2-2026-12-14-r3'), 'Updated app-shell cache version missing');
assert(Array.isArray(registry.models), 'Model registry has invalid models field');
assert(index.includes('samples/synthetic-siren-like-sweep.wav') &&
  index.includes('samples/synthetic-ambient-noise.wav'), 'Downloadable sample audio links missing');

console.log('PASS static application: ' + required.length + ' required files and core contracts found');
