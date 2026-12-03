// sushi-test: tier=lib
'use strict';
// Assemble the single-page Web UI HTML from src/webui/manifest.json.
// Matches src/webui.zig's comptime assembly byte-for-byte (verified by src/webui.zig tests,
// tests/test_webui_parity.cjs, and tests/test_webui.sh).
const fs = require('node:fs');
const path = require('node:path');

const WEBUI_DIR = path.resolve(__dirname, '../../src/webui');
const MANIFEST_PATH = path.join(WEBUI_DIR, 'manifest.json');

function readWebuiManifest() {
  return JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
}

function assembleWebuiBuffer() {
  const manifest = readWebuiManifest();
  const chunks = [];
  for (const part of manifest) {
    if (typeof part.file === 'string' && part.text === undefined) {
      chunks.push(fs.readFileSync(path.join(WEBUI_DIR, part.file)));
    } else if (typeof part.text === 'string' && part.file === undefined) {
      chunks.push(Buffer.from(part.text, 'utf8'));
    } else {
      throw new Error(`Invalid src/webui/manifest.json entry: ${JSON.stringify(part)}`);
    }
  }
  return Buffer.concat(chunks);
}

function assembleWebuiHtml() {
  return assembleWebuiBuffer().toString('utf8');
}

module.exports = {
  WEBUI_DIR,
  MANIFEST_PATH,
  readWebuiManifest,
  assembleWebuiBuffer,
  assembleWebuiHtml,
};

if (require.main === module) {
  process.stdout.write(assembleWebuiBuffer());
}
