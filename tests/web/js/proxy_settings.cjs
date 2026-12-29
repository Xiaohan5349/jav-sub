// Node verification of settings.js formatting, what the chosen files allow, and UI contract.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const targetPath = process.argv[2] || path.join(__dirname, '../../../src/web/static/js/settings.js');
const source = fs.readFileSync(targetPath, 'utf8');

assert.ok(source.includes('export function formatGlossaryForTextarea'), 'missing formatGlossaryForTextarea');
assert.ok(source.includes('/api/proxy/test'), 'missing proxy test endpoint');
assert.ok(source.includes('/api/settings'), 'missing settings save endpoint');
assert.ok(!source.includes('config/config.json'), 'toast should not leak internal config path');
assert.ok(!source.includes('alert('), 'settings.js must not call blocking alert()');

// Verify glossary single-line vs multi-line formatting rules via dynamic import.
(async () => {
  const { pathToFileURL } = require('node:url');
  global.document = {
    getElementById: () => null,
    addEventListener: () => {},
  };
  const mod = await import(pathToFileURL(path.resolve(targetPath)).href);
  assert.equal(
    mod.formatGlossaryForTextarea('ちんぽ-肉棒, チンポ-肉棒'),
    'ちんぽ-肉棒\nチンポ-肉棒'
  );
  assert.equal(
    mod.formatGlossaryForTextarea('hello-你好, 世界\nfoo-bar'),
    'hello-你好, 世界\nfoo-bar'
  );
  assert.equal(mod.resolveStylePreset(''), 'default');
  assert.equal(mod.resolveStylePreset('  \n  '), 'default');
  assert.equal(mod.resolveStylePreset(mod.SPICY_STYLE_PROMPT), 'spicy');
  assert.equal(mod.resolveStylePreset('  台湾日常口语\n语气亲昵  '), 'custom');
  assert.equal(mod.isChineseTargetLang('简体中文'), true);
  assert.equal(mod.isChineseTargetLang('繁體中文'), true);
  assert.equal(mod.isChineseTargetLang('English'), false);

  // What the waiting files allow: no recognition settings without a video, no subtitle settings for plain text.
  const none = mod.describeSources([]);
  assert.deepEqual(none, { hasVideo: true, hasText: false, hasSubtitles: true, formats: ['srt'], convertible: false });
  assert.deepEqual(mod.describeSources(['a.MKV']), none);
  assert.deepEqual(mod.describeSources(['a.txt']), {
    hasVideo: false, hasText: true, hasSubtitles: false, formats: ['txt'], convertible: false,
  });
  assert.deepEqual(mod.describeSources(['a.ja.srt']), {
    hasVideo: false, hasText: true, hasSubtitles: true, formats: ['srt'], convertible: false,
  });
  for (const ext of ['epub', 'json', 'csv', 'pdf']) {
    assert.deepEqual(mod.describeSources([`a.${ext}`]), {
      hasVideo: false, hasText: true, hasSubtitles: false, formats: [ext], convertible: false,
    });
  }
  for (const ext of ['ass', 'ssa', 'vtt']) {
    assert.deepEqual(mod.describeSources([`a.${ext}`, `b.${ext.toUpperCase()}`]), {
      hasVideo: false, hasText: true, hasSubtitles: true, formats: [ext], convertible: true,
    });
  }
  assert.deepEqual(mod.describeSources(['a.mp4', 'b.srt', 'c.ass', 'd.txt']), {
    hasVideo: true, hasText: true, hasSubtitles: true, formats: ['srt', 'ass', 'txt'], convertible: true,
  });
  console.log('ok - settings.js contract verified');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
