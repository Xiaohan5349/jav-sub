// Node ESM tests for what compare.js marks, lists and says about a version.
import assert from 'node:assert/strict';

globalThis.document = {
  getElementById: () => null,
  addEventListener: () => {},
};

const { comparePage, describeVersion, diffText, rowPosition } = await import('../../../src/web/static/js/compare.js');
const { NATURAL_STYLE_PROMPT } = await import('../../../src/web/static/js/settings.js');

const marked = (a, b) => diffText(a, b).map((parts) => parts.map((p) => (p.changed ? `[${p.text}]` : p.text)).join(''));
assert.deepEqual(marked('菲伦还在睡。', '菲伦仍在睡觉。'), ['菲伦[还]在睡。', '菲伦[仍]在睡[觉]。']);
assert.deepEqual(marked('I like cats', 'I liked cats'), ['I [like] cats', 'I [liked] cats']);
assert.deepEqual(marked('好😀', '好😁'), ['好[😀]', '好[😁]']);
assert.deepEqual(marked('一样', '一样'), ['一样', '一样']);
assert.deepEqual(marked('', '新'), ['', '[新]']);
assert.deepEqual(marked('啊啊', '啊'), ['啊[啊]', '啊']);

// Very long lines are marked as one block, quickly, and nothing of the text gets lost.
const long = (seed) => Array.from({ length: 20000 }, (_, i) => String.fromCharCode(0x4e00 + ((i * seed) % 5000))).join('');
const [a, b] = [`同${long(7)}尾`, `同${long(11)}尾`];
const started = performance.now();
const parts = diffText(a, b);
assert.ok(performance.now() - started < 1000);
assert.deepEqual(parts.map((list) => list.map((p) => p.text).join('')), [a, b]);
assert.ok(parts.every((list) => list.length <= 3));

const page = (count, diffs, options) => comparePage(count, diffs, { onlyDiff: false, anchor: 0, opened: new Set(), ...options });
assert.deepEqual([page(250, []).items.length, page(250, []).starts], [100, [0, 100, 200]]);
assert.deepEqual([page(250, [], { anchor: 249 }).page, page(250, [], { anchor: 249 }).items.length], [2, 50]);
assert.deepEqual(page(0, []), { page: 0, starts: [], items: [] });
assert.deepEqual(page(9, [], { onlyDiff: true }).items, []);

const gap = (from, to, before, after) => ({ from, to, before, after });
assert.deepEqual(page(20, [5, 6, 12], { onlyDiff: true }).items, [
  gap(0, 5, false, true), 5, 6, gap(7, 12, true, true), 12, gap(13, 20, true, false),
]);
assert.deepEqual(page(8, [5], { onlyDiff: true, opened: new Set([4, 6, 7]) }).items, [gap(0, 4, false, true), 4, 5, 6, 7]);
// Every row is on some page or in a gap next to it, also across the page border.
const odd = Array.from({ length: 150 }, (_, i) => i * 2 + 1);
const second = page(301, odd, { onlyDiff: true, anchor: 201 });
assert.deepEqual([second.page, second.starts, second.items[0], second.items[1]], [1, [1, 201], gap(200, 201, false, true), 201]);
assert.equal(page(301, odd, { onlyDiff: true, anchor: 300 }).page, 1);

assert.deepEqual(rowPosition({ line: 12, start: null, end: null }), ['第 12 行']);
assert.deepEqual(rowPosition({ line: 3, start: null, end: null }, '段'), ['第 3 段']);
assert.deepEqual(rowPosition({ line: null, start: 0, end: 3723.4567 }), ['00:00:00.000', '01:02:03.457']);

const styles = (profile, style) => describeVersion({ profile, style }).style;
assert.deepEqual(
  [styles('jav', ''), styles('api', NATURAL_STYLE_PROMPT), styles('jav', '像广播剧'), styles('anime', ''), styles('', null), styles('jav', null)],
  ['忠实口语', '自然情境', '自定义', 'Sakura 自带', '未记录', '未记录']
);
assert.deepEqual(describeVersion({ id: 'old', model: '', profile: '', style: null, created_at: 0, target_lang: '' }), {
  model: '模型未记录', engine: '未记录', style: '未记录', customStyle: '', lang: '未记录', created: '未记录',
});
assert.match(describeVersion({ created_at: 1766900000 }).created, /^2025-12-\d\d \d\d:\d\d$/);

console.log('compare_view tests: OK');
