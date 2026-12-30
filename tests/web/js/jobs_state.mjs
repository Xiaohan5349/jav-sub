// Node ESM reducer tests for monotonic epoch, revision, and tombstone handling in jobs.js.
import assert from 'node:assert/strict';

globalThis.document = {
  getElementById: () => null,
  addEventListener: () => {},
};

const {
  createJobsState,
  applyJobsSnapshot,
  applyJobEvent,
  sortJobsForDisplay,
  computeJobsSummary,
  stageGroups,
  hasUnfinishedJobs,
  exportFormat,
  fileExt,
  isTextSource,
  jobMetaParts,
} = await import('../../../src/web/static/js/jobs.js');

const state = createJobsState();
assert.equal(
  applyJobsSnapshot(state, [{ id: 'j1', status: 'queued', revision: 1 }], 100, 1),
  true
);
assert.equal(state.byId.get('j1').status, 'queued');

// Stale epoch is ignored.
assert.equal(applyJobsSnapshot(state, [], 99, 50), false);
assert.equal(state.byId.has('j1'), true);

// Progress does not overwrite `cancelling` status.
applyJobEvent(state, {
  epoch: 100,
  revision: 2,
  job: { id: 'j1', status: 'cancelling', stage_label: '停止中...', progress: 30, revision: 2 },
});
applyJobEvent(state, {
  epoch: 100,
  revision: 3,
  job_id: 'j1',
  stage: 'translating',
  label: '字幕翻译 2/5',
  percent: 70,
});
assert.equal(state.byId.get('j1').status, 'cancelling');
assert.equal(state.byId.get('j1').progress, 30);

// Deletion creates tombstone; late out-of-order event cannot resurrect deleted job.
applyJobEvent(state, { epoch: 100, revision: 4, job_id: 'j1', deleted: true });
assert.equal(state.byId.has('j1'), false);
assert.equal(
  applyJobEvent(state, {
    epoch: 100,
    revision: 3,
    job: { id: 'j1', status: 'done', revision: 3 },
  }),
  'ignore'
);
assert.equal(state.byId.has('j1'), false);

// Newer server epoch resets snapshot cleanly.
assert.equal(
  applyJobsSnapshot(state, [{ id: 'j2', status: 'done', revision: 1 }], 200, 1),
  true
);
assert.equal(state.byId.has('j2'), true);

// Display grouping: running -> queued/paused by queue_order ASC -> finished by updated_at DESC.
const ordered = sortJobsForDisplay([
  { id: 'late-queued', status: 'queued', queue_order: 3, created_at: 999 },
  { id: 'done-old', status: 'done', queue_order: 1, updated_at: 10 },
  { id: 'run-now', status: 'running', queue_order: 2, progress: 75, updated_at: 20 },
  { id: 'next-queued', status: 'queued', queue_order: 1, created_at: 100 },
  { id: 'done-new', status: 'done', queue_order: 4, updated_at: 50 },
]);
assert.deepEqual(
  ordered.map((j) => j.id),
  ['run-now', 'next-queued', 'late-queued', 'done-new', 'done-old']
);

// Summary pill & window title show current index (finished + 1 / total), not remaining count.
const batch = [
  { id: 'd1', status: 'done' },
  { id: 'r1', status: 'running', progress: 75 },
  ...Array.from({ length: 117 }, (_, i) => ({ id: `q${i}`, status: 'queued' })),
];
const sumRun = computeJobsSummary(batch);
assert.deepEqual(sumRun.parts, ['1 运行中', '117 排队', '共 119 项']);
assert.equal(sumRun.windowTitle, '(75% · 2/119) SubSakura');

const sumPaused = computeJobsSummary([
  { id: 'd1', status: 'done' },
  { id: 'p1', status: 'paused' },
  { id: 'p2', status: 'paused' },
]);
assert.deepEqual(sumPaused.parts, ['2 已暂停', '共 3 项']);
assert.equal(sumPaused.windowTitle, '(2 已暂停) SubSakura');

// Transient pausing flag stays true while a running job remains, clearing once it becomes paused.
applyJobsSnapshot(
  state,
  [
    { id: 'r1', status: 'running', revision: 10 },
    { id: 'p1', status: 'paused', revision: 10 },
  ],
  200,
  10,
  true
);
assert.equal(state.pausing, true);
assert.equal(hasUnfinishedJobs(state), true);
applyJobEvent(state, { epoch: 200, revision: 11, job: { id: 'p2', status: 'paused', revision: 11 } });
assert.equal(state.pausing, true);
applyJobEvent(state, { epoch: 200, revision: 12, job: { id: 'r1', status: 'paused', revision: 12 } });
assert.equal(state.pausing, false);

// Progress events carry the units shown next to the stage bar; the next stage starts without the old ones.
applyJobEvent(state, { epoch: 200, revision: 13, job: { id: 'r2', status: 'running', job_kind: 'full', mode: 'zh', revision: 13 } });
const progress = (revision, ev) => {
  applyJobEvent(state, { epoch: 200, revision, job_id: 'r2', ...ev });
  return stageGroups(state.byId.get('r2'));
};
const asr = progress(14, { stage: 'asr_transcribing', percent: 37, done: 5, total: 10 });
assert.deepEqual(asr.map((g) => g.state), ['finished', 'active', 'waiting', 'waiting', 'waiting']);
assert.deepEqual([asr[1].fill, asr[1].units], [0.5, '5/10']);
assert.equal(progress(15, { stage: 'planning_cues', percent: 56 })[2].units, '');

// A resumed job reads the file again but keeps what was reached; a paused one has no stage of its own.
const resumed = stageGroups({ status: 'running', mode: 'zh', stage: 'probing', progress: 75 });
assert.deepEqual(resumed.map((g) => g.state), ['active', 'finished', 'finished', 'waiting', 'waiting']);
assert.equal(resumed[0].fill, 1);
assert.equal(stageGroups({ status: 'paused', mode: 'zh', stage: 'paused', progress: 75 })[3].state, 'active');
assert.ok(stageGroups({ status: 'queued', mode: 'zh', stage: 'queued', progress: 0 }).every((g) => g.state === 'waiting'));
const skipped = (job) => stageGroups({ progress: 50, ...job }).filter((g) => g.state === 'skipped').map((g) => g.name);
assert.deepEqual(skipped({ mode: 'ja_only' }), ['翻译']);
assert.deepEqual(skipped({ mode: 'zh', job_kind: 'retranslate' }), ['识别', '断句']);
assert.deepEqual(skipped({ mode: 'zh', job_kind: 'srt' }), ['识别', '断句']);
assert.deepEqual(skipped({ mode: 'zh', video_path: 'D:\\game\\route.TXT' }), ['识别', '断句']);

// Every subtitle or text input has job_kind `srt`. What it is and what is written comes from the two paths.
assert.deepEqual(['a.ASS', 'a.ssa', 'a.vtt', 'a.txt', 'a.ja.srt'].map(isTextSource), [true, true, true, true, true]);
assert.ok(['a.epub', 'a.json', 'a.csv', 'a.PDF'].every(isTextSource));
assert.deepEqual(['a.mkv', 'D:\\srt', 'D:\\x.srt\\film', ''].map(isTextSource), [false, false, false, false]);
assert.equal(fileExt('D:\\第1话.JA.Ass'), 'ass');
const text = (video_path, output_path) => ({ job_kind: 'srt', mode: 'zh', target_lang: '简体中文', video_path, output_path });
assert.equal(jobMetaParts(text('a.ass', 'a.zh.ass'))[0], 'ASS 翻译');
assert.equal(jobMetaParts(text('a.ass', 'a.srt'))[0], 'ASS → SRT');
assert.equal(jobMetaParts({ mode: 'ja_only', job_kind: 'video', video_path: 'a.mkv' })[0], '仅原文');
assert.deepEqual(exportFormat(text('a.vtt', 'a.zh.vtt')), { ext: 'vtt', noun: '字幕' });
assert.deepEqual(exportFormat(text('a.txt', 'a.zh.txt')), { ext: 'txt', noun: '文本' });
assert.deepEqual(exportFormat(text('a.pdf', 'a.zh.pdf')), { ext: 'pdf', noun: '文本' });
assert.deepEqual(exportFormat({ video_path: 'a.mkv', output_path: 'a.srt' }), { ext: 'srt', noun: '字幕' });
console.log('ok - jobs_state.mjs reducer verified');

// A late deletion of an earlier run does not remove the task that was started again.
const late = createJobsState();
applyJobsSnapshot(late, [{ id: 'r', status: 'running', revision: 10 }], 5, 10);
assert.equal(applyJobEvent(late, { epoch: 5, revision: 8, job_id: 'r', deleted: true }), 'ignore');
applyJobEvent(late, { epoch: 5, revision: 8, stage: 'cleared_finished', deleted_ids: ['r'] });
assert.equal(late.byId.has('r'), true);

// Only a queue whose last task ended by itself may be followed by sleep or shutdown.
const { howItEnded } = await import('../../../src/web/static/js/finish.js');
const at = (id, status, updated_at) => ({ id, status, updated_at });
const was = (...ids) => new Set(ids);
assert.equal(howItEnded(was(), [at('old', 'done', 1)]), '');
assert.equal(howItEnded(was('a'), [at('a', 'done', 2), at('b', 'queued', 1)]), '');
assert.equal(howItEnded(was('a'), [at('a', 'failed', 2), at('old', 'cancelled', 1)]), 'done');
assert.equal(howItEnded(was('a'), [at('a', 'cancelled', 2), at('old', 'done', 3)]), 'emptied');
assert.equal(howItEnded(was('a'), [at('old', 'done', 1)]), 'emptied');
assert.equal(howItEnded(was('a', 'b'), [at('a', 'done', 2), at('b', 'cancelled', 3)]), 'emptied');
