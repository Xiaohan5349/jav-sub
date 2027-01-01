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
  hasInflightJobs,
  exportFormat,
  fileExt,
  isTextSource,
  jobMetaParts,
  computeDegradedBadge,
  formatRangeHms,
  formatDegradedRangeLine,
  buildDegradedReportText,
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

const sumMultiGpu = computeJobsSummary([
  { id: 'd1', status: 'done' },
  { id: 'r1', status: 'running', progress: 40 },
  { id: 'r2', status: 'running', progress: 80 },
  { id: 'q1', status: 'queued' },
]);
assert.equal(sumMultiGpu.text, '2 运行中 · 1 排队 · 共 4 项');
assert.equal(sumMultiGpu.windowTitle, '(2 运行中 · 1/4) SubSakura');

const sumPaused = computeJobsSummary([
  { id: 'd1', status: 'done' },
  { id: 'p1', status: 'paused' },
  { id: 'p2', status: 'paused' },
  { id: 'f1', status: 'failed' },
  { id: 'f2', status: 'export_failed' },
  { id: 'c1', status: 'cancelled' },
]);
assert.deepEqual(sumPaused.parts, ['2 已暂停', '共 6 项']);
assert.equal(sumPaused.text, '2 已暂停 · 共 6 项');
assert.equal(sumPaused.windowTitle, '(2 已暂停) SubSakura');
assert.equal(sumPaused.failed, 2);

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
assert.equal(hasInflightJobs(state), true);
applyJobEvent(state, { epoch: 200, revision: 11, job: { id: 'p2', status: 'paused', revision: 11 } });
assert.equal(state.pausing, true);
assert.equal(hasInflightJobs(state), true);
applyJobEvent(state, { epoch: 200, revision: 12, job: { id: 'r1', status: 'paused', revision: 12 } });
assert.equal(state.pausing, false);
assert.equal(hasUnfinishedJobs(state), true);
assert.equal(hasInflightJobs(state), false);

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

// --- Degraded & unified review badge, range formatting, and report text ---
assert.equal(
  computeDegradedBadge({ status: 'running', archive_available: false, asr_degraded_count: 2, asr_degraded_empty_count: 1 }),
  null
);
assert.equal(
  computeDegradedBadge({ status: 'done', archive_available: false, asr_degraded_count: 2, asr_degraded_empty_count: 1 }),
  null
);
assert.equal(
  computeDegradedBadge({ status: 'failed', archive_available: true, asr_degraded_count: 2, asr_degraded_empty_count: 1 }),
  null
);
assert.equal(computeDegradedBadge({ status: 'done', archive_available: true, asr_degraded_count: 0, asr_degraded_empty_count: 0 }), null);
assert.equal(computeDegradedBadge({ status: 'done', archive_available: true }), null);
assert.deepEqual(
  computeDegradedBadge({ status: 'done', archive_available: true, asr_degraded_count: 2, asr_degraded_empty_count: 1 }),
  { tone: 'warn', text: '1 段可能缺字幕' }
);
assert.deepEqual(
  computeDegradedBadge({ status: 'done', archive_available: true, asr_degraded_count: 2, asr_degraded_empty_count: 1, review_count: 4 }),
  { tone: 'warn', text: '1 段可能缺字幕' }
);
assert.deepEqual(
  computeDegradedBadge({ status: 'done', archive_available: true, asr_degraded_count: 2, asr_degraded_empty_count: 0 }),
  { tone: 'info', text: '2 段结果可能不完整' }
);
assert.deepEqual(
  computeDegradedBadge({ status: 'done', archive_available: true, asr_degraded_count: 2, asr_degraded_empty_count: 0, review_count: 2 }),
  { tone: 'info', text: '2 段结果可能不完整' }
);
assert.deepEqual(
  computeDegradedBadge({ status: 'done', archive_available: true, asr_degraded_count: 0, asr_degraded_empty_count: 0, review_count: 3 }),
  { tone: 'info', text: '3 处建议复核' }
);
assert.deepEqual(
  computeDegradedBadge({ status: 'done', archive_available: true, asr_degraded_count: 1, asr_degraded_empty_count: 0, review_count: 4 }),
  { tone: 'info', text: '4 处建议复核' }
);

assert.equal(formatRangeHms(0), '00:00:00');
assert.equal(formatRangeHms(65.4), '00:01:05');
assert.equal(formatRangeHms(3661), '01:01:01');
assert.equal(formatRangeHms(null), '--:--:--');
assert.equal(
  formatDegradedRangeLine({ start: 10, end: 40, reason: 'loop_detected', empty: true }),
  '00:00:10–00:00:40 · 重复循环 · 未产出字幕'
);
assert.equal(
  formatDegradedRangeLine({ start: 60, end: 70, reason: 'truncated_at_cap', empty: false }),
  '00:01:00–00:01:10 · 触顶 · 保留部分结果'
);
assert.equal(
  formatDegradedRangeLine({ start: 12, end: 45, reason: '长空档检测到疑似人声' }),
  '00:00:12–00:00:45 · 长空档检测到疑似人声'
);
assert.equal(
  buildDegradedReportText(
    { id: 'j1', video_name: 'sample.mp4' },
    [
      { start: 10, end: 40, reason: 'loop_detected', empty: true },
      { start: 60, end: 70, reason: 'truncated_at_cap', empty: false },
    ]
  ),
  '《sample.mp4》复核区间清单（2 段）：\n00:00:10–00:00:40 · 重复循环 · 未产出字幕\n00:01:00–00:01:10 · 触顶 · 保留部分结果'
);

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
