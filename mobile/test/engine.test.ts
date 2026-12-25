import assert from 'node:assert/strict';
import { test } from 'node:test';
import { answer, clock, describe, EngineError, neighbour, parseStatus, resumeAt, Scrubber, type Status } from '../src/engine.ts';

test('answers are read, and errors thrown', () => {
  assert.deepEqual(answer('{"ok":{"a":1}}'), { a: 1 });
  assert.throws(() => answer('{"error":{"code":"not-found","message":"gone","hint":"look"}}'), (e) => e instanceof EngineError && e.code === 'not-found' && e.hint === 'look');
  assert.throws(() => answer(''), EngineError);
  assert.equal(parseStatus('null'), null);
  assert.equal(parseStatus(''), null);
});

test('times are written as people read them', () => {
  assert.deepEqual([0, 59.9, 61, 3723, null, Infinity].map(clock), ['0:00', '0:59', '1:01', '1:02:03', '–:––', '–:––']);
});

test('the list ends, unless it repeats', () => {
  assert.equal(neighbour(3, 0, 1, 'off'), 1);
  assert.equal(neighbour(3, 2, 1, 'off'), null);
  assert.equal(neighbour(3, 2, 1, 'all'), 0);
  assert.equal(neighbour(3, 0, -1, 'all'), 2);
  assert.equal(neighbour(3, -1, 1, 'all'), null);
});

test('files resume in their middle only', () => {
  assert.deepEqual([resumeAt(undefined, 100), resumeAt(5, 100), resumeAt(50, 100), resumeAt(97, 100), resumeAt(50, null)], [0, 0, 50, 0, 50]);
});

test('the description says who decodes', () => {
  const s = { video: { codec: 'hevc', width: 1920, height: 1080, fps: 59.94006, decoder: 'mediacodec', on_surface: true }, audio: { codec: 'aac', sample_rate: 44100, channels: 2 } } as Status;
  assert.equal(describe(s), 'hevc 1920×1080 59.94 fps · hardware · aac 44.1 kHz 2 ch');
  assert.equal(describe({ ...s, video: null }), 'aac 44.1 kHz 2 ch');
});

test('dragging sends the newest position when the last seek is done, and ends exactly', async () => {
  const sent: string[] = [];
  let done: (() => void) | undefined;
  const s = new Scrubber((to, mode) => {
    sent.push(`${to} ${mode}`);
    return new Promise<void>((r) => (done = r));
  });
  for (const t of [1, 2, 3, 4]) s.move(t);
  assert.deepEqual(sent, ['1 keyframe']);
  done?.();
  await new Promise(setImmediate);
  assert.deepEqual(sent, ['1 keyframe', '4 keyframe']);
  s.move(5);
  s.end(6);
  done?.();
  await new Promise(setImmediate);
  assert.deepEqual(sent, ['1 keyframe', '4 keyframe', '6 accurate']);
});
