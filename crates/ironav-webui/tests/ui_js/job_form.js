// Runs ui.html's job form code (buildJob, applyJobObj and the helpers they use) outside a browser,
// against a fake engine. Usage: node job_form.js path/to/ui.html. Prints one line per check and
// exits 1 if any fails. The functions are cut out of ui.html by their first line, so a renamed or
// reformatted helper fails here with "missing ...".
'use strict';
const fs = require('fs');
const lines = fs.readFileSync(process.argv[2], 'utf8').split(/\r?\n/);
const pick = re => { const i = lines.findIndex(l => re.test(l)); if (i < 0) throw new Error('missing ' + re + ' in ui.html'); return i; };
const one = re => lines[pick(re)];
const block = re => { const out = []; for (let i = pick(re); i < lines.length; i++) { out.push(lines[i]); if (lines[i] === '}') break; } return out.join('\n'); };
const code = [
  one(/^const srcMedia=/), one(/^const curFmt=/), one(/^const codecMedia=/), one(/^const fmtSupports=/),
  one(/^const numOrNull=/), one(/^const canonCodec=/), one(/^const VOPTS=/),
  block(/^function buildJob\(/), block(/^async function applyJobObj\(/),
].join('\n');

// The page's globals, and `tool` answering probes from a table instead of the engine.
const probes = {};
const page = new Function('probes',
  "let S,A,src,caps;const tool=async(n,a)=>probes[a.path]||{ok:false,error:{message:'not found'}};" + code +
  ';return {set:o=>{S=o.S;A=o.A;src=o.src;caps=o.caps},get:()=>({S,src}),buildJob,applyJobObj};')(probes);

const shown = { path: 'a.mkv', streams: [{ type: 'video', codec: 'h264' }, { type: 'audio', codec: 'aac' }] };
const caps = { codecs: [], formats: [{ name: 'mp4', media: 'video', codecs: ['h264', 'hevc', 'aac'] }], filters: [] };
// A form holding options of several encoders at once, as presets, codec switches and loaded jobs leave it.
const form = (over = {}) => ({
  format: 'mp4', vcodec: 'hevc', acodec: 'aac', filters: {}, hwaccel: 'auto', output: 'o.mp4', overwrite: false,
  fragment_seconds: '', vbitrate_kbps: '', qp: '', latency: '', keyint: '', prores_profile: 'hq', abitrate_kbps: '',
  extra_inputs: [], extra_video: { refs: 4, bframes: 2, tiles: '2x1' }, extra_audio: { opus: { mode: 'voip' } }, ...over,
});
const at = over => { page.set({ S: form(over), A: {}, src: shown, caps }); return page.buildJob(); };

let failed = 0;
const check = (ok, what) => { console.log((ok ? 'ok   ' : 'FAIL ') + what); if (!ok) failed++; };

(async () => {
  let j = at();
  check(j.video.bframes === 2 && j.video.refs === undefined && j.video.tiles === undefined, 'hevc keeps bframes and drops refs and tiles: ' + JSON.stringify(j.video));
  check(j.video.prores_profile === undefined, 'no ProRes profile for hevc');
  check(j.audio.opus === undefined, 'no Opus settings for aac: ' + JSON.stringify(j.audio));

  j = at({ vcodec: 'H265', acodec: 'OPUS' });
  check(j.video.bframes === 2 && j.audio.opus !== undefined, 'codecs named by alias or in capitals keep their options: ' + JSON.stringify(j));
  j = at({ vcodec: 'avc' });
  check(j.video.refs === 4, 'avc is h264 and keeps refs: ' + JSON.stringify(j.video));
  j = at({ vcodec: 'copy', acodec: 'copy' });
  check(j.video.refs === undefined && j.video.bframes === undefined && j.video.prores_profile === undefined && j.audio.opus === undefined,
    'copy sends no encoder options (any would turn the copy into a re-encode): ' + JSON.stringify(j));

  page.set({ S: form(), A: {}, src: shown, caps });
  let threw = null;
  try { await page.applyJobObj({ input: 'missing.mkv', output: 'x.mp4', video: { codec: 'h264', qp: 30 } }); } catch (e) { threw = e.message; }
  check(threw !== null && threw.includes('missing.mkv'), 'a job whose input does not open is refused, naming it: ' + threw);
  check(page.get().src === shown && page.get().S.qp === '', 'and the source shown and the form are left alone');

  probes['b.mkv'] = { ok: true, result: { path: 'b.mkv', streams: shown.streams } };
  await page.applyJobObj({ ok: true, result: { input: 'b.mkv', output: 'y.mp4', video: { codec: 'h264', qp: 30 } } });
  check(page.get().src.path === 'b.mkv' && page.get().S.qp === '30', 'a job inside the CLI envelope is unwrapped and applied');

  process.exit(failed ? 1 : 0);
})().catch(e => { console.log('FAIL ' + e.stack); process.exit(1); });
