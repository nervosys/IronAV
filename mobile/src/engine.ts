// What the engine says and takes, without anything native, so that it can be tested alone.

export interface Status {
  path: string;
  format: string;
  state: 'playing' | 'paused' | 'buffering' | 'ended' | 'error';
  position: number;
  duration: number | null;
  volume: number;
  muted: boolean;
  looping: boolean;
  rate: number;
  video: null | {
    codec: string;
    width: number;
    height: number;
    fps: number;
    decoder: string;
    frames_shown: number;
    frames_skipped: number;
    rotation: number;
    on_surface: boolean;
  };
  audio: null | { codec: string; sample_rate: number; channels: number };
  warnings: string[];
  error: null | { code: string; message: string; hint: string | null };
  subtitle_tracks: { index: number; codec: string }[];
  subtitle?: string;
  subtitle_changes_in?: number | null;
}

export class EngineError extends Error {
  readonly code: string;
  readonly hint: string | null;
  constructor(code: string, message: string, hint: string | null = null) {
    super(message);
    this.code = code;
    this.hint = hint;
  }
}

/** Reads `{"ok": ...}` or throws what `{"error": ...}` says. */
export function answer(json: string | null): unknown {
  if (!json) throw new EngineError('stopped', 'The player is not running.');
  const v = JSON.parse(json);
  if (v.error) throw new EngineError(v.error.code, v.error.message, v.error.hint ?? null);
  return v.ok;
}

export function parseStatus(json: string): Status | null {
  return json ? (JSON.parse(json) as Status | null) : null;
}

/** 1:02:03, or 2:03. */
export function clock(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '–:––';
  const s = Math.max(0, Math.floor(seconds));
  const two = (n: number) => String(n).padStart(2, '0');
  const [h, m] = [Math.floor(s / 3600), Math.floor((s % 3600) / 60)];
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
}

export interface Media {
  uri: string;
  name: string;
}

export type Repeat = 'off' | 'one' | 'all';

/** The item to play `step` places from `at`, or null at either end of the list. */
export function neighbour(count: number, at: number, step: 1 | -1, repeat: Repeat): number | null {
  if (at < 0 || count === 0) return null;
  const to = at + step;
  if (to >= 0 && to < count) return to;
  return repeat === 'all' ? (to + count) % count : null;
}

/** Where to start a file that was left at `position`: not for its first seconds, nor its last. */
export function resumeAt(position: number | undefined, duration: number | null): number {
  if (!position || position < 10 || (duration && position > duration * 0.95)) return 0;
  return position;
}

export function describe(s: Status): string {
  const v = s.video;
  const how = v?.on_surface ? 'hardware' : v?.decoder === 'software' ? 'software' : v ? 'hardware, copied' : '';
  const video = v ? `${v.codec} ${v.width}×${v.height} ${Math.round(v.fps * 100) / 100} fps · ${how}` : '';
  const audio = s.audio ? `${s.audio.codec} ${s.audio.sample_rate / 1000} kHz ${s.audio.channels} ch` : '';
  return [video, audio].filter(Boolean).join(' · ');
}

/**
 * Sends seeks one at a time while a finger drags the bar: when one is done, only the newest position is sent, so
 * the picture keeps up with the finger however slow the file is.
 */
export class Scrubber {
  private busy = false;
  private next: { to: number; exact: boolean } | null = null;
  private readonly send: (to: number, mode: 'keyframe' | 'accurate') => Promise<unknown>;

  constructor(send: (to: number, mode: 'keyframe' | 'accurate') => Promise<unknown>) {
    this.send = send;
  }

  move(to: number) {
    this.next = { to, exact: false };
    void this.run();
  }

  end(to: number) {
    this.next = { to, exact: true };
    void this.run();
  }

  private async run() {
    if (this.busy) return;
    this.busy = true;
    while (this.next) {
      const { to, exact } = this.next;
      this.next = null;
      try {
        await this.send(to, exact ? 'accurate' : 'keyframe');
      } catch {
        // the file was closed under the finger
      }
    }
    this.busy = false;
  }
}

/** The centre of each equalizer band in hertz, as `EQ_FREQUENCIES` in crates/ironav-player. */
export const EQ_BANDS = [80, 250, 1000, 4000, 12000];
