import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { native } from '../modules/ironav';
import { answer, EQ_BANDS, EngineError, neighbour, parseStatus, resumeAt, Scrubber, type Media, type Repeat, type Status } from './engine.ts';

/** The player as React sees it: what plays, the list it is from, and what can be done. */
export function usePlayer() {
  const [status, setStatus] = useState<Status | null>(null);
  const [current, setCurrent] = useState<Media | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [repeat, setRepeat] = useState<Repeat>('off');
  /** Decibels per band. The engine keeps them from file to file. */
  const [eq, setEq] = useState<number[]>(EQ_BANDS.map(() => 0));
  const list = useRef<Media[]>([]);
  const at = useRef(-1);
  /** Where files were left, for as long as the app runs. */
  const left = useRef(new Map<string, { position: number; duration: number | null }>());
  const repeats = useRef(repeat);
  /** Set while a file is being opened, when statuses are still about the one before. */
  const opening = useRef(0);

  const open = useCallback(async (index: number) => {
    const media = list.current[index];
    if (!media) return;
    const turn = ++opening.current;
    at.current = index;
    setCurrent(media);
    setError(null);
    const was = left.current.get(media.uri);
    try {
      const options = { start: resumeAt(was?.position, was?.duration ?? null), looping: repeats.current === 'one' };
      const s = answer(await native.open(media.uri, media.name, JSON.stringify(options))) as Status;
      if (turn === opening.current) setStatus(s);
    } catch (e) {
      if (turn === opening.current) {
        setStatus(null);
        setError(text(e));
      }
    } finally {
      if (turn === opening.current) opening.current = 0;
    }
  }, []);

  const step = useCallback(
    (by: 1 | -1) => {
      const to = neighbour(list.current.length, at.current, by, repeats.current);
      if (to !== null) void open(to);
      return to !== null;
    },
    [open],
  );

  const command = useCallback(async (request: Record<string, unknown>) => {
    try {
      return answer(await native.command(JSON.stringify(request)));
    } catch (e) {
      setError(text(e));
      return null;
    }
  }, []);

  useEffect(() => {
    let ended = false;
    const statuses = native.addListener('status', ({ json }) => {
      if (opening.current) return;
      const s = parseStatus(json);
      setStatus(s);
      const media = list.current[at.current];
      if (s && media) left.current.set(media.uri, { position: s.position, duration: s.duration });
      const now = s?.state === 'ended';
      if (now && !ended) step(1);
      ended = now;
    });
    const actions = native.addListener('action', ({ name }) => step(name === 'next' ? 1 : -1));
    return () => {
      statuses.remove();
      actions.remove();
    };
  }, [step]);

  const scrubber = useMemo(() => new Scrubber((to, mode) => native.command(JSON.stringify({ cmd: 'seek', to, mode }))), []);

  return {
    status,
    current,
    error,
    repeat,
    eq,
    setEq,
    scrubber,
    command,
    step,
    dismissError: () => setError(null),
    play(items: Media[], index: number) {
      list.current = items;
      void open(index);
    },
    cycleRepeat() {
      const next: Repeat = repeat === 'off' ? 'all' : repeat === 'all' ? 'one' : 'off';
      repeats.current = next;
      setRepeat(next);
      void command({ cmd: 'loop', on: next === 'one' });
    },
    async close() {
      opening.current++;
      at.current = -1;
      setCurrent(null);
      setStatus(null);
      setError(null);
      await native.close();
      opening.current = 0;
    },
  };
}

export type PlayerState = ReturnType<typeof usePlayer>;

function text(e: unknown) {
  if (e instanceof EngineError && e.hint) return `${e.message}\n${e.hint}`;
  return e instanceof Error ? e.message : String(e);
}
