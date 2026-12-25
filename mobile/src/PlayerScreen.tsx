import * as DocumentPicker from 'expo-document-picker';
import { StatusBar } from 'expo-status-bar';
import { type RefObject, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { ActivityIndicator, BackHandler, Modal, Platform, Pressable, ScrollView, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { native } from '../modules/ironav';
import { clock, describe, EQ_BANDS } from './engine.ts';
import { Button, color, Slider } from './ui.tsx';
import type { PlayerState } from './usePlayer.ts';

const SPEEDS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];
const HIDE_AFTER = 3500;

/** What the video view, which lies under this screen, reports. */
export interface Gestures {
  tap(): void;
  skip(by: number): void;
}

export function PlayerScreen({ player, gestures }: { player: PlayerState; gestures: RefObject<Gestures | null> }) {
  const { status, current, error, scrubber, command, eq, setEq } = player;
  const insets = useSafeAreaInsets();
  const window = useWindowDimensions();
  const [controls, setControls] = useState(true);
  const [settings, setSettings] = useState(false);
  const [skipped, setSkipped] = useState<number | null>(null);
  const [preview, setPreview] = useState<number | null>(null);
  const [track, setTrack] = useState<number | 'file' | null>(null);
  // Buffering is part of playing or of being paused, whichever it was before.
  const was = useRef(true);
  if (status && status.state !== 'buffering') was.current = status.state === 'playing';
  const playing = status !== null && was.current;
  const duration = status?.duration ?? 0;
  const position = preview ?? status?.position ?? 0;
  // A picture-in-picture window has no room for controls.
  const small = Math.min(window.width, window.height) < 260;
  const sound = status !== null && status.video === null;

  useImperativeHandle(gestures, () => ({ tap: () => setControls((c) => !c), skip: setSkipped }), []);

  // Subtitles belong to one file.
  useEffect(() => setTrack(null), [current?.uri]);

  // The controls go away by themselves while a video plays.
  const touched = useRef(0);
  const [stir, setStir] = useState(0);
  useEffect(() => {
    if (!controls || !playing || sound || preview !== null || settings) return;
    const t = setTimeout(() => setControls(false), HIDE_AFTER);
    return () => clearTimeout(t);
  }, [controls, playing, sound, preview, settings, stir]);
  const act = (f: () => void) => () => {
    touched.current++;
    setStir(touched.current);
    f();
  };

  useEffect(() => {
    if (skipped === null) return;
    const t = setTimeout(() => setSkipped(null), 600);
    return () => clearTimeout(t);
  }, [skipped]);

  useEffect(() => {
    const back = BackHandler.addEventListener('hardwareBackPress', () => {
      void player.close();
      return true;
    });
    return () => back.remove();
  }, [player]);

  const chooseTrack = async (to: number | 'file' | null) => {
    if (to === 'file') {
      const picked = await DocumentPicker.getDocumentAsync({ copyToCacheDirectory: true });
      const file = picked.assets?.[0];
      if (!file) return;
      if (await command({ cmd: 'subtitles', path: file.uri.replace(/^file:\/\//, '').split('/').map(decodeURIComponent).join('/') })) setTrack('file');
    } else if (await command(to === null ? { cmd: 'subtitles' } : { cmd: 'subtitles', track: to })) {
      setTrack(to);
    }
  };

  const setBand = (i: number, db: number) => {
    const next = eq.map((v, n) => (n === i ? db : v));
    setEq(next);
    return next;
  };

  return (
    <View pointerEvents="box-none" style={styles.screen}>
      <StatusBar hidden={!controls && !sound} style="light" />

      {sound && !small && (
        <View pointerEvents="none" style={[StyleSheet.absoluteFill, styles.centre, { backgroundColor: color.back }]}>
          {/* opaque: the last picture of the video before is still behind it */}
          <Text style={styles.note}>♪</Text>
          <Text style={styles.songTitle}>{current?.name}</Text>
        </View>
      )}
      {!!status?.subtitle && (
        <View pointerEvents="none" style={[styles.subtitles, { bottom: insets.bottom + (small ? 4 : controls ? 130 : 28) }]}>
          <Text style={[styles.subtitle, small && { fontSize: 9 }]}>{status.subtitle}</Text>
        </View>
      )}
      {skipped !== null && (
        <View pointerEvents="none" style={[StyleSheet.absoluteFill, styles.centre, { alignItems: skipped < 0 ? 'flex-start' : 'flex-end' }]}>
          <Text style={styles.skipped}>{skipped < 0 ? `« ${-skipped} s` : `${skipped} s »`}</Text>
        </View>
      )}
      {!error && (status === null || (status.state === 'buffering' && !controls)) && preview === null && (
        <View pointerEvents="none" style={[StyleSheet.absoluteFill, styles.centre]}>
          <ActivityIndicator size="large" color={color.accent} />
        </View>
      )}

      {(controls || sound) && !small && (
        <View pointerEvents="box-none" style={[StyleSheet.absoluteFill, styles.controls, { paddingTop: insets.top, paddingBottom: insets.bottom + 8, paddingLeft: insets.left + 8, paddingRight: insets.right + 8 }]}>
          <View style={styles.row}>
            <Button label="‹" hint="Back to the list" big={false} onPress={() => void player.close()} />
            <Text numberOfLines={1} style={styles.title}>{current?.name}</Text>
            {Platform.OS === 'android' && !sound && <Button label="PiP" hint="Small window over other apps" onPress={act(() => native.pictureInPicture())} />}
            <Button label="⋯" hint="Speed, subtitles and sound" onPress={() => setSettings(true)} />
          </View>
          <View style={[styles.row, styles.middle]}>
            <Button label="|‹" hint="Previous" onPress={act(() => player.step(-1))} />
            <Button label="−10" hint="Back 10 seconds" onPress={act(() => void command({ cmd: 'seek', by: -10 }))} />
            <Button big label={playing ? '❚❚' : '▶'} hint={playing ? 'Pause' : 'Play'} onPress={act(() => void command({ cmd: 'toggle' }))} />
            <Button label="+10" hint="Forward 10 seconds" onPress={act(() => void command({ cmd: 'seek', by: 10 }))} />
            <Button label="›|" hint="Next" onPress={act(() => player.step(1))} />
          </View>
          <View style={styles.row}>
            <Text style={styles.time}>{clock(position)}</Text>
            <Slider
              hint="Position"
              value={duration ? position / duration : 0}
              onMove={(v) => {
                setPreview(v * duration);
                if (duration) scrubber.move(v * duration);
              }}
              onEnd={(v) => {
                if (duration) scrubber.end(v * duration);
                // Until the seek is done, statuses still give the old position.
                setTimeout(() => setPreview(null), 250);
              }}
              onStep={(by) => void command({ cmd: 'seek', by: by * 10 })}
            />
            <Text style={styles.time}>{clock(status?.duration)}</Text>
          </View>
        </View>
      )}

      {(error ?? status?.error?.message) && (
        <View style={[styles.error, { top: insets.top + 60 }]}>
          <Text style={styles.errorText}>{error ?? status?.error?.message}</Text>
          {error && <Button label="OK" hint="Dismiss" onPress={player.dismissError} />}
        </View>
      )}

      <Modal transparent visible={settings} animationType="slide" onRequestClose={() => setSettings(false)} supportedOrientations={['portrait', 'landscape']}>
        <Pressable accessibilityLabel="Close" style={{ flex: 1 }} onPress={() => setSettings(false)} />
        <ScrollView style={styles.sheet} contentContainerStyle={{ padding: 16, paddingBottom: insets.bottom + 16 }}>
          <Text style={styles.heading}>Speed</Text>
          <View style={styles.wrap}>
            {SPEEDS.map((v) => (
              <Button key={v} label={`${v}×`} hint={`Speed ${v}`} on={status?.rate === v} onPress={() => void command({ cmd: 'rate', value: v })} />
            ))}
          </View>
          <Text style={styles.heading}>Subtitles</Text>
          <View style={styles.wrap}>
            <Button label="Off" hint="No subtitles" on={track === null} onPress={() => void chooseTrack(null)} />
            {status?.subtitle_tracks.map((t, i) => (
              <Button key={t.index} label={`${i + 1} · ${t.codec}`} hint={`Subtitle track ${i + 1}`} on={track === t.index} onPress={() => void chooseTrack(t.index)} />
            ))}
            <Button label="File…" hint="Subtitles from a file" on={track === 'file'} onPress={() => void chooseTrack('file')} />
          </View>
          <Text style={styles.heading}>Repeat</Text>
          <View style={styles.wrap}>
            <Button label={{ off: 'Off', all: 'All', one: 'One' }[player.repeat]} hint="Change what repeats" on={player.repeat !== 'off'} onPress={player.cycleRepeat} />
          </View>
          <View style={styles.row}>
            <Text style={[styles.heading, { flex: 1 }]}>Equalizer</Text>
            <Button
              label="Flat"
              hint="Reset the equalizer"
              onPress={() => {
                const flat = EQ_BANDS.map(() => 0);
                setEq(flat);
                void command({ cmd: 'effects', eq_db: flat });
              }}
            />
          </View>
          {EQ_BANDS.map((hz, i) => (
            <View key={hz} style={styles.row}>
              <Text style={styles.band}>{hz < 1000 ? hz : `${hz / 1000}k`}</Text>
              <Slider
                hint={`${hz} hertz`}
                value={((eq[i] ?? 0) + 12) / 24}
                onMove={(v) => setBand(i, Math.round(v * 24 - 12))}
                onEnd={(v) => void command({ cmd: 'effects', eq_db: setBand(i, Math.round(v * 24 - 12)) })}
                onStep={(by) => void command({ cmd: 'effects', eq_db: setBand(i, Math.min(12, Math.max(-12, (eq[i] ?? 0) + by))) })}
              />
              <Text style={styles.band}>{eq[i]} dB</Text>
            </View>
          ))}
          {status && (
            <>
              <Text style={styles.heading}>This file</Text>
              <Text style={styles.info}>{describe(status)}</Text>
              {status.video && <Text style={styles.info}>{`${status.video.frames_shown} frames shown, ${status.video.frames_skipped} skipped`}</Text>}
              {status.warnings.map((w) => <Text key={w} style={styles.info}>{w}</Text>)}
            </>
          )}
        </ScrollView>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1 },
  centre: { alignItems: 'center', justifyContent: 'center' },
  controls: { justifyContent: 'space-between', backgroundColor: '#00000066' },
  row: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  middle: { justifyContent: 'center', gap: 16 },
  wrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 4 },
  title: { flex: 1, color: color.text, fontSize: 16, fontWeight: '600' },
  time: { color: color.text, fontVariant: ['tabular-nums'], minWidth: 48, textAlign: 'center' },
  note: { color: color.accent, fontSize: 96 },
  songTitle: { color: color.text, fontSize: 20, fontWeight: '600', textAlign: 'center', paddingHorizontal: 32, marginBottom: 340 },
  subtitles: { zIndex: 1, position: 'absolute', left: 16, right: 16, alignItems: 'center' },
  subtitle: { color: '#fff', fontSize: 20, textAlign: 'center', backgroundColor: '#000000aa', paddingHorizontal: 8, paddingVertical: 2, borderRadius: 4 },
  skipped: { color: '#fff', fontSize: 22, fontWeight: '700', margin: 48 },
  error: { position: 'absolute', left: 16, right: 16, padding: 12, borderRadius: 12, backgroundColor: '#5b1a1a', flexDirection: 'row', alignItems: 'center' },
  errorText: { color: '#fff', flex: 1 },
  sheet: { flexGrow: 0, maxHeight: '75%', backgroundColor: color.panel, borderTopLeftRadius: 20, borderTopRightRadius: 20 },
  heading: { color: color.dim, fontSize: 13, fontWeight: '700', marginTop: 14, marginBottom: 6 },
  band: { color: color.dim, width: 48, fontSize: 12, textAlign: 'center' },
  info: { color: color.text, fontSize: 13, marginBottom: 4 },
});
