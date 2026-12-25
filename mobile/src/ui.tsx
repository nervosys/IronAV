import { useRef, useState } from 'react';
import { type GestureResponderEvent, Pressable, StyleSheet, Text, View, type ViewStyle } from 'react-native';

export const color = { back: '#0b0d10', panel: '#171b21', line: '#2a3039', text: '#f2f4f7', dim: '#9aa4b2', accent: '#ff7a2f' };

export function Button(p: { label: string; hint: string; onPress: () => void; on?: boolean; big?: boolean; style?: ViewStyle }) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={p.hint}
      accessibilityState={{ selected: !!p.on }}
      hitSlop={6}
      onPress={p.onPress}
      style={({ pressed }) => [styles.button, p.big && styles.big, p.on && styles.on, pressed && { opacity: 0.5 }, p.style]}
    >
      <Text style={[styles.label, p.big && styles.bigLabel]}>{p.label}</Text>
    </Pressable>
  );
}

/** A bar to drag along, from 0 to 1. `onMove` is called during the drag and `onEnd` once after it. */
export function Slider(p: { value: number; hint: string; onMove: (v: number) => void; onEnd: (v: number) => void; onStep?: (by: 1 | -1) => void }) {
  const width = useRef(1);
  const [dragged, setDragged] = useState<number | null>(null);
  const before = useRef(0);
  // Where the finger is on the bar: `locationX` is relative to whatever it touches, so the parts below ignore touches.
  const at = (e: GestureResponderEvent) => Math.min(1, Math.max(0, e.nativeEvent.locationX / width.current));
  const drag = (e: GestureResponderEvent) => {
    const v = at(e);
    setDragged(v);
    p.onMove(v);
  };
  const shown = `${(dragged ?? Math.min(1, Math.max(0, p.value))) * 100}%` as const;
  return (
    <View
      accessible
      accessibilityRole="adjustable"
      accessibilityLabel={p.hint}
      accessibilityActions={[{ name: 'increment' }, { name: 'decrement' }]}
      onAccessibilityAction={(e) => p.onStep?.(e.nativeEvent.actionName === 'increment' ? 1 : -1)}
      style={styles.slider}
      onLayout={(e) => (width.current = Math.max(1, e.nativeEvent.layout.width))}
      onStartShouldSetResponder={() => true}
      onMoveShouldSetResponder={() => true}
      onResponderTerminationRequest={() => false}
      onResponderGrant={(e) => {
        before.current = p.value;
        drag(e);
      }}
      onResponderMove={drag}
      onResponderRelease={(e) => {
        p.onEnd(at(e));
        setDragged(null);
      }}
      // The finger was scrolling what the bar is in.
      onResponderTerminate={() => {
        p.onEnd(before.current);
        setDragged(null);
      }}
    >
      <View pointerEvents="none" style={styles.track}>
        <View style={[styles.done, { width: shown }]} />
      </View>
      <View pointerEvents="none" style={[styles.knob, { left: shown }]} />
    </View>
  );
}

const styles = StyleSheet.create({
  button: { minWidth: 48, minHeight: 48, paddingHorizontal: 10, borderRadius: 24, alignItems: 'center', justifyContent: 'center' },
  big: { width: 72, height: 72, borderRadius: 36, backgroundColor: '#ffffff22' },
  on: { backgroundColor: '#ff7a2f44' },
  label: { color: color.text, fontSize: 16, fontWeight: '600' },
  bigLabel: { fontSize: 28 },
  slider: { flex: 1, height: 48, justifyContent: 'center' },
  track: { height: 4, borderRadius: 2, backgroundColor: '#ffffff44', overflow: 'hidden' },
  done: { height: 4, backgroundColor: color.accent },
  knob: { position: 'absolute', width: 16, height: 16, borderRadius: 8, marginLeft: -8, backgroundColor: color.accent },
});
