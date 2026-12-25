import * as DocumentPicker from 'expo-document-picker';
import { StatusBar } from 'expo-status-bar';
import { useCallback, useEffect, useRef, useState } from 'react';
import { AppState, FlatList, Linking, PermissionsAndroid, Platform, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { native, PlayerView, type LibraryItem } from './modules/ironav';
import { clock, type Media } from './src/engine.ts';
import { PlayerScreen, type Gestures } from './src/PlayerScreen.tsx';
import { Button, color } from './src/ui.tsx';
import { type PlayerState, usePlayer } from './src/usePlayer.ts';

type Kind = 'all' | 'video' | 'audio';

async function allowed() {
  if (Platform.OS !== 'android') return false;
  const P = PermissionsAndroid.PERMISSIONS;
  const wanted = Number(Platform.Version) >= 33 ? [P.READ_MEDIA_VIDEO, P.READ_MEDIA_AUDIO, P.POST_NOTIFICATIONS] : [P.READ_EXTERNAL_STORAGE];
  const got = await PermissionsAndroid.requestMultiple(wanted);
  return Object.entries(got).some(([name, v]) => v === 'granted' && name !== P.POST_NOTIFICATIONS);
}

function Main() {
  const player = usePlayer();
  const gestures = useRef<Gestures>(null);
  return (
    <View style={styles.stage}>
      {/* Always there: the engine asks for the surface when it opens a file. */}
      <PlayerView style={StyleSheet.absoluteFill} onTap={() => gestures.current?.tap()} onDoubleTap={(e) => gestures.current?.skip(e.nativeEvent.by)} />
      {player.current && <PlayerScreen player={player} gestures={gestures} />}
      <Library player={player} hidden={!!player.current} />
    </View>
  );
}

/** Stays loaded under the player, so that going back finds it as it was. */
function Library({ player, hidden }: { player: PlayerState; hidden: boolean }) {
  const [library, setLibrary] = useState<LibraryItem[]>([]);
  const [refused, setRefused] = useState(false);
  const [kind, setKind] = useState<Kind>('all');
  const [search, setSearch] = useState('');
  const { play } = player;
  const start = useRef(play);
  start.current = play;

  const load = useCallback(async () => {
    const ok = await allowed();
    setRefused(!ok && Platform.OS === 'android');
    if (ok) setLibrary(await native.library());
  }, []);

  useEffect(() => {
    void load();
    // A file that another app handed over.
    const openLink = (uri: string | null | undefined) => {
      if (uri && /^(content|file):/.test(uri)) start.current([{ uri, name: native.displayName(uri) ?? decodeURIComponent(uri.split('/').pop() ?? '') }], 0);
    };
    void Linking.getInitialURL().then(openLink);
    const links = Linking.addEventListener('url', ({ url }) => openLink(url));
    return () => links.remove();
  }, [load]);

  // New recordings show up when the user comes back.
  useEffect(() => {
    if (refused || Platform.OS !== 'android') return;
    const s = AppState.addEventListener('change', (state) => {
      if (state === 'active') void native.library().then(setLibrary);
    });
    return () => s.remove();
  }, [refused]);

  const pick = async () => {
    const picked = await DocumentPicker.getDocumentAsync({ type: ['video/*', 'audio/*', 'application/x-matroska', 'application/octet-stream'], multiple: true, copyToCacheDirectory: Platform.OS === 'ios' });
    const files: Media[] = (picked.assets ?? []).map((a) => ({ uri: a.uri, name: a.name }));
    if (files.length) player.play(files, 0);
  };

  const words = search.trim().toLowerCase();
  const shown = library.filter((m) => (kind === 'all' || m.kind === kind) && m.name.toLowerCase().includes(words));
  return (
    <SafeAreaView style={[styles.screen, hidden && { display: 'none' }]}>
      {!hidden && <StatusBar style="light" />}
      <View style={styles.header}>
        <Text style={styles.brand}>IronAV</Text>
        <Button label="Open…" hint="Choose files" onPress={() => void pick()} />
      </View>
      <TextInput style={styles.search} placeholder="Search" placeholderTextColor={color.dim} value={search} onChangeText={setSearch} autoCorrect={false} />
      <View style={styles.kinds}>
        {(['all', 'video', 'audio'] as const).map((k) => (
          <Button key={k} label={{ all: 'All', video: 'Video', audio: 'Audio' }[k]} hint={`Show ${k}`} on={kind === k} onPress={() => setKind(k)} />
        ))}
      </View>
      <FlatList
        data={shown}
        keyExtractor={(m) => m.uri}
        initialNumToRender={14}
        renderItem={({ item, index }) => (
          <Pressable accessibilityRole="button" style={({ pressed }) => [styles.item, pressed && { backgroundColor: color.panel }]} onPress={() => player.play(shown, index)}>
            <Text style={styles.icon}>{item.kind === 'video' ? '▶' : '♪'}</Text>
            <View style={{ flex: 1 }}>
              <Text numberOfLines={1} style={styles.name}>{item.name}</Text>
              <Text style={styles.detail}>{`${clock(item.duration || null)} · ${(item.size / 1e6).toFixed(1)} MB`}</Text>
            </View>
          </Pressable>
        )}
        ListEmptyComponent={
          <View style={styles.empty}>
            <Text style={styles.detail}>{refused ? 'IronAV may not read your media. Allow it, or open files one by one.' : 'Nothing here. Open a file to play it.'}</Text>
            {refused && <Button label="Settings" hint="Open the app's settings" onPress={() => void Linking.openSettings()} />}
          </View>
        }
      />
    </SafeAreaView>
  );
}

export default function App() {
  return (
    <SafeAreaProvider style={{ backgroundColor: color.back }}>
      <Main />
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  stage: { flex: 1, backgroundColor: '#000' },
  screen: { flex: 1, backgroundColor: color.back },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 16, paddingVertical: 8 },
  brand: { color: color.text, fontSize: 28, fontWeight: '800' },
  search: { marginHorizontal: 16, paddingHorizontal: 14, height: 44, borderRadius: 12, backgroundColor: color.panel, color: color.text },
  kinds: { flexDirection: 'row', paddingHorizontal: 12, paddingVertical: 6 },
  item: { flexDirection: 'row', alignItems: 'center', gap: 14, paddingHorizontal: 16, minHeight: 64 },
  icon: { color: color.accent, fontSize: 20, width: 28, textAlign: 'center' },
  name: { color: color.text, fontSize: 16 },
  detail: { color: color.dim, fontSize: 13 },
  empty: { alignItems: 'center', gap: 12, padding: 48 },
});
