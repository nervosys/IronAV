import { requireNativeModule, requireNativeView } from 'expo';
import type { ComponentType } from 'react';
import type { NativeSyntheticEvent, ViewProps } from 'react-native';

export interface Subscription {
  remove(): void;
}

export interface LibraryItem {
  uri: string;
  name: string;
  /** Seconds. */
  duration: number;
  size: number;
  /** Seconds since 1970. */
  added: number;
  kind: 'video' | 'audio';
}

/** Answers and statuses are JSON text; `src/engine.ts` reads them. */
interface NativeModule {
  open(uri: string, title: string, options: string): Promise<string>;
  close(): Promise<void>;
  command(request: string): Promise<string>;
  keepAccess(uri: string): boolean;
  /** The name of the file behind a link from another app. */
  displayName(uri: string): string | null;
  library(): Promise<LibraryItem[]>;
  pictureInPicture(): boolean;
  /** `status`: four times a second while playing, and after each command. */
  addListener(event: 'status', listener: (e: { json: string }) => void): Subscription;
  /** `action`: a button outside the app, on the lock screen or headphones. */
  addListener(event: 'action', listener: (e: { name: 'next' | 'previous' }) => void): Subscription;
}

export const native = requireNativeModule<NativeModule>('IronAV');

export interface PlayerViewProps extends ViewProps {
  onTap?: () => void;
  /** The view has skipped by itself; `by` is in seconds. */
  onDoubleTap?: (event: NativeSyntheticEvent<{ by: number }>) => void;
}

export const PlayerView: ComponentType<PlayerViewProps> = requireNativeView('IronAV');
