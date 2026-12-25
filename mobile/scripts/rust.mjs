// Builds crates/ironav-mobile for the phone: `node scripts/rust.mjs android|ios [--debug] [--abi arm64-v8a]...`
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, rmSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const mobile = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const root = resolve(mobile, '..');
const module = join(mobile, 'modules', 'ironav');
const [platform, ...rest] = process.argv.slice(2);
const profile = rest.includes('--debug') ? [] : ['--release'];
const abis = rest.flatMap((a, i) => (a === '--abi' ? [rest[i + 1]] : []));

function run(command, args, env = {}) {
  const { status, error } = spawnSync(command, args, { cwd: root, stdio: 'inherit', env: { ...process.env, ...env } });
  if (error) fail(`${command}: ${error.message}`);
  if (status !== 0) process.exit(status ?? 1);
}

function fail(message) {
  console.error(message);
  process.exit(1);
}

/** The newest NDK of the installed Android SDK. */
function ndk() {
  if (process.env.ANDROID_NDK_HOME) return process.env.ANDROID_NDK_HOME;
  const sdks = [
    process.env.ANDROID_HOME,
    process.env.LOCALAPPDATA && join(process.env.LOCALAPPDATA, 'Android', 'Sdk'),
    join(homedir(), 'Library', 'Android', 'sdk'),
    join(homedir(), 'Android', 'Sdk'),
  ];
  const dir = sdks.filter(Boolean).map((s) => join(s, 'ndk')).find(existsSync);
  const newest = dir && readdirSync(dir).sort((a, b) => a.localeCompare(b, 'en', { numeric: true })).at(-1);
  return newest ? join(dir, newest) : fail('No Android NDK found. Install one, or set ANDROID_NDK_HOME.');
}

if (platform === 'android') {
  const targets = (abis.length ? abis : ['arm64-v8a', 'x86_64']).flatMap((abi) => ['-t', abi]);
  const out = join(module, 'android', 'src', 'main', 'jniLibs');
  run('cargo', ['ndk', ...targets, '-P', '28', '-o', out, 'build', ...profile, '-p', 'ironav-mobile'], { ANDROID_NDK_HOME: ndk() });
} else if (platform === 'ios') {
  if (process.platform !== 'darwin') fail('The iOS library needs macOS with Xcode.');
  const out = join(module, 'ios', 'IronavMobile.xcframework');
  const target = process.env.CARGO_TARGET_DIR ?? join(root, 'target');
  const libraries = ['aarch64-apple-ios', 'aarch64-apple-ios-sim'].flatMap((triple) => {
    run('cargo', ['build', ...profile, '-p', 'ironav-mobile', '--target', triple]);
    return ['-library', join(target, triple, profile.length ? 'release' : 'debug', 'libironav_mobile.a')];
  });
  rmSync(out, { recursive: true, force: true });
  run('xcodebuild', ['-create-xcframework', ...libraries, '-output', out]);
} else {
  fail('Usage: node scripts/rust.mjs android|ios [--debug] [--abi arm64-v8a]...');
}
