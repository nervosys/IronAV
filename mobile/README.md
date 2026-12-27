# IronAV for phones

A video and audio player. The engine is IronAV, in Rust ([`crates/ironav-mobile`](../crates/ironav-mobile)). The interface is TypeScript, with [Expo](https://expo.dev). A small native module ([`modules/ironav`](modules/ironav)) joins them.

## How it plays

- **Hardware first.** On Android, the phone's own decoder draws straight on the screen. No picture is copied, and HDR is left to the display. The app asks the phone which decoder can do a format, 10-bit video included.
- **IronAV for the rest.** Files the hardware refuses, such as ProRes, are decoded by IronAV and drawn by the GPU. If the hardware fails during a file, IronAV takes over at the same position.
- **When a phone cannot keep up**, pictures that no other picture needs are not decoded, and far behind, playback jumps to the next keyframe. Sound does not stop.
- **JavaScript is not in the way.** Timing, sound and taps to skip are native. JavaScript hears four times a second how far playback is.

It plays files from the phone's library, from the file picker and from other apps. It has speeds from 0.5× to 3× at the same pitch, text subtitles from the file or beside it, an equalizer, picture-in-picture, and sound in the background with controls on the lock screen.

## Build for Android

You need Node 22, Rust, the Android SDK with an NDK, and JDK 21.

```sh
rustup target add aarch64-linux-android x86_64-linux-android
cargo install cargo-ndk
cd mobile
npm install
npm run rust:android -- --abi arm64-v8a   # x86_64 for an emulator on a PC
npx expo run:android --variant release
```

Run `npm run rust:android` again after each change to the Rust code. On Windows, keep the repository in a short path, such as `C:\src\IronAV`: the C++ parts of React Native make very long paths.

## Build for iOS

This needs a Mac with Xcode, and **has not been built or tried yet**.

```sh
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
npm run rust:ios
npx expo run:ios
```

H.264 (8 bits) and HEVC (8 and 10 bits) are decoded by VideoToolbox, and everything else in software, so large VP9 and AV1 videos will be slow. CI builds the iOS app for the simulator; it has not been run on a device yet. There is no picture-in-picture and no media library there: open files with the picker.

## Tests

```sh
npm run typecheck
npm test
cargo test -p ironav-mobile -p ironav-player
```

## Not there yet

- Subtitles that are pictures (PGS, VobSub).
- Fast software decoding on phones: IronAV's SIMD code is for x86 only.
- Streaming from the network.
