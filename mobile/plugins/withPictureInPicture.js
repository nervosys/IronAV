const { AndroidConfig, withAndroidManifest } = require('expo/config-plugins');

/** Lets the main activity shrink to a small window over other apps. */
module.exports = (config) =>
  withAndroidManifest(config, (c) => {
    const activity = AndroidConfig.Manifest.getMainActivityOrThrow(c.modResults);
    activity.$['android:supportsPictureInPicture'] = 'true';
    return c;
  });
