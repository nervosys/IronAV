const { withAppBuildGradle } = require('expo/config-plugins');

const LINE = "        externalNativeBuild { cmake { arguments '-DCMAKE_OBJECT_PATH_MAX=240' } }";

/** Lets React Native's C++ build on Windows, where its object files would have paths that Ninja cannot make. */
module.exports = (config) =>
  withAppBuildGradle(config, (c) => {
    if (!c.modResults.contents.includes(LINE)) c.modResults.contents = c.modResults.contents.replace(/^( *defaultConfig \{\r?\n)/m, `$1${LINE}\n`);
    return c;
  });
