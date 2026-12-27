Pod::Spec.new do |s|
  s.name           = 'Ironav'
  s.version        = '0.2.0'
  s.summary        = 'IronAV player view for Expo'
  s.license        = 'AGPL-3.0-or-later'
  s.author         = 'Nervosys'
  s.homepage       = 'https://github.com/nervosys/IronAV'
  s.platforms      = { :ios => '16.4' }
  s.swift_version  = '5.9'
  s.source         = { git: 'https://github.com/nervosys/IronAV.git' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'
  s.source_files = '*.{h,swift}'
  s.public_header_files = 'ironav_mobile.h'
  # Built, not checked in: `npm run rust:ios` in mobile/ (needs macOS).
  s.vendored_frameworks = 'IronavMobile.xcframework'
  s.frameworks = 'Metal', 'QuartzCore', 'AVFoundation', 'AudioToolbox', 'MediaPlayer', 'VideoToolbox', 'CoreMedia', 'CoreVideo'
  s.pod_target_xcconfig = { 'DEFINES_MODULE' => 'YES' }
end
