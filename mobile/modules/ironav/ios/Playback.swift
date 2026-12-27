import AVFoundation
import Foundation
import MediaPlayer
import UIKit

/// The one engine of the process, and what iOS wants to know about playback. Main thread only, but for `worker`.
final class Playback {
  static let shared = Playback()

  let engine = ironav_create()
  /// Runs commands one after another, off the main thread.
  private let worker = DispatchQueue(label: "ironav.worker", qos: .userInitiated)
  private var timer: Timer?
  private var title = ""
  private var interrupted = false
  private var decoder: String?
  private(set) var status: [String: Any]?

  var onStatus: ((String) -> Void)?
  var onAction: ((String) -> Void)?
  let changed = Notification.Name("ironav.status")

  private init() {
    let center = NotificationCenter.default
    center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) { [weak self] n in
      self?.interruption(n)
    }
    center.addObserver(forName: AVAudioSession.routeChangeNotification, object: nil, queue: .main) { [weak self] n in
      let reason = n.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
      // Unplugged headphones must not turn into a loudspeaker.
      if reason == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue { self?.command(#"{"cmd":"pause"}"#) }
    }
    let remote = MPRemoteCommandCenter.shared()
    for (button, request) in [(remote.playCommand, "play"), (remote.pauseCommand, "pause"), (remote.togglePlayPauseCommand, "toggle")] {
      button.addTarget { [weak self] _ in
        self?.command("{\"cmd\":\"\(request)\"}")
        return .success
      }
    }
    for (button, name) in [(remote.nextTrackCommand, "next"), (remote.previousTrackCommand, "previous")] {
      button.addTarget { [weak self] _ in
        self?.onAction?(name)
        return .success
      }
    }
    remote.changePlaybackPositionCommand.addTarget { [weak self] event in
      guard let event = event as? MPChangePlaybackPositionCommandEvent else { return .commandFailed }
      self?.command("{\"cmd\":\"seek\",\"to\":\(event.positionTime)}")
      return .success
    }
  }

  func open(_ path: String, title: String, options: String, done: @escaping (String?) -> Void) {
    self.title = title
    try? AVAudioSession.sharedInstance().setCategory(.playback)
    try? AVAudioSession.sharedInstance().setActive(true)
    run({ ironav_open($0, path, options) }, done)
  }

  func close(done: @escaping () -> Void) {
    run({ ironav_close($0); return nil }) { _ in
      try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
      done()
    }
  }

  func command(_ request: String, done: ((String?) -> Void)? = nil) {
    run({ ironav_command($0, request) }) { done?($0) }
  }

  private func run(_ work: @escaping (OpaquePointer?) -> UnsafeMutablePointer<CChar>?, _ done: @escaping (String?) -> Void) {
    worker.async { [engine] in
      let answer = work(engine)
      let text = answer.map { String(cString: $0) }
      ironav_string_free(answer)
      DispatchQueue.main.async {
        done(text)
        self.tick()
      }
    }
  }

  private func tick() {
    let answer = ironav_status(engine)
    let json = answer.map { String(cString: $0) } ?? "null"
    ironav_string_free(answer)
    status = (try? JSONSerialization.jsonObject(with: Data(json.utf8), options: .fragmentsAllowed)) as? [String: Any]
    let using = (status?["video"] as? [String: Any])?["decoder"] as? String
    if using != decoder {
      decoder = using
      // Told apart from the rest of the system's log by its beginning.
      NSLog("IronAV: video decoder %@", using ?? "none")
    }
    onStatus?(json)
    NotificationCenter.default.post(name: changed, object: nil)
    let state = status?["state"] as? String
    let playing = state == "playing" || state == "buffering"
    UIApplication.shared.isIdleTimerDisabled = playing && status?["video"] is [String: Any]
    nowPlaying(playing)
    if playing, timer == nil {
      timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in self?.tick() }
    } else if !playing {
      timer?.invalidate()
      timer = nil
    }
  }

  private func nowPlaying(_ playing: Bool) {
    guard let s = status else {
      MPNowPlayingInfoCenter.default().nowPlayingInfo = nil
      return
    }
    var info: [String: Any] = [
      MPMediaItemPropertyTitle: title,
      MPNowPlayingInfoPropertyElapsedPlaybackTime: s["position"] as? Double ?? 0,
      MPNowPlayingInfoPropertyPlaybackRate: playing ? s["rate"] as? Double ?? 1 : 0,
    ]
    if let duration = s["duration"] as? Double { info[MPMediaItemPropertyPlaybackDuration] = duration }
    MPNowPlayingInfoCenter.default().nowPlayingInfo = info
  }

  private func interruption(_ n: Notification) {
    guard let kind = n.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt else { return }
    if kind == AVAudioSession.InterruptionType.began.rawValue {
      interrupted = status?["state"] as? String == "playing"
      command(#"{"cmd":"pause"}"#)
    } else if interrupted {
      interrupted = false
      let options = AVAudioSession.InterruptionOptions(rawValue: n.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0)
      if options.contains(.shouldResume) {
        try? AVAudioSession.sharedInstance().setActive(true)
        command(#"{"cmd":"play"}"#)
      }
    }
  }
}
