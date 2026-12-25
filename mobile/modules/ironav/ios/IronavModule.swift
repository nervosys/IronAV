import ExpoModulesCore

public class IronavModule: Module {
  public func definition() -> ModuleDefinition {
    Name("IronAV")
    Events("status", "action")

    OnCreate {
      DispatchQueue.main.async { [weak self] in
        Playback.shared.onStatus = { self?.sendEvent("status", ["json": $0]) }
        Playback.shared.onAction = { self?.sendEvent("action", ["name": $0]) }
      }
    }

    AsyncFunction("open") { (uri: String, title: String, options: String, promise: Promise) in
      let path = URL(string: uri).flatMap { $0.isFileURL ? $0.path : nil } ?? uri
      Playback.shared.open(path, title: title, options: options) { promise.resolve($0) }
    }.runOnQueue(.main)

    AsyncFunction("close") { (promise: Promise) in
      Playback.shared.close { promise.resolve(nil) }
    }.runOnQueue(.main)

    AsyncFunction("command") { (request: String, promise: Promise) in
      Playback.shared.command(request) { promise.resolve($0) }
    }.runOnQueue(.main)

    // Picked files are copied into the app, and the system's media library gives no files.
    Function("keepAccess") { (_: String) in true }
    AsyncFunction("library") { [[String: String]]() }
    Function("displayName") { (uri: String) -> String? in URL(string: uri)?.lastPathComponent }
    Function("pictureInPicture") { false }

    View(PlayerView.self) {
      Events("onTap", "onDoubleTap")
    }
  }
}
