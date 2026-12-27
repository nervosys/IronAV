import ExpoModulesCore
import UIKit

/// The layer the video is drawn on, in the picture's shape. Pinching switches between fitting and filling the view.
class PlayerView: ExpoView {
  let onTap = EventDispatcher()
  let onDoubleTap = EventDispatcher()
  /// Not the layer of a view: the engine sets it up on its own thread, and UIKit forbids that for those.
  private let metal = CAMetalLayer()
  private var attached = false
  private var fill = false

  required init(appContext: AppContext? = nil) {
    super.init(appContext: appContext)
    clipsToBounds = true
    layer.addSublayer(metal)
    let double = UITapGestureRecognizer(target: self, action: #selector(doubleTapped))
    double.numberOfTapsRequired = 2
    let single = UITapGestureRecognizer(target: self, action: #selector(tapped))
    single.require(toFail: double)
    let pinch = UIPinchGestureRecognizer(target: self, action: #selector(pinched))
    [double, single, pinch].forEach(addGestureRecognizer)
    let center = NotificationCenter.default
    center.addObserver(self, selector: #selector(place), name: Playback.shared.changed, object: nil)
    // Metal must not draw in the background. Sound goes on.
    center.addObserver(self, selector: #selector(hide), name: UIApplication.didEnterBackgroundNotification, object: nil)
    center.addObserver(self, selector: #selector(place), name: UIApplication.didBecomeActiveNotification, object: nil)
  }

  deinit {
    if attached { ironav_detach(Playback.shared.engine) }
  }

  override func didMoveToWindow() {
    super.didMoveToWindow()
    if window == nil { hide() } else { place() }
  }

  override func layoutSubviews() {
    super.layoutSubviews()
    place()
  }

  @objc private func hide() {
    if attached {
      attached = false
      ironav_detach(Playback.shared.engine)
    }
  }

  @objc private func place() {
    guard let screen = window?.screen, bounds.width > 0, bounds.height > 0 else { return }
    guard UIApplication.shared.applicationState != .background else { return }
    var size = bounds.size
    if let video = Playback.shared.status?["video"] as? [String: Any],
      let w = video["width"] as? Double, let h = video["height"] as? Double, w > 0, h > 0 {
      let turned = (video["rotation"] as? Int ?? 0) % 180 != 0
      let (w, h) = turned ? (h, w) : (w, h)
      let (across, down) = (bounds.width / w, bounds.height / h)
      let scale = fill ? max(across, down) : min(across, down)
      size = CGSize(width: w * scale, height: h * scale)
    }
    let frame = CGRect(x: (bounds.width - size.width) / 2, y: (bounds.height - size.height) / 2, width: size.width, height: size.height)
    if attached, frame == metal.frame { return }
    let scale = screen.nativeScale
    // a layer of its own would glide to its new place
    CATransaction.begin()
    CATransaction.setDisableActions(true)
    metal.frame = frame
    metal.contentsScale = scale
    CATransaction.commit()
    let (width, height) = (UInt32(max(1, size.width * scale)), UInt32(max(1, size.height * scale)))
    if attached {
      ironav_resize(Playback.shared.engine, width, height)
    } else {
      attached = true
      ironav_attach(Playback.shared.engine, Unmanaged.passUnretained(metal).toOpaque(), width, height)
    }
  }

  @objc private func tapped() {
    onTap([:])
  }

  @objc private func doubleTapped(_ g: UITapGestureRecognizer) {
    let by = g.location(in: self).x < bounds.midX ? -10 : 10
    Playback.shared.command("{\"cmd\":\"seek\",\"by\":\(by)}")
    onDoubleTap(["by": by])
  }

  @objc private func pinched(_ g: UIPinchGestureRecognizer) {
    if g.scale > 1.1 || g.scale < 0.9 {
      fill = g.scale > 1
      g.scale = 1
      place()
    }
  }
}
