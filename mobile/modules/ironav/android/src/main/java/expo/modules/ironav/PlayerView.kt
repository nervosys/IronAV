package expo.modules.ironav

import android.annotation.SuppressLint
import android.content.Context
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.SurfaceHolder
import android.view.SurfaceView
import expo.modules.kotlin.AppContext
import expo.modules.kotlin.viewevent.EventDispatcher
import expo.modules.kotlin.views.ExpoView
import kotlin.math.min
import kotlin.math.max

/** The surface the video is drawn on, in the picture's shape. Pinching switches between fitting and filling the view. */
@SuppressLint("ViewConstructor", "ClickableViewAccessibility")
class PlayerView(context: Context, appContext: AppContext) : ExpoView(context, appContext), SurfaceHolder.Callback {
  private val onTap by EventDispatcher()
  private val onDoubleTap by EventDispatcher()
  private val surface = SurfaceView(context)
  private var attached = false
  private var fill = false
  private val changed: () -> Unit = { place() }

  init {
    clipChildren = true
    surface.holder.addCallback(this)
    addView(surface)
  }

  override fun onAttachedToWindow() {
    super.onAttachedToWindow()
    Playback.addView(changed)
    place()
  }

  override fun onDetachedFromWindow() {
    Playback.removeView(changed)
    super.onDetachedFromWindow()
  }

  override fun onLayout(moved: Boolean, l: Int, t: Int, r: Int, b: Int) = place()

  private var placed = listOf<Int>()

  /** Gives the surface the picture's shape. React Native does not lay out children it does not know. */
  private fun place() {
    val video = Playback.status?.optJSONObject("video")
    keepScreenOn = video != null && Playback.status?.optString("state") == "playing"
    if (width == 0 || height == 0) return
    var w = video?.optInt("width") ?: 0
    var h = video?.optInt("height") ?: 0
    if (video != null && video.optInt("rotation") % 180 != 0) w = h.also { h = w }
    if (w <= 0 || h <= 0) {
      w = width
      h = height
    }
    val across = width.toFloat() / w
    val down = height.toFloat() / h
    val scale = if (fill) max(across, down) else min(across, down)
    val sw = (w * scale).toInt().coerceAtLeast(1)
    val sh = (h * scale).toInt().coerceAtLeast(1)
    val left = (width - sw) / 2
    val top = (height - sh) / 2
    val place = listOf(left, top, sw, sh)
    if (place == placed) return
    placed = place
    surface.measure(MeasureSpec.makeMeasureSpec(sw, MeasureSpec.EXACTLY), MeasureSpec.makeMeasureSpec(sh, MeasureSpec.EXACTLY))
    surface.layout(left, top, left + sw, top + sh)
  }

  override fun surfaceCreated(holder: SurfaceHolder) = Unit

  override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
    if (attached) {
      Native.nResize(Playback.engine, width, height)
    } else {
      attached = true
      Native.nAttach(Playback.engine, holder.surface, width, height)
    }
  }

  override fun surfaceDestroyed(holder: SurfaceHolder) {
    if (attached) {
      attached = false
      Native.nDetach(Playback.engine)
    }
  }

  private val taps = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
    override fun onDown(e: MotionEvent) = true

    override fun onSingleTapConfirmed(e: MotionEvent): Boolean {
      onTap(emptyMap())
      return true
    }

    override fun onDoubleTap(e: MotionEvent): Boolean {
      // Skips at once, without a trip through JavaScript.
      val by = if (e.x < width / 2f) -10 else 10
      Playback.command("""{"cmd":"seek","by":$by}""")
      onDoubleTap(mapOf("by" to by))
      return true
    }
  })

  private val pinch = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
    override fun onScaleEnd(d: ScaleGestureDetector) = Unit

    override fun onScale(d: ScaleGestureDetector): Boolean {
      if (d.scaleFactor > 1.1f || d.scaleFactor < 0.9f) {
        fill = d.scaleFactor > 1f
        place()
        return true
      }
      return false
    }
  })

  override fun onTouchEvent(e: MotionEvent): Boolean {
    pinch.onTouchEvent(e)
    taps.onTouchEvent(e)
    return true
  }
}
