package expo.modules.ironav

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.MediaMetadata
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import org.json.JSONObject
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * The one engine of the app, and what Android expects of a media app: audio focus, pausing when headphones are
 * pulled, a media session for the lock screen and buttons, and a foreground service while something plays.
 *
 * Everything that waits for the engine runs on `worker`, in order. While something plays, the status is also sent to
 * JavaScript four times a second; that goes on in the background, where JavaScript's own timers stop.
 */
internal object Playback {
  private val worker = Executors.newSingleThreadScheduledExecutor { Thread(it, "ironav-commands") }
  private val main = Handler(Looper.getMainLooper())
  private lateinit var app: Context
  private lateinit var audio: AudioManager

  var engine = 0L
    private set
  var session: MediaSession? = null
    private set
  var title = ""
    private set

  /** The last status, or null when no file is open. Set on the worker, read anywhere. */
  @Volatile var status: JSONObject? = null
    private set
  private var statusListener: ((String) -> Unit)? = null
  private var actionListener: ((String) -> Unit)? = null
  private val viewListeners = mutableSetOf<() -> Unit>()

  private var focused = false
  private var resumeOnFocus = false
  private var ticking = false
  private var wasPlaying = false

  /** What the media session was told last. */
  private var told = ""
  private var toldState: String? = null
  private var toldPosition = 0L
  private var toldAt = 0L

  fun start(context: Context) {
    if (engine != 0L) return
    app = context.applicationContext
    audio = app.getSystemService(AudioManager::class.java)
    engine = Native.create(app)
    if (engine == 0L) Log.e("ironav", "the engine did not start")
    session = MediaSession(app, "ironav").apply { setCallback(buttons, main) }
    app.registerReceiver(noisy, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
  }

  fun listen(status: ((String) -> Unit)?, action: ((String) -> Unit)?) {
    statusListener = status
    actionListener = action
  }

  /** Views want to know when the picture's shape may have changed. On the main thread. */
  fun addView(changed: () -> Unit) = viewListeners.add(changed)
  fun removeView(changed: () -> Unit) = viewListeners.remove(changed)

  fun open(path: String, name: String, options: String, done: (String) -> Unit) = worker.execute {
    val plays = JSONObject(options.ifBlank { "{}" }).optBoolean("autoplay", true)
    if (plays) takeFocus()
    title = name
    val answer = Native.nOpen(engine, path, options)
    refresh()
    done(answer)
  }

  fun close(done: () -> Unit) = worker.execute {
    Native.nClose(engine)
    refresh()
    done()
  }

  fun command(request: String, done: (String) -> Unit = {}) = worker.execute {
    when (JSONObject(request).optString("cmd")) {
      "play", "toggle", "rate" -> takeFocus()
    }
    val answer = Native.nCommand(engine, request)
    refresh()
    done(answer)
  }

  /** Reads the status and passes it on. On the worker. */
  private fun refresh() {
    val text = Native.nStatus(engine)
    val s = if (text == "null" || text.isEmpty()) null else JSONObject(text)
    status = s
    statusListener?.invoke(text)
    val state = s?.optString("state")
    val playing = state == "playing" || state == "buffering"
    updateSession(s, state)
    if (playing && !ticking) {
      ticking = true
      worker.schedule(::tick, 250, TimeUnit.MILLISECONDS)
    }
    if (playing != wasPlaying) {
      wasPlaying = playing
      main.post { PlaybackService.update(app, playing) }
    }
    if (s == null || state == "ended") dropFocus()
    main.post { viewListeners.forEach { it() } }
  }

  private fun tick() {
    ticking = false
    refresh()
  }

  private fun updateSession(s: JSONObject?, state: String?) {
    val session = session ?: return
    if (s == null) {
      session.isActive = false
      return
    }
    val position = (s.optDouble("position", 0.0) * 1000).toLong()
    val rate = s.optDouble("rate", 1.0)
    // Android counts on by itself, so only a change or a jump is news.
    val now = SystemClock.elapsedRealtime()
    val expected = toldPosition + if (toldState == "playing") ((now - toldAt) * rate).toLong() else 0L
    val same = session.isActive && told == "$state $rate $title ${s.opt("duration")}" && abs(position - expected) < 500
    if (same) return
    told = "$state $rate $title ${s.opt("duration")}"
    toldState = state
    toldPosition = position
    toldAt = now
    val code = when (state) {
      "playing" -> PlaybackState.STATE_PLAYING
      "buffering" -> PlaybackState.STATE_BUFFERING
      "ended" -> PlaybackState.STATE_STOPPED
      "error" -> PlaybackState.STATE_ERROR
      else -> PlaybackState.STATE_PAUSED
    }
    session.setPlaybackState(
      PlaybackState.Builder()
        .setActions(
          PlaybackState.ACTION_PLAY or PlaybackState.ACTION_PAUSE or PlaybackState.ACTION_PLAY_PAUSE or
            PlaybackState.ACTION_SEEK_TO or PlaybackState.ACTION_SKIP_TO_NEXT or PlaybackState.ACTION_SKIP_TO_PREVIOUS
        )
        .setState(code, position, rate.toFloat())
        .build()
    )
    session.setMetadata(
      MediaMetadata.Builder()
        .putString(MediaMetadata.METADATA_KEY_TITLE, title)
        .putLong(MediaMetadata.METADATA_KEY_DURATION, (s.optDouble("duration", 0.0).takeIf { !it.isNaN() } ?: 0.0).times(1000).toLong())
        .build()
    )
    session.isActive = true
  }

  private val buttons = object : MediaSession.Callback() {
    override fun onPlay() { command("""{"cmd":"play"}""") }
    override fun onPause() { command("""{"cmd":"pause"}""") }
    override fun onStop() { command("""{"cmd":"pause"}""") }
    override fun onSeekTo(pos: Long) { command("""{"cmd":"seek","to":${pos / 1000.0}}""") }
    override fun onSkipToNext() { actionListener?.invoke("next") }
    override fun onSkipToPrevious() { actionListener?.invoke("previous") }
  }

  private val noisy = object : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) { command("""{"cmd":"pause"}""") }
  }

  private val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
    .setAudioAttributes(
      AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_MOVIE).build()
    )
    .setOnAudioFocusChangeListener({ change ->
      when (change) {
        AudioManager.AUDIOFOCUS_LOSS, AudioManager.AUDIOFOCUS_LOSS_TRANSIENT -> {
          val playing = wasPlaying
          // `command` runs later, and `play` would ask for the focus again
          worker.execute {
            focused = false
            resumeOnFocus = playing && change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT
          }
          command("""{"cmd":"pause"}""")
        }
        AudioManager.AUDIOFOCUS_GAIN -> worker.execute {
          focused = true
          if (resumeOnFocus) {
            resumeOnFocus = false
            command("""{"cmd":"play"}""")
          }
        }
      }
    }, main)
    .build()

  private fun takeFocus() {
    if (!focused) focused = audio.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
  }

  private fun dropFocus() {
    if (focused) {
      focused = false
      audio.abandonAudioFocusRequest(focus)
    }
  }
}
