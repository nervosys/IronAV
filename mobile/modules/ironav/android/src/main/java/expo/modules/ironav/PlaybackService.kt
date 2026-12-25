package expo.modules.ironav

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log

/** Keeps the app alive while it plays in the background, and shows Android's media controls. */
class PlaybackService : Service() {
  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    val session = Playback.session
    if (session == null) {
      stopSelf()
      return START_NOT_STICKY
    }
    getSystemService(NotificationManager::class.java)
      .createNotificationChannel(NotificationChannel(CHANNEL, "Playback", NotificationManager.IMPORTANCE_LOW))
    val open = packageManager.getLaunchIntentForPackage(packageName)?.let {
      PendingIntent.getActivity(this, 0, it, PendingIntent.FLAG_IMMUTABLE)
    }
    val notification = Notification.Builder(this, CHANNEL)
      .setSmallIcon(android.R.drawable.ic_media_play)
      .setContentTitle(Playback.title)
      .setContentIntent(open)
      .setStyle(Notification.MediaStyle().setMediaSession(session.sessionToken))
      .build()
    if (Build.VERSION.SDK_INT >= 29) {
      startForeground(1, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK)
    } else {
      startForeground(1, notification)
    }
    return START_NOT_STICKY
  }

  companion object {
    private const val CHANNEL = "playback"

    /** On the main thread. */
    fun update(context: Context, playing: Boolean) {
      val intent = Intent(context, PlaybackService::class.java)
      try {
        if (playing) context.startForegroundService(intent) else context.stopService(intent)
      } catch (e: IllegalStateException) {
        // Android forbids starting it from the background; playback goes on as long as Android lets it.
        Log.w("ironav", "no foreground service: ${e.message}")
      }
    }
  }
}
