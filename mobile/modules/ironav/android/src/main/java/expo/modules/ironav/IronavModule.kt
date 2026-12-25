package expo.modules.ironav

import android.app.PictureInPictureParams
import android.content.ContentUris
import android.content.Intent
import android.net.Uri
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.util.Rational
import expo.modules.kotlin.Promise
import expo.modules.kotlin.exception.Exceptions
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class IronavModule : Module() {
  private val context get() = appContext.reactContext ?: throw Exceptions.ReactContextLost()

  override fun definition() = ModuleDefinition {
    Name("IronAV")
    Events("status", "action")

    OnCreate {
      Playback.start(context)
      Playback.listen({ sendEvent("status", mapOf("json" to it)) }, { sendEvent("action", mapOf("name" to it)) })
    }
    OnDestroy { Playback.listen(null, null) }

    AsyncFunction("open") { uri: String, title: String, options: String, promise: Promise ->
      Playback.open(path(uri), title, options) { promise.resolve(it) }
    }
    AsyncFunction("close") { promise: Promise -> Playback.close { promise.resolve(null) } }
    AsyncFunction("command") { request: String, promise: Promise -> Playback.command(request) { promise.resolve(it) } }

    /** Lets the app open a picked file again after a restart. Not every provider allows it. */
    Function("keepAccess") { uri: String ->
      try {
        context.contentResolver.takePersistableUriPermission(Uri.parse(uri), Intent.FLAG_GRANT_READ_URI_PERMISSION)
        true
      } catch (e: SecurityException) {
        false
      }
    }

    Function("displayName") { uri: String ->
      try {
        context.contentResolver.query(Uri.parse(uri), arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { if (it.moveToFirst()) it.getString(0) else null }
      } catch (e: Exception) {
        null // the other app decides what it answers and how it fails
      }
    }

    AsyncFunction("library") { library() }

    Function("pictureInPicture") {
      val video = Playback.status?.optJSONObject("video")
      var w = video?.optInt("width", 16) ?: 16
      var h = video?.optInt("height", 9) ?: 9
      if ((video?.optInt("rotation") ?: 0) % 180 != 0) w = h.also { h = w }
      // Android refuses shapes longer than 2.39 to 1.
      val shape = (w.toFloat() / h.coerceAtLeast(1)).coerceIn(0.42f, 2.39f)
      val params = PictureInPictureParams.Builder().setAspectRatio(Rational((shape * 1000).toInt(), 1000)).build()
      appContext.currentActivity?.enterPictureInPictureMode(params) ?: false
    }

    View(PlayerView::class) {
      Events("onTap", "onDoubleTap")
    }
  }

  private fun path(uri: String) = if (uri.startsWith("file://")) Uri.parse(uri).path ?: uri else uri

  /** What Android's media index knows, newest first. Empty without permission. */
  private fun library(): List<Map<String, Any?>> {
    val found = mutableListOf<Map<String, Any?>>()
    for ((kind, table) in listOf("video" to MediaStore.Video.Media.EXTERNAL_CONTENT_URI, "audio" to MediaStore.Audio.Media.EXTERNAL_CONTENT_URI)) {
      val columns = arrayOf(
        MediaStore.MediaColumns._ID, MediaStore.MediaColumns.DISPLAY_NAME, MediaStore.MediaColumns.DURATION,
        MediaStore.MediaColumns.SIZE, MediaStore.MediaColumns.DATE_ADDED,
      )
      try {
        context.contentResolver.query(table, columns, null, null, "${MediaStore.MediaColumns.DATE_ADDED} DESC")?.use { c ->
          while (c.moveToNext()) {
            found += mapOf(
              "uri" to ContentUris.withAppendedId(table, c.getLong(0)).toString(),
              "name" to (c.getString(1) ?: ""),
              "duration" to c.getLong(2) / 1000.0,
              "size" to c.getLong(3).toDouble(),
              "added" to c.getLong(4).toDouble(),
              "kind" to kind,
            )
          }
        }
      } catch (e: SecurityException) {
        // the user allowed only the other kind
      }
    }
    return found.sortedByDescending { it["added"] as Double }
  }
}
