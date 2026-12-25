package expo.modules.ironav

import android.content.Context
import android.media.MediaCodecInfo.CodecProfileLevel as Profile
import android.media.MediaCodecList
import android.net.Uri
import android.os.Build
import android.util.Log
import android.view.Surface
import androidx.annotation.Keep

/** The entry points of crates/ironav-mobile (src/android.rs). An engine is a `Long`, 0 when there is none. */
internal object Native {
  @Volatile private var context: Context? = null

  init {
    System.loadLibrary("ironav_mobile")
  }

  fun create(c: Context): Long {
    context = c.applicationContext
    return nCreate(c.applicationContext)
  }

  /** Called from Rust, on any thread. A new descriptor each time, or -1. */
  @Keep // nothing in Kotlin calls it
  @JvmStatic
  fun openContent(uri: String): Int = try {
    context?.contentResolver?.openFileDescriptor(Uri.parse(uri), "r")?.detachFd() ?: -1
  } catch (e: Exception) {
    Log.w("ironav", "cannot open the file: ${e.javaClass.simpleName}")
    -1
  }

  /** Called from Rust, on any thread. The decoder for this kind of video, those in hardware first, or null. */
  @Keep
  @JvmStatic
  fun chooseDecoder(mime: String, width: Int, height: Int, bits: Int): String? =
    MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
      .filter { codec ->
        if (codec.isEncoder || codec.supportedTypes.none { it.equals(mime, true) }) return@filter false
        val can = codec.getCapabilitiesForType(mime)
        (bits <= 8 || can.profileLevels.any { it.profile in (TEN_BIT[mime] ?: emptySet()) }) &&
          can.videoCapabilities?.isSizeSupported(width, height) == true
      }
      .minByOrNull { if (Build.VERSION.SDK_INT >= 29 && it.isSoftwareOnly) 1 else 0 }?.name

  /** The profiles that say a decoder can do 10 bits. */
  private val TEN_BIT = mapOf(
    "video/avc" to setOf(Profile.AVCProfileHigh10),
    "video/hevc" to setOf(Profile.HEVCProfileMain10, Profile.HEVCProfileMain10HDR10, Profile.HEVCProfileMain10HDR10Plus),
    "video/x-vnd.on2.vp9" to setOf(Profile.VP9Profile2, Profile.VP9Profile2HDR, Profile.VP9Profile2HDR10Plus),
    "video/av01" to setOf(Profile.AV1ProfileMain10, Profile.AV1ProfileMain10HDR10, Profile.AV1ProfileMain10HDR10Plus),
  )

  @JvmStatic private external fun nCreate(context: Context): Long
  @JvmStatic external fun nAttach(engine: Long, surface: Surface, width: Int, height: Int)
  @JvmStatic external fun nResize(engine: Long, width: Int, height: Int)

  /** Returns once nothing uses the surface any more. */
  @JvmStatic external fun nDetach(engine: Long)

  /** These wait for their result: never call them on the main thread. */
  @JvmStatic external fun nClose(engine: Long)
  @JvmStatic external fun nOpen(engine: Long, path: String, options: String): String
  @JvmStatic external fun nCommand(engine: Long, request: String): String
  @JvmStatic external fun nStatus(engine: Long): String
}
