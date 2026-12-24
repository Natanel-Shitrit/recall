package com.recall.ai

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.provider.Settings
import androidx.core.content.ContextCompat
import com.recall.data.AppSettings

/**
 * Snapshot of Recall's current OS-level network availability, computed strictly from local Android
 * system APIs with zero outbound network traffic.
 */
data class NetworkStatus(
    val hasNetworkAccess: Boolean,
    val isWifi: Boolean,
    val isUnmetered: Boolean,
)

/**
 * Privacy guard for Recall's offline-by-default model downloads.
 *
 * Android and GrapheneOS do not permit apps to programmatically grant or revoke their own Network
 * permission, so Recall provides 1-tap navigation to App Info (`ACTION_APPLICATION_DETAILS_SETTINGS`)
 * and clearly reflects live offline/online state.
 */
object NetworkGuard {

    fun readStatus(context: Context): NetworkStatus {
        val permGranted = ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.INTERNET,
        ) == PackageManager.PERMISSION_GRANTED
        if (!permGranted) {
            return NetworkStatus(hasNetworkAccess = false, isWifi = false, isUnmetered = false)
        }

        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            ?: return NetworkStatus(hasNetworkAccess = false, isWifi = false, isUnmetered = false)
        val caps = runCatching { cm.getNetworkCapabilities(cm.activeNetwork) }.getOrNull()
            ?: return NetworkStatus(hasNetworkAccess = false, isWifi = false, isUnmetered = false)

        val hasInternet = caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
        val isWifi = caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
            caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)
        val isUnmetered = caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) || isWifi

        return NetworkStatus(
            hasNetworkAccess = hasInternet,
            isWifi = isWifi,
            isUnmetered = isUnmetered,
        )
    }

    /** Opens Recall's Android App Info screen (Permissions -> Network on GrapheneOS). */
    fun openAppNetworkSettings(context: Context): Boolean {
        val intent = Intent(
            Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
            Uri.fromParts("package", context.packageName, null),
        ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return runCatching {
            context.startActivity(intent)
            true
        }.getOrDefault(false)
    }

    /**
     * Pure-Kotlin rule for when to show the calm amber reminder suggesting the user turn off
     * Recall's OS Network permission after finishing model downloads.
     */
    fun shouldRemindToDisableNetwork(
        status: NetworkStatus,
        settings: AppSettings,
        isDownloading: Boolean,
    ): Boolean = status.hasNetworkAccess && !isDownloading && settings.hasAnyAiModel
}
