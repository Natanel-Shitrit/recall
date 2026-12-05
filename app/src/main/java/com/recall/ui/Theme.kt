package com.recall.ui

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.SideEffect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.core.view.WindowCompat

private val RecallLightColorScheme = lightColorScheme(
    primary = Color(0xFF356664),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFCBE4E1),
    onPrimaryContainer = Color(0xFF103230),
    secondary = Color(0xFF4D6260),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFD3E6E3),
    onSecondaryContainer = Color(0xFF172B2A),
    tertiary = Color(0xFF4B6079),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFD4E3F6),
    onTertiaryContainer = Color(0xFF12273D),
    background = Color(0xFFF7F9F9),
    onBackground = Color(0xFF181C1C),
    surface = Color(0xFFF7F9F9),
    onSurface = Color(0xFF181C1C),
    surfaceVariant = Color(0xFFDDE4E3),
    onSurfaceVariant = Color(0xFF434C4B),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFF1F4F4),
    surfaceContainer = Color(0xFFEBEEEE),
    surfaceContainerHigh = Color(0xFFE5E9E9),
    surfaceContainerHighest = Color(0xFFDFE4E3),
    outline = Color(0xFF737D7C),
    outlineVariant = Color(0xFFC2CBCB),
    inverseSurface = Color(0xFF2D3131),
    inverseOnSurface = Color(0xFFEFF1F1),
    inversePrimary = Color(0xFF9BC7C3),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
)

private val RecallDarkColorScheme = darkColorScheme(
    primary = Color(0xFF9BC7C3),
    onPrimary = Color(0xFF0D3432),
    primaryContainer = Color(0xFF234B49),
    onPrimaryContainer = Color(0xFFCBE4E1),
    secondary = Color(0xFFB5C9C7),
    onSecondary = Color(0xFF213433),
    secondaryContainer = Color(0xFF364B49),
    onSecondaryContainer = Color(0xFFD3E6E3),
    tertiary = Color(0xFFB4C8E2),
    onTertiary = Color(0xFF1E3249),
    tertiaryContainer = Color(0xFF344861),
    onTertiaryContainer = Color(0xFFD4E3F6),
    background = Color(0xFF111414),
    onBackground = Color(0xFFE1E3E3),
    surface = Color(0xFF111414),
    onSurface = Color(0xFFE1E3E3),
    surfaceVariant = Color(0xFF414848),
    onSurfaceVariant = Color(0xFFC1C8C7),
    surfaceContainerLowest = Color(0xFF0C0F0F),
    surfaceContainerLow = Color(0xFF191C1C),
    surfaceContainer = Color(0xFF1D2020),
    surfaceContainerHigh = Color(0xFF272B2B),
    surfaceContainerHighest = Color(0xFF323636),
    outline = Color(0xFF8B9392),
    outlineVariant = Color(0xFF414848),
    inverseSurface = Color(0xFFE1E3E3),
    inverseOnSurface = Color(0xFF2D3131),
    inversePrimary = Color(0xFF356664),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6),
)

private val BaseTypography = Typography()
private val RecallTypography = BaseTypography.copy(
    headlineLarge = BaseTypography.headlineLarge.copy(fontWeight = FontWeight.SemiBold),
    headlineMedium = BaseTypography.headlineMedium.copy(fontWeight = FontWeight.SemiBold),
    titleLarge = BaseTypography.titleLarge.copy(fontWeight = FontWeight.SemiBold),
    titleMedium = BaseTypography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
    labelLarge = BaseTypography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
)

@Composable
fun RecallTheme(
    useDynamicColor: Boolean,
    content: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val darkTheme = isSystemInDarkTheme()

    val colorScheme = when {
        useDynamicColor && darkTheme -> dynamicDarkColorScheme(context)
        useDynamicColor -> dynamicLightColorScheme(context)
        darkTheme -> RecallDarkColorScheme
        else -> RecallLightColorScheme
    }

    val view = LocalView.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = view.context.findActivity()?.window ?: return@SideEffect
            val insets = WindowCompat.getInsetsController(window, view)
            insets.isAppearanceLightStatusBars = !darkTheme
            insets.isAppearanceLightNavigationBars = !darkTheme
        }
    }

    MaterialTheme(
        colorScheme = colorScheme,
        typography = RecallTypography,
        content = content,
    )
}

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}
