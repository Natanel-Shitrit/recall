import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

val localProps = Properties().apply {
    val f = rootProject.file("local.properties")
    if (f.exists()) f.inputStream().use { load(it) }
}

// Release signing is optional, so a fresh clone builds without any setup. To sign with your own
// key, add signing.storeFile, signing.storePassword, signing.keyAlias and signing.keyPassword to
// local.properties (git-ignored). Without them every build is signed with the Android debug key.
val releaseStoreFile = localProps.getProperty("signing.storeFile")?.let { rootProject.file(it) }
val hasReleaseSigning = releaseStoreFile?.exists() == true
val includeX86 = providers.gradleProperty("includeX86_64").orNull.toBoolean()

android {
    namespace = "com.recall"
    compileSdk = 37

    defaultConfig {
        applicationId = "com.recall"
        minSdk = 31
        targetSdk = 36
        versionCode = 4
        versionName = "2.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            // Pixel & GrapheneOS hardware is arm64-v8a; pass -PincludeX86_64=true for x86_64 emulators.
            abiFilters += if (includeX86) listOf("arm64-v8a", "x86_64") else listOf("arm64-v8a")
        }
    }

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                storeFile = releaseStoreFile
                storePassword = localProps.getProperty("signing.storePassword")
                keyAlias = localProps.getProperty("signing.keyAlias")
                keyPassword = localProps.getProperty("signing.keyPassword")
            }
        }
    }

    // One key for every build type, so a debug build installs over a release build and back.
    val appSigning = signingConfigs.getByName(if (hasReleaseSigning) "release" else "debug")

    buildTypes {
        debug {
            signingConfig = appSigning
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = appSigning
        }
        // Non-debuggable, non-R8 local iteration build: full ART/Compose speed on-device,
        // same signing key as release, and ~15–25 s incremental builds instead of 3 min of R8.
        create("fastRelease") {
            initWith(getByName("release"))
            isDebuggable = false
            isMinifyEnabled = false
            isShrinkResources = false
            signingConfig = appSigning
            matchingFallbacks += listOf("release")
        }
    }

    packaging {
        jniLibs {
            // Required so LiteRT's Google Tensor NPU dispatch library (libLiteRtDispatch_GoogleTensor.so)
            // is extracted into applicationInfo.nativeLibraryDir on Pixel 10+ (Tensor G5+).
            useLegacyPackaging = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
        unitTests.isIncludeAndroidResources = true
    }
}

// Skip Lint Vital on fastRelease local iteration builds (full lint still runs on release & CI).
tasks.configureEach {
    if (name.contains("FastRelease") && name.contains("Lint", ignoreCase = true)) {
        enabled = false
    }
}

kotlin {
    jvmToolchain(21)
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.work.runtime.ktx)
    implementation(libs.kotlinx.coroutines.android)

    // On-device AI runtimes (100% offline, zero Play Services, GrapheneOS MTE-verified)
    implementation(libs.llamatik.core)
    implementation(libs.sherpa.onnx) {
        artifact { type = "aar" }
    }
    implementation(libs.litertlm.android)
    implementation(libs.litert.npu.google.tensor)

    testImplementation(libs.junit)
    testImplementation(libs.org.json)
    testImplementation(libs.robolectric)
    testImplementation(platform(libs.androidx.compose.bom))
    testImplementation(libs.androidx.compose.ui.test.junit4)
    debugImplementation(libs.androidx.compose.ui.test.manifest)

    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.ext.junit)
}
