//! Native experimental Frame Warp (NVIDIA Reflex 2 `nvngx_latewarp.dll` +
//! universal D3D12 compute depth-aware reprojection + asynchronous reprojection).
//!
//! **Disabled by default** (`LARP_FRAME_WARP=off` / `frame_warp = off`). When
//! off, every hook reduces to a single relaxed atomic load: 0 bytes VRAM and
//! 0 us GPU overhead.
//!
//! # Backends
//!
//! 1. **NVIDIA Reflex 2 (`Mode::Nvidia`, or `Mode::Auto` when `nvngx_latewarp.dll`
//!    is present on an RTX GPU):** calls NGX Feature ID 15 directly through
//!    VODKA's existing `_nvngx.dll` loader (`crate::dlss`), passing the
//!    HUDless scene color, reversed-Z depth, UAV output, and a 128-byte
//!    persistently mapped `Latewarp.MatrixBuffer` (`[M, inv(M)]`) updated at
//!    the latest possible microsecond before GPU submission.
//! 2. **Native D3D12 Compute (`Mode::Native`, or `Mode::Auto` fallback on AMD,
//!    Intel, or NVIDIA without `nvngx_latewarp.dll`):** zero external DLLs.
//!    Runs an 8x8 `cs_5_1` depth-aware reprojection pass (`cs_warp_gather` for
//!    small/rotation warps, or 2-pass `cs_scatter_depth` + `cs_resolve_scatter`
//!    for large/parallax warps) with:
//!    - First-person near-depth weapon/hands masking (`LARP_FRAME_WARP_NEAR_MASK_M`)
//!    - 2-tier disocclusion hole fill: Tier-1 reprojection from the prior
//!      frame's HUDless color history, Tier-2 smooth edge stretch + blue-noise
//!      feathering (no harsh black border, cleaner edges than raw unwarped smear).
//! 3. **Asynchronous Reprojection (`Mode::AsyncReprojection`):** runs Native
//!    Compute on every native title frame plus an opportunistic non-blocking
//!    reprojection cadence on the same swap chain (`try_lock` on presenter)
//!    between native frames whenever the camera is actively turning and frame
//!    generation is off — giving smooth 60-120 Hz camera response from 30-60
//!    native FPS without a second window (safe with RTSS / OBS).
//!
//! # Native HUD separation & Frame Generation compatibility
//!
//! The title delivers the 3D scene (`shown`) and the UI/HUD overlay planes
//! (`over`) separately. Frame Warp runs strictly on the HUDless 3D scene before
//! `crate::planes::record` and `crate::overlay::record` composite the HUD/UI
//! unwarped on top. When DLSS FG / MFG-Unlocker is active, warp angles are
//! gently clamped (default 2.5 deg) and the same warped HUDless scene is handed
//! to Streamline's `HUDLessColor` tag and the backbuffer copy so HUD extraction
//! remains exact.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::dlssfg::View;
use crate::host::Host;

/// NGX feature ID for NVIDIA Reflex 2 Frame Warp (`NVSDK_NGX_Feature_Reserved15`).
const NGX_FEATURE_LATEWARP: i32 = 15;

/// Selection mode (`LARP_FRAME_WARP` / `settings.ini` `frame_warp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Disabled (default): zero overhead.
    Off = 0,
    /// Prefer NVIDIA Reflex 2 (`nvngx_latewarp.dll`) when present on RTX,
    /// otherwise fall back seamlessly to Native D3D12 Compute.
    Auto = 1,
    /// Require NVIDIA Reflex 2 (`nvngx_latewarp.dll`, NGX feature 15).
    Nvidia = 2,
    /// Universal Native D3D12 Compute depth-aware Frame Warp (all GPUs).
    Native = 3,
    /// Universal Native D3D12 Compute + Asynchronous Reprojection presenter
    /// for extra camera refreshes between 30-60 FPS native frames (all GPUs).
    AsyncReprojection = 4,
}

impl Mode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Auto,
            2 => Self::Nvidia,
            3 => Self::Native,
            4 => Self::AsyncReprojection,
            _ => Self::Off,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" => Some(Self::Off),
            "1" | "on" | "true" | "auto" => Some(Self::Auto),
            "nvidia" | "reflex2" | "latewarp" | "ngx" => Some(Self::Nvidia),
            "native" | "compute" | "d3d12" => Some(Self::Native),
            "async" | "reprojection" | "xpar" => Some(Self::AsyncReprojection),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Auto => "Auto (Reflex 2 / Native)",
            Self::Nvidia => "NVIDIA Reflex 2",
            Self::Native => "Native Compute",
            Self::AsyncReprojection => "Async Reprojection",
        }
    }
}

/// Active mode (`Off` by default unless `LARP_FRAME_WARP` overrides at launch).
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static ENV_INIT: OnceLock<()> = OnceLock::new();

/// Tunables (initialized once from `LARP_FRAME_WARP_*`, live-updatable).
static THIRD_PERSON_ORBIT: AtomicBool = AtomicBool::new(false);
static WITH_FG: AtomicBool = AtomicBool::new(true);
static DEBUG_VIS: AtomicBool = AtomicBool::new(false);
static MAX_DEG_BITS: AtomicU32 = AtomicU32::new(10.0f32.to_bits());
static INPUT_DELAY_MS_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
static NEAR_MASK_M_BITS: AtomicU32 = AtomicU32::new(0.65f32.to_bits());
static ASYNC_HZ: AtomicU32 = AtomicU32::new(120);

/// State pushed from `larp-hle` (lock-free atomics).
static BLOCK_LOCKED: AtomicBool = AtomicBool::new(false);
static MENU_LOCKED: AtomicBool = AtomicBool::new(false);
static FIRST_PERSON: AtomicBool = AtomicBool::new(false);

#[inline]
fn look_locked() -> bool {
    BLOCK_LOCKED.load(Ordering::Acquire) || MENU_LOCKED.load(Ordering::Acquire)
}

/// Telemetry counters.
static ACTIVE_BACKEND: AtomicU8 = AtomicU8::new(0); // 0=idle, 1=nvidia-ngx, 2=native-gather, 3=native-scatter
static LAST_GPU_US: AtomicU32 = AtomicU32::new(0);
static LAST_SAVED_MS_X10: AtomicU32 = AtomicU32::new(0);
static LAST_WARP_DEG_X100: AtomicU32 = AtomicU32::new(0);
static WARPED_FRAMES: AtomicU64 = AtomicU64::new(0);
static ASYNC_EXTRA_FRAMES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Initializes mode and tunables from `LARP_FRAME_WARP*` environment variables once.
pub fn init_from_env() {
    ENV_INIT.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_FRAME_WARP")
            && let Some(m) = Mode::parse(&v)
        {
            MODE.store(m as u8, Ordering::Release);
            if m != Mode::Off {
                tracing::info!(mode = m.label(), "frame warp: enabled via LARP_FRAME_WARP (experimental)");
            }
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_3P_ORBIT") {
            let on = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes");
            THIRD_PERSON_ORBIT.store(on, Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_WITH_FG") {
            let off = matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no");
            WITH_FG.store(!off, Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_DEBUG") {
            let on = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes");
            DEBUG_VIS.store(on, Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_MAX_DEG")
            && let Ok(deg) = v.trim().parse::<f32>()
            && deg.is_finite()
        {
            MAX_DEG_BITS.store(deg.clamp(0.5, 35.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_INPUT_DELAY_MS")
            && let Ok(ms) = v.trim().parse::<f32>()
            && ms.is_finite()
        {
            INPUT_DELAY_MS_BITS.store(ms.clamp(0.0, 50.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_NEAR_MASK_M")
            && let Ok(m) = v.trim().parse::<f32>()
            && m.is_finite()
        {
            NEAR_MASK_M_BITS.store(m.clamp(0.0, 5.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_ASYNC_HZ")
            && let Ok(hz) = v.trim().parse::<u32>()
        {
            ASYNC_HZ.store(hz.clamp(30, 360), Ordering::Relaxed);
        }
    });
}

/// Sets the Frame Warp mode live (from settings.ini or F10 menu).
pub fn set_mode(mode: Mode) {
    init_from_env();
    let prev = MODE.swap(mode as u8, Ordering::AcqRel);
    if prev != mode as u8 {
        tracing::info!(mode = mode.label(), "frame warp: mode changed");
        if mode == Mode::Off {
            ACTIVE_BACKEND.store(0, Ordering::Relaxed);
        } else if mode == Mode::AsyncReprojection {
            ensure_async_thread();
        }
    }
}

/// Current Frame Warp mode.
#[inline]
pub fn mode() -> Mode {
    init_from_env();
    Mode::from_u8(MODE.load(Ordering::Relaxed))
}

/// Fast-path check: true when any Frame Warp / Async Reprojection mode is enabled.
#[inline]
pub fn active() -> bool {
    MODE.load(Ordering::Relaxed) != Mode::Off as u8
}

/// Whether `dlssfg::dispatched` should capture depth + camera inputs for Frame Warp.
#[inline]
pub(crate) fn wants_inputs() -> bool {
    active()
}

/// Whether Frame Warp should also warp the HUDless frame when DLSS FG / MFG is on.
#[inline]
pub(crate) fn with_fg_active() -> bool {
    active() && WITH_FG.load(Ordering::Relaxed)
}

pub fn set_third_person_orbit(on: bool) {
    THIRD_PERSON_ORBIT.store(on, Ordering::Relaxed);
}

pub fn set_with_fg(on: bool) {
    WITH_FG.store(on, Ordering::Relaxed);
}

pub fn set_debug(on: bool) {
    DEBUG_VIS.store(on, Ordering::Relaxed);
}

pub fn set_max_deg(deg: f32) {
    if deg.is_finite() {
        MAX_DEG_BITS.store(deg.clamp(0.5, 35.0).to_bits(), Ordering::Relaxed);
    }
}

pub fn set_input_delay_ms(ms: f32) {
    if ms.is_finite() {
        INPUT_DELAY_MS_BITS.store(ms.clamp(0.0, 50.0).to_bits(), Ordering::Relaxed);
    }
}

pub fn set_near_mask_m(meters: f32) {
    if meters.is_finite() {
        NEAR_MASK_M_BITS.store(meters.clamp(0.0, 5.0).to_bits(), Ordering::Relaxed);
    }
}

pub fn set_async_hz(hz: u32) {
    ASYNC_HZ.store(hz.clamp(30, 360), Ordering::Relaxed);
}

/// Snapshot of live Frame Warp metrics for the expanded performance overlay.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OverlayStats {
    pub(crate) mode: Mode,
    /// `0` = armed/idle, `1` = NVIDIA Reflex 2 (NGX), `2` = Native gather, `3` = Native scatter.
    pub(crate) backend: u8,
    pub(crate) missing_dll: bool,
    pub(crate) gpu_us: u64,
    pub(crate) saved_ms: f32,
    pub(crate) warp_deg: f32,
    pub(crate) warped_frames: u64,
    pub(crate) async_extra_frames: u64,
}

/// Lock-free live snapshot for the expanded overlay (`None` when Frame Warp is Off).
#[inline]
pub(crate) fn overlay_stats() -> Option<OverlayStats> {
    if !active() {
        return None;
    }
    let m = mode();
    if m == Mode::Off {
        return None;
    }
    let backend = ACTIVE_BACKEND.load(Ordering::Relaxed);
    let missing_dll = m == Mode::Nvidia && backend == 0 && latewarp_dll_path().is_none();
    Some(OverlayStats {
        mode: m,
        backend,
        missing_dll,
        gpu_us: u64::from(LAST_GPU_US.load(Ordering::Relaxed)),
        saved_ms: LAST_SAVED_MS_X10.load(Ordering::Relaxed) as f32 / 10.0,
        warp_deg: LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0,
        warped_frames: WARPED_FRAMES.load(Ordering::Relaxed),
        async_extra_frames: ASYNC_EXTRA_FRAMES.load(Ordering::Relaxed),
    })
}

/// Live status string for the in-game F10 menu.
pub fn status() -> String {
    let m = mode();
    if m == Mode::Off {
        return String::new();
    }
    let backend = match ACTIVE_BACKEND.load(Ordering::Relaxed) {
        1 => "NVIDIA Reflex 2 (NGX)",
        2 => "Native Compute (gather)",
        3 => "Native Compute (scatter)",
        _ => {
            if m == Mode::Nvidia && latewarp_dll_path().is_none() {
                "nvngx_latewarp.dll not found (place in dlss/ or streamline/)"
            } else {
                "armed (waiting for 3D camera)"
            }
        }
    };
    let gpu_us = LAST_GPU_US.load(Ordering::Relaxed);
    let saved = LAST_SAVED_MS_X10.load(Ordering::Relaxed) as f32 / 10.0;
    let deg = LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0;
    let extra = ASYNC_EXTRA_FRAMES.load(Ordering::Relaxed);
    if m == Mode::AsyncReprojection && extra > 0 {
        format!("{backend} | {gpu_us} us GPU | -{saved:.1} ms | {deg:.2} deg | +{extra} async")
    } else if gpu_us > 0 {
        format!("{backend} | {gpu_us} us GPU | -{saved:.1} ms | {deg:.2} deg")
    } else {
        backend.to_owned()
    }
}

// ============================================================================
// 1. Live Mouse + Controller Input & Camera Pose Tracker
// ============================================================================

/// Fixed-point radian scale for lock-free atomic accumulation (1e-6 rad = 0.000057 deg).
const RAD_SCALE: f64 = 1_000_000.0;

/// Monotonic cumulative input turn in fixed-point micro-radians:
/// `yaw_right > 0` turns camera right (clockwise in RAGE), `pitch_up > 0` looks up.
static CUM_YAW_URAD: AtomicI64 = AtomicI64::new(0);
static CUM_PITCH_URAD: AtomicI64 = AtomicI64::new(0);
static LAST_INPUT_NS: AtomicU64 = AtomicU64::new(0);
static LAST_LOOK_PULL_NS: AtomicU64 = AtomicU64::new(0);

/// Latest mouse sensitivity * zoom scale pushed from `mouselook::look_returned`,
/// stored as `f32::to_bits` so the raw-input thread can convert counts to radians
/// instantaneously with zero locks.
static LIVE_SENS_X_BITS: AtomicU32 = AtomicU32::new(0.0015f32.to_bits());
static LIVE_SENS_Y_BITS: AtomicU32 = AtomicU32::new(0.0015f32.to_bits());
static LIVE_INVERT_Y: AtomicBool = AtomicBool::new(false);

static EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn now_ns() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Called from `larp-hle::mouselook` whenever raw mouse sensitivity, zoom scale,
/// or Y-inversion changes (or on `look_returned`).
#[inline]
pub fn update_mouse_scale(sens_x_rad_per_count: f32, sens_y_rad_per_count: f32, invert_y: bool) {
    if sens_x_rad_per_count.is_finite() && sens_x_rad_per_count > 0.0 {
        LIVE_SENS_X_BITS.store(sens_x_rad_per_count.to_bits(), Ordering::Relaxed);
    }
    if sens_y_rad_per_count.is_finite() && sens_y_rad_per_count > 0.0 {
        LIVE_SENS_Y_BITS.store(sens_y_rad_per_count.to_bits(), Ordering::Relaxed);
    }
    LIVE_INVERT_Y.store(invert_y, Ordering::Relaxed);
}

/// Called from `larp-hle::mouselook`'s dedicated raw-input thread on every `WM_INPUT`
/// mouse motion event while the mouse is captured and look is unlocked.
/// `dx > 0` = mouse moved right; `dy < 0` = mouse moved up.
#[inline]
pub fn record_mouse_counts(dx: i32, dy: i32) {
    if !active() || (dx == 0 && dy == 0) || look_locked() {
        return;
    }
    let sx = f32::from_bits(LIVE_SENS_X_BITS.load(Ordering::Relaxed)) as f64;
    let sy = f32::from_bits(LIVE_SENS_Y_BITS.load(Ordering::Relaxed)) as f64;
    let inv_y = LIVE_INVERT_Y.load(Ordering::Relaxed);
    let yaw_right = (dx as f64) * sx;
    let pitch_up = if inv_y { (dy as f64) * sy } else { -(dy as f64) * sy };
    push_pose_delta(yaw_right, pitch_up, false);
}

/// Records an already-scaled camera rotation delta `(yaw_right_rad, pitch_up_rad)`.
#[inline]
fn push_pose_delta(yaw_right_rad: f64, pitch_up_rad: f64, from_stick: bool) {
    let dy = (yaw_right_rad * RAD_SCALE).round() as i64;
    let dp = (pitch_up_rad * RAD_SCALE).round() as i64;
    if dy == 0 && dp == 0 {
        return;
    }
    let ny = CUM_YAW_URAD.fetch_add(dy, Ordering::AcqRel) + dy;
    let np = CUM_PITCH_URAD.fetch_add(dp, Ordering::AcqRel) + dp;
    let ts = now_ns();
    LAST_INPUT_NS.store(ts, Ordering::Release);
    if let Ok(mut tracker) = POSE.try_lock() {
        tracker.push_sample(ts, ny as f64 / RAD_SCALE, np as f64 / RAD_SCALE, from_stick);
    }
}

/// Called from `larp-hle::mouselook::look_returned` right when the title's camera
/// simulation consumes look input for the frame being built.
#[inline]
pub fn mark_input_consumed() {
    if !active() {
        return;
    }
    let ts = now_ns();
    LAST_LOOK_PULL_NS.store(ts, Ordering::Release);
    let yaw = CUM_YAW_URAD.load(Ordering::Acquire) as f64 / RAD_SCALE;
    let pitch = CUM_PITCH_URAD.load(Ordering::Acquire) as f64 / RAD_SCALE;
    if let Ok(mut tracker) = POSE.try_lock() {
        tracker.mark_consumed(ts, yaw, pitch);
    }
}

/// Called from `larp-hle::mouselook` when `LookInputBlock` locks or unlocks
/// camera rotation (cutscenes, minigames, menus). Does NOT depend on mouse
/// capture so controller play remains unlocked.
#[inline]
pub fn set_look_locked(locked: bool) {
    BLOCK_LOCKED.store(locked, Ordering::Release);
}

/// Called from `larp-hle::modules::gameinput` when the F10 settings menu or
/// startup pipeline hold intercepts input.
#[inline]
pub fn set_menu_locked(locked: bool) {
    MENU_LOCKED.store(locked, Ordering::Release);
}

/// Called from `larp-hle::firstperson` when switching between 1st-person and 3rd-person.
#[inline]
pub fn set_first_person(on: bool) {
    FIRST_PERSON.store(on, Ordering::Release);
}

/// Called from `larp-gpu::reflex::frame_built` when a simulation tick finishes
/// building a frame (ties the input snapshot to the Reflex frame counter).
pub(crate) fn on_sim_frame_built(frame_id: u64) {
    if !active() {
        return;
    }
    let ts = now_ns();
    let yaw = CUM_YAW_URAD.load(Ordering::Acquire) as f64 / RAD_SCALE;
    let pitch = CUM_PITCH_URAD.load(Ordering::Acquire) as f64 / RAD_SCALE;
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    tracker.record_sim_frame(frame_id, ts, yaw, pitch);
}

/// Called from `larp-hle::modules::gameinput` whenever a real controller state
/// is polled (`rx`, `ry` in `-1.0..=1.0`, up positive).
pub fn record_stick(rx: f32, ry: f32) {
    if !active() || look_locked() {
        return;
    }
    let ts = now_ns();
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    tracker.integrate_stick(ts, rx, ry);
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PoseSample {
    ts_ns: u64,
    yaw: f64,
    pitch: f64,
}

#[derive(Clone, Copy, Debug)]
struct SimSnapshot {
    frame_id: u64,
    ts_ns: u64,
    yaw: f64,
    pitch: f64,
}

/// Tracks cumulative mouse & controller rotation, calibrates controller gain
/// online against observed title cameras, and estimates 3rd-person orbit radius.
struct PoseTracker {
    /// Timestamped ring buffer of live pose samples for `input_delay_ms` lookup.
    history: VecDeque<PoseSample>,
    /// Last consumed look-pull pose (fallback when Reflex frame_id is 0).
    last_consumed: PoseSample,
    /// Pending simulation frame snapshots keyed by Reflex frame ID.
    sim_frames: VecDeque<SimSnapshot>,
    /// Controller right-stick state and online-calibrated angular speed (rad/s).
    stick_last_ts_ns: u64,
    stick_rx: f32,
    stick_ry: f32,
    stick_gain_yaw: f64,
    stick_gain_pitch: f64,
    stick_integ_yaw: f64,
    stick_integ_pitch: f64,
    mouse_moved_in_frame: bool,
    /// Previous real rendered camera for online stick calibration & 3P orbit radius.
    prev_view: Option<View>,
    prev_view_ts_ns: u64,
    /// EMA-smoothed 3rd-person orbit radius in meters (default 2.8 m).
    orbit_radius_m: f64,
}

impl PoseTracker {
    fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(128),
            last_consumed: PoseSample { ts_ns: 0, yaw: 0.0, pitch: 0.0 },
            sim_frames: VecDeque::with_capacity(16),
            stick_last_ts_ns: 0,
            stick_rx: 0.0,
            stick_ry: 0.0,
            stick_gain_yaw: 2.2,
            stick_gain_pitch: 1.5,
            stick_integ_yaw: 0.0,
            stick_integ_pitch: 0.0,
            mouse_moved_in_frame: false,
            prev_view: None,
            prev_view_ts_ns: 0,
            orbit_radius_m: 2.8,
        }
    }

    fn push_sample(&mut self, ts_ns: u64, yaw: f64, pitch: f64, from_stick: bool) {
        if !from_stick {
            self.mouse_moved_in_frame = true;
        }
        if self.history.len() >= 128 {
            self.history.pop_front();
        }
        self.history.push_back(PoseSample { ts_ns, yaw, pitch });
    }

    fn mark_consumed(&mut self, ts_ns: u64, yaw: f64, pitch: f64) {
        self.last_consumed = PoseSample { ts_ns, yaw, pitch };
    }

    fn record_sim_frame(&mut self, frame_id: u64, ts_ns: u64, yaw: f64, pitch: f64) {
        if self.sim_frames.len() >= 16 {
            self.sim_frames.pop_front();
        }
        self.sim_frames.push_back(SimSnapshot { frame_id, ts_ns, yaw, pitch });
    }

    /// Integrates analog right-stick deflection with standard radial deadzone +
    /// mild response curve into the cumulative pose.
    fn integrate_stick(&mut self, ts_ns: u64, rx: f32, ry: f32) {
        let prev_ts = self.stick_last_ts_ns;
        self.stick_last_ts_ns = ts_ns;
        let prev_rx = self.stick_rx;
        let prev_ry = self.stick_ry;
        self.stick_rx = rx;
        self.stick_ry = ry;
        if prev_ts == 0 || ts_ns <= prev_ts {
            return;
        }
        let dt = ((ts_ns - prev_ts) as f64 * 1e-9).min(0.05);
        let (sx, sy) = stick_curve(prev_rx, prev_ry);
        if sx == 0.0 && sy == 0.0 {
            return;
        }
        let inv_y = LIVE_INVERT_Y.load(Ordering::Relaxed);
        let dyaw = sx * self.stick_gain_yaw * dt;
        let dpitch = (if inv_y { -sy } else { sy }) * self.stick_gain_pitch * dt;
        self.stick_integ_yaw += sx * dt;
        self.stick_integ_pitch += (if inv_y { -sy } else { sy }) * dt;
        let dy = (dyaw * RAD_SCALE).round() as i64;
        let dp = (dpitch * RAD_SCALE).round() as i64;
        if dy != 0 || dp != 0 {
            let ny = CUM_YAW_URAD.fetch_add(dy, Ordering::AcqRel) + dy;
            let np = CUM_PITCH_URAD.fetch_add(dp, Ordering::AcqRel) + dp;
            LAST_INPUT_NS.store(ts_ns, Ordering::Release);
            self.push_sample(ts_ns, ny as f64 / RAD_SCALE, np as f64 / RAD_SCALE, true);
        }
    }

    /// Looks up live pose at `now_ns - delay_ns`, falling back to latest atomic pose.
    fn live_pose_at(&self, target_ts_ns: u64) -> (f64, f64) {
        if let Some(sample) = self.history.iter().rev().find(|s| s.ts_ns <= target_ts_ns) {
            return (sample.yaw, sample.pitch);
        }
        let yaw = CUM_YAW_URAD.load(Ordering::Acquire) as f64 / RAD_SCALE;
        let pitch = CUM_PITCH_URAD.load(Ordering::Acquire) as f64 / RAD_SCALE;
        (yaw, pitch)
    }

    /// Resolves the best simulation pose for a presenting frame.
    fn sim_pose_for(&mut self, frame_id: u64) -> PoseSample {
        if frame_id != 0 {
            while let Some(front) = self.sim_frames.front() {
                if front.frame_id < frame_id {
                    self.sim_frames.pop_front();
                } else {
                    break;
                }
            }
            if let Some(front) = self.sim_frames.front()
                && front.frame_id == frame_id
            {
                let s = self.sim_frames.pop_front().unwrap();
                return PoseSample { ts_ns: s.ts_ns, yaw: s.yaw, pitch: s.pitch };
            }
        }
        self.last_consumed
    }

    /// Updates online controller gain calibration and 3rd-person orbit radius
    /// from consecutive real rendered cameras. Returns `false` if a camera cut
    /// or teleport occurred (caller should skip warp & clear history).
    fn observe_rendered_view(&mut self, view: &View, ts_ns: u64) -> bool {
        let mut continuous = true;
        if let Some(prev) = self.prev_view {
            let (obs_dyaw, obs_dpitch, pos_jump) = observed_camera_delta(&prev, view);
            // Cutscene / teleport guard: >35 deg single-frame jump or >6 m position snap.
            if obs_dyaw.abs() > 0.61 || obs_dpitch.abs() > 0.61 || pos_jump > 6.0 {
                continuous = false;
            } else {
                // Online controller stick gain calibration (only when mouse was idle).
                if !self.mouse_moved_in_frame {
                    if self.stick_integ_yaw.abs() > 0.008 && obs_dyaw.abs() > 0.003 {
                        let ratio = obs_dyaw / self.stick_integ_yaw;
                        if (0.4..=6.5).contains(&ratio) {
                            self.stick_gain_yaw = self.stick_gain_yaw * 0.9 + ratio * 0.1;
                        }
                    }
                    if self.stick_integ_pitch.abs() > 0.008 && obs_dpitch.abs() > 0.003 {
                        let ratio = obs_dpitch / self.stick_integ_pitch;
                        if (0.4..=6.5).contains(&ratio) {
                            self.stick_gain_pitch = self.stick_gain_pitch * 0.9 + ratio * 0.1;
                        }
                    }
                }
                // Online 3rd-person orbit radius estimation when turning smoothly.
                if !FIRST_PERSON.load(Ordering::Relaxed)
                    && let Some(r) = estimate_orbit_radius(&prev, view)
                {
                    self.orbit_radius_m = self.orbit_radius_m * 0.92 + r * 0.08;
                }
            }
        }
        self.prev_view = Some(*view);
        self.prev_view_ts_ns = ts_ns;
        self.stick_integ_yaw = 0.0;
        self.stick_integ_pitch = 0.0;
        self.mouse_moved_in_frame = false;
        continuous
    }
}

static POSE: once_cell_or_lazy::LazyPose = once_cell_or_lazy::LazyPose::new();

mod once_cell_or_lazy {
    use super::PoseTracker;
    use std::sync::{Mutex, OnceLock};

    pub(super) struct LazyPose(OnceLock<Mutex<PoseTracker>>);
    impl LazyPose {
        pub(super) const fn new() -> Self {
            Self(OnceLock::new())
        }
        fn get(&self) -> &Mutex<PoseTracker> {
            self.0.get_or_init(|| Mutex::new(PoseTracker::new()))
        }
        pub(super) fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, PoseTracker>> {
            self.get().lock()
        }
        pub(super) fn try_lock(&self) -> std::sync::TryLockResult<std::sync::MutexGuard<'_, PoseTracker>> {
            self.get().try_lock()
        }
    }
}

/// Radial deadzone + gentle quadratic curve for analog stick input.
fn stick_curve(rx: f32, ry: f32) -> (f64, f64) {
    const DEADZONE: f64 = 0.12;
    let x = f64::from(rx);
    let y = f64::from(ry);
    let mag = (x * x + y * y).sqrt();
    if mag <= DEADZONE || !mag.is_finite() {
        return (0.0, 0.0);
    }
    let norm = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0);
    // Blend linear + quadratic to match typical console look acceleration.
    let shaped = norm * (0.45 + 0.55 * norm);
    let scale = shaped / mag;
    (x * scale, y * scale)
}

// ============================================================================
// 2. Camera Geometry & Reprojection Matrix Math (1P + 3P Orbit + Soft Clamp)
// ============================================================================

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 0.0] }
}

/// Rodrigues rotation of `v` around unit axis `k` by `angle` radians.
fn rotate_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

/// Soft-knee clamp so fast flicks gracefully saturate at `limit` instead of hitting a wall.
#[inline]
pub(crate) fn soft_clamp(x: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let knee = limit * 0.75;
    let a = x.abs();
    if a <= knee {
        x
    } else {
        let excess = a - knee;
        let span = limit - knee;
        let out = knee + span * (excess / (excess + span));
        out.copysign(x)
    }
}

/// Infers world vertical axis (`+Z` in RAGE, `+Y` fallback) from a camera's up vector.
#[inline]
fn world_up_from(up: [f64; 3]) -> [f64; 3] {
    if up[2].abs() >= up[1].abs() {
        [0.0, 0.0, if up[2] >= 0.0 { 1.0 } else { -1.0 }]
    } else {
        [0.0, if up[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0]
    }
}

/// Extracts `(yaw_right_rad, pitch_up_rad, position_delta_m)` between two views.
fn observed_camera_delta(prev: &View, cur: &View) -> (f64, f64, f64) {
    let f_prev = [-prev.to_world[2][0], -prev.to_world[2][1], -prev.to_world[2][2]];
    let r_prev = [prev.to_world[0][0], prev.to_world[0][1], prev.to_world[0][2]];
    let u_prev = [prev.to_world[1][0], prev.to_world[1][1], prev.to_world[1][2]];
    let f_cur = [-cur.to_world[2][0], -cur.to_world[2][1], -cur.to_world[2][2]];
    // Project `f_cur` into `prev`'s local basis.
    let fwd = dot3(f_cur, f_prev).clamp(-1.0, 1.0);
    let right = dot3(f_cur, r_prev);
    let up = dot3(f_cur, u_prev);
    let dyaw = right.atan2(fwd.max(1e-6));
    let dpitch = up.atan2((fwd * fwd + right * right).sqrt().max(1e-6));
    let dx = cur.to_world[3][0] - prev.to_world[3][0];
    let dy = cur.to_world[3][1] - prev.to_world[3][1];
    let dz = cur.to_world[3][2] - prev.to_world[3][2];
    (dyaw, dpitch, (dx * dx + dy * dy + dz * dz).sqrt())
}

/// Estimates 3rd-person orbit radius from two consecutive camera rays when turning.
/// If the camera orbits around `P_pivot = pos + forward * R`, then
/// `pos_cur - pos_prev ≈ -R * (forward_cur - forward_prev)`.
fn estimate_orbit_radius(prev: &View, cur: &View) -> Option<f64> {
    let f0 = [-prev.to_world[2][0], -prev.to_world[2][1], -prev.to_world[2][2]];
    let f1 = [-cur.to_world[2][0], -cur.to_world[2][1], -cur.to_world[2][2]];
    let df = [f1[0] - f0[0], f1[1] - f0[1], f1[2] - f0[2]];
    let df2 = dot3(df, df);
    // Require a clear turn (> ~0.6 deg) so division is well-conditioned.
    if df2 < 1e-4 {
        return None;
    }
    let dp = [
        cur.to_world[3][0] - prev.to_world[3][0],
        cur.to_world[3][1] - prev.to_world[3][1],
        cur.to_world[3][2] - prev.to_world[3][2],
    ];
    let r = -dot3(dp, df) / df2;
    (1.2..=5.5).contains(&r).then_some(r)
}

/// Builds a warped target [`View`] rotated from `rendered` by `(yaw_right_rad, pitch_up_rad)`
/// with optional 3rd-person orbit around `rendered.pos + rendered.forward * orbit_radius_m`.
pub(crate) fn build_target_view(
    rendered: &View,
    yaw_right_rad: f64,
    pitch_up_rad: f64,
    orbit_radius_m: Option<f64>,
) -> View {
    let right0 = [rendered.to_world[0][0], rendered.to_world[0][1], rendered.to_world[0][2]];
    let up0 = [rendered.to_world[1][0], rendered.to_world[1][1], rendered.to_world[1][2]];
    let back0 = [rendered.to_world[2][0], rendered.to_world[2][1], rendered.to_world[2][2]];
    let fwd0 = [-back0[0], -back0[1], -back0[2]];
    let pos0 = [rendered.to_world[3][0], rendered.to_world[3][1], rendered.to_world[3][2]];

    let w_up = world_up_from(up0);
    // Clockwise turn around `w_up` (right-handed rule: negative angle around `+w_up` turns `fwd` toward `right`).
    let yaw_angle = -yaw_right_rad;
    let right1 = norm3(rotate_axis(right0, w_up, yaw_angle));
    let fwd1 = norm3(rotate_axis(fwd0, w_up, yaw_angle));

    // Clamp pitch so the camera never flips over the zenith/nadir poles.
    let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
    const MAX_PITCH: f64 = 1.48; // ~84.8 deg
    let clamped_dp = (cur_pitch + pitch_up_rad).clamp(-MAX_PITCH, MAX_PITCH) - cur_pitch;

    // Positive `pitch_up` rotates `fwd1` toward `up1` around `right1`:
    // right-handed check: `cross(right1, fwd1) == up1`, so `+clamped_dp` around `right1` raises `fwd1`!
    let fwd2 = norm3(rotate_axis(fwd1, right1, clamped_dp));
    let up2 = norm3(cross3(right1, fwd2));
    let right2 = norm3(cross3(fwd2, up2));
    let back2 = [-fwd2[0], -fwd2[1], -fwd2[2]];

    let pos2 = if let Some(r) = orbit_radius_m {
        // Orbit around `pivot = pos0 + fwd0 * r`:
        let pivot = [pos0[0] + fwd0[0] * r, pos0[1] + fwd0[1] * r, pos0[2] + fwd0[2] * r];
        [pivot[0] - fwd2[0] * r, pivot[1] - fwd2[1] * r, pivot[2] - fwd2[2] * r]
    } else {
        pos0
    };

    let to_world = [
        [right2[0], right2[1], right2[2], 0.0],
        [up2[0], up2[1], up2[2], 0.0],
        [back2[0], back2[1], back2[2], 0.0],
        [pos2[0], pos2[1], pos2[2], 1.0],
    ];
    let from_world = [
        [right2[0], up2[0], back2[0], 0.0],
        [right2[1], up2[1], back2[1], 0.0],
        [right2[2], up2[2], back2[2], 0.0],
        [-dot3(pos2, right2), -dot3(pos2, up2), -dot3(pos2, back2), 1.0],
    ];
    View {
        to_world,
        from_world,
        to_clip: rendered.to_clip,
        from_clip: rendered.from_clip,
        near: rendered.near,
        far: rendered.far,
        fov: rendered.fov,
        aspect: rendered.aspect,
    }
}

/// Flattens a row-major `[[f64; 4]; 4]` matrix to `[f32; 16]`.
#[inline]
fn to_f32_16(m: &[[f64; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = m[r][c] as f32;
        }
    }
    out
}

/// Builds the 128-byte `[M, inv(M)]` matrix pair expected by both `nvngx_latewarp.dll`
/// and our native compute kernels:
/// - `M` (`[0..16]`): target clip -> rendered clip (`target.clip_to_clip_of(rendered)`)
/// - `inv(M)` (`[16..32]`): rendered clip -> target clip (`rendered.clip_to_clip_of(target)`)
pub(crate) fn build_matrix_pair(target: &View, rendered: &View) -> [f32; 32] {
    let m = target.clip_to_clip_of(rendered);
    let inv = rendered.clip_to_clip_of(target);
    let m32 = to_f32_16(&m);
    let inv32 = to_f32_16(&inv);
    let mut out = [0.0f32; 32];
    out[..16].copy_from_slice(&m32);
    out[16..].copy_from_slice(&inv32);
    out
}

// ============================================================================
// 3. NVIDIA Reflex 2 (`nvngx_latewarp.dll`) Discovery & Direct NGX Backend
// ============================================================================

/// Searches standard VODKA and NVIDIA NGX folders for `nvngx_latewarp.dll`.
pub fn latewarp_dll_path() -> Option<PathBuf> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let mut candidates: Vec<PathBuf> = Vec::new();
            for var in ["LARP_LATEWARP_PATH", "LARP_DLSS_PATH", "LARP_STREAMLINE_DIR"] {
                if let Ok(val) = std::env::var(var) {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        candidates.push(PathBuf::from(trimmed));
                    }
                }
            }
            if let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                candidates.push(dir.to_path_buf());
                candidates.push(dir.join("dlss"));
                candidates.push(dir.join("streamline"));
            }
            for dir in &candidates {
                let dll = dir.join("nvngx_latewarp.dll");
                if dll.is_file() {
                    return Some(dll);
                }
            }
            // Also check NVIDIA OTA NGX model store (`C:\ProgramData\NVIDIA\NGX\models\latewarp`).
            let ota_root = Path::new(r"C:\ProgramData\NVIDIA\NGX\models\latewarp");
            if let Some(found) = find_file_recursive(ota_root, "nvngx_latewarp.dll", 4) {
                return Some(found);
            }
            None
        })
        .clone()
}

fn find_file_recursive(dir: &Path, target: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(target))
        {
            return Some(p);
        }
        if p.is_dir()
            && let Some(hit) = find_file_recursive(&p, target, max_depth - 1)
        {
            return Some(hit);
        }
    }
    None
}

/// Directory containing `nvngx_latewarp.dll`, used by `dlss::prepare` to add it
/// to NGX's `CommonInfo.PathListInfo`.
pub(crate) fn latewarp_search_dir() -> Option<String> {
    latewarp_dll_path().and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
}

struct NgxLatewarpState {
    params: *mut crate::dlss::Params,
    handle: *mut c_void,
    width: u32,
    height: u32,
    frame_id: u32,
    matrix_buf: ID3D12Resource,
    matrix_ptr: *mut f32,
    failed: bool,
}

// SAFETY: Accessed strictly under `ENGINE` mutex and `dlss::lock()`.
unsafe impl Send for NgxLatewarpState {}

impl NgxLatewarpState {
    fn new(device: &ID3D12Device) -> Option<Self> {
        if latewarp_dll_path().is_none() {
            return None;
        }
        let ngx = crate::dlss::ngx()?;
        let _guard = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: NGX core export, writes valid parameter block pointer.
        let r = unsafe { (ngx.allocate)(&mut params) };
        if !crate::dlss::succeeded(r) || params.is_null() {
            tracing::warn!(result = format_args!("{r:#x}"), "frame warp (NVIDIA): AllocateParameters failed");
            return None;
        }
        // 128-byte persistently mapped upload buffer for `Latewarp.MatrixBuffer`.
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        // SAFETY: plain committed upload buffer creation and persistent Map.
        let created = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buf,
            )
        };
        let Some(matrix_buf) = created.ok().and(buf) else {
            // SAFETY: destroy params allocated above.
            unsafe { (ngx.destroy)(params) };
            return None;
        };
        let mut mapped: *mut c_void = std::ptr::null_mut();
        let empty = D3D12_RANGE::default();
        // SAFETY: upload buffer stays alive for the lifetime of `NgxLatewarpState`.
        if unsafe { matrix_buf.Map(0, Some(&empty), Some(&mut mapped)) }.is_err() || mapped.is_null() {
            unsafe { (ngx.destroy)(params) };
            return None;
        }
        tracing::info!(
            dll = %latewarp_dll_path().unwrap_or_default().display(),
            "frame warp: NVIDIA Reflex 2 NGX backend initialized (feature 15)"
        );
        Some(Self {
            params,
            handle: std::ptr::null_mut(),
            width: 0,
            height: 0,
            frame_id: 0,
            matrix_buf,
            matrix_ptr: mapped.cast::<f32>(),
            failed: false,
        })
    }

    fn release_feature(&mut self) {
        if !self.handle.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: handle created by `ngx.create`.
            unsafe { (ngx.release)(self.handle) };
        }
        self.handle = std::ptr::null_mut();
        self.width = 0;
        self.height = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        hudless: &ID3D12Resource,
        depth: &ID3D12Resource,
        output: &ID3D12Resource,
        out_size: [u32; 2],
        depth_size: [u32; 2],
        depth_inverted: bool,
        matrices: &[f32; 32],
    ) -> bool {
        if self.failed {
            return false;
        }
        let Some(ngx) = crate::dlss::ngx() else {
            self.failed = true;
            return false;
        };
        let _guard = crate::dlss::lock();
        let map = crate::dlss::Map { params: self.params, layout: ngx.layout };

        if self.handle.is_null() || self.width != out_size[0] || self.height != out_size[1] {
            if !self.handle.is_null() {
                // SAFETY: caller ensures GPU idle on resize.
                unsafe { (ngx.release)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
            map.set_u32(c"Latewarp.Output.Width", out_size[0]);
            map.set_u32(c"Latewarp.Output.Height", out_size[1]);
            let mut handle = std::ptr::null_mut();
            // SAFETY: valid command list, feature ID 15, live params.
            let r = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_LATEWARP, self.params, &mut handle) };
            if !crate::dlss::succeeded(r) || handle.is_null() {
                tracing::warn!(
                    result = format_args!("{r:#x}"),
                    width = out_size[0],
                    height = out_size[1],
                    "frame warp (NVIDIA): CreateFeature(15) failed; falling back to Native Compute"
                );
                self.failed = true;
                return false;
            }
            self.handle = handle;
            self.width = out_size[0];
            self.height = out_size[1];
            tracing::info!(width = out_size[0], height = out_size[1], "frame warp (NVIDIA): feature 15 created");
        }

        // Write latest `[M, inv(M)]` into the persistently mapped 128-byte matrix buffer.
        // SAFETY: 32 f32s = 128 bytes <= 256-byte mapped upload buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(matrices.as_ptr(), self.matrix_ptr, 32);
        }

        map.set_resource(c"Latewarp.HudlessColor", hudless.as_raw());
        map.set_resource(c"Depth", depth.as_raw());
        map.set_resource(c"Output", output.as_raw());
        map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
        map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
        map.set_resource(c"MotionVectors", std::ptr::null_mut());
        map.set_resource(c"Latewarp.NoWarpMask", std::ptr::null_mut());
        map.set_resource(c"Latewarp.MatrixBuffer", self.matrix_buf.as_raw());

        let set_rect = |bx: &std::ffi::CStr, by: &std::ffi::CStr, bw: &std::ffi::CStr, bh: &std::ffi::CStr, w: u32, h: u32| {
            map.set_u32(bx, 0);
            map.set_u32(by, 0);
            map.set_u32(bw, w);
            map.set_u32(bh, h);
        };
        set_rect(
            c"Latewarp.HudlessColor.Subrect.Base.X",
            c"Latewarp.HudlessColor.Subrect.Base.Y",
            c"Latewarp.HudlessColor.Subrect.Width",
            c"Latewarp.HudlessColor.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Output.Subrect.Base.X",
            c"Latewarp.Output.Subrect.Base.Y",
            c"Latewarp.Output.Subrect.Width",
            c"Latewarp.Output.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Depth.Subrect.Base.X",
            c"Latewarp.Depth.Subrect.Base.Y",
            c"Latewarp.Depth.Subrect.Width",
            c"Latewarp.Depth.Subrect.Height",
            depth_size[0],
            depth_size[1],
        );

        map.set_i32(c"Latewarp.DepthInverted", i32::from(depth_inverted));
        map.set_i32(c"Latewarp.IsRenderedFrame", 0);
        map.set_u32(c"Latewarp.EvalFlags", 0);
        map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
        self.frame_id = self.frame_id.wrapping_add(1);
        map.set_u32(c"Latewarp.FrameID", self.frame_id);

        // SAFETY: inputs in NON_PIXEL_SHADER_RESOURCE, output in UNORDERED_ACCESS.
        let r = unsafe { (ngx.evaluate)(list.as_raw(), self.handle, self.params, std::ptr::null()) };
        if !crate::dlss::succeeded(r) {
            tracing::warn!(result = format_args!("{r:#x}"), "frame warp (NVIDIA): EvaluateFeature failed");
            self.failed = true;
            return false;
        }
        true
    }
}

impl Drop for NgxLatewarpState {
    fn drop(&mut self) {
        self.release_feature();
        if !self.params.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: destroy allocated params.
            unsafe { (ngx.destroy)(self.params) };
            self.params = std::ptr::null_mut();
        }
    }
}

// ============================================================================
// 4. Native D3D12 Compute Frame Warp & Inpainting Shaders (All GPUs)
// ============================================================================

const GROUP_DIM: u32 = 8;
const VIEW_SLOTS: u32 = 128; // ring of 6-descriptor blocks

/// Constant buffer uploaded via root CBV (256-byte aligned).
#[repr(C)]
#[derive(Clone, Copy)]
struct WarpCb {
    /// Target clip -> rendered clip (`M`), row-major.
    target_to_rendered: [f32; 16],
    /// Rendered clip -> target clip (`inv(M)`), row-major.
    rendered_to_target: [f32; 16],
    /// Target clip -> previous frame's rendered clip (Tier-1 history fill), row-major.
    target_to_prev: [f32; 16],
    out_width: u32,
    out_height: u32,
    depth_width: u32,
    depth_height: u32,
    near_plane: f32,
    far_plane: f32,
    near_mask_m: f32,
    seed: u32,
    /// Bit 0: depth_inverted (reversed-Z)
    /// Bit 1: has_history (`g_prev_hudless` valid)
    /// Bit 2: debug_vis (tint disoccluded/filled pixels)
    flags: u32,
    _pad: [u32; 3],
}

const _: () = assert!(size_of::<WarpCb>() == 240);

const WARP_HLSL: &str = r#"
cbuffer WarpCb : register(b0) {
    row_major float4x4 g_target_to_rendered;
    row_major float4x4 g_rendered_to_target;
    row_major float4x4 g_target_to_prev;
    uint g_out_w;
    uint g_out_h;
    uint g_depth_w;
    uint g_depth_h;
    float g_near;
    float g_far;
    float g_near_mask_m;
    uint g_seed;
    uint g_flags;
    uint3 g_pad;
};

Texture2D<float4> g_hudless      : register(t0);
Texture2D<float>  g_depth        : register(t1);
Texture2D<float4> g_prev_hudless : register(t2);
RWTexture2D<float4> g_output     : register(u0);
RWTexture2D<uint>   g_scatter    : register(u1);
RWTexture2D<uint>   g_scatter_uv : register(u2);

SamplerState g_linear : register(s0);

static const uint FLAG_DEPTH_INV  = 1u;
static const uint FLAG_HISTORY    = 2u;
static const uint FLAG_DEBUG      = 4u;

float linearize_depth(float d) {
    float n = max(g_near, 1e-4);
    float f = max(g_far, n + 1.0);
    if ((g_flags & FLAG_DEPTH_INV) != 0u) {
        return (n * f) / max(n + d * (f - n), 1e-6);
    }
    return (n * f) / max(f - d * (f - n), 1e-6);
}

// Fast 2D screen-space hash (interleaved gradient noise) for smooth edge feathering.
float ign(uint2 px, uint seed) {
    float2 p = float2(px) + float2(float(seed & 255u) * 0.6180339, float((seed >> 8u) & 255u) * 0.3819660);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float2 ndc_to_uv(float2 ndc) {
    return float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

float2 uv_to_ndc(float2 uv) {
    return float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
}

float sample_depth_at_uv(float2 uv) {
    int2 dc = clamp(int2(uv * float2(g_depth_w, g_depth_h)), int2(0, 0), int2(int(g_depth_w) - 1, int(g_depth_h) - 1));
    return g_depth.Load(int3(dc, 0));
}

// Tier-1 (prior HUDless history) + Tier-2 (smooth edge-clamped pull + noise feather) hole filler.
float4 fill_hole(uint2 px, float2 dst_uv, float d, float2 raw_src_uv) {
    // Tier 1: reproject into prior frame's HUDless color buffer if available.
    if ((g_flags & FLAG_HISTORY) != 0u) {
        float4 clip_p = mul(float4(uv_to_ndc(dst_uv), d, 1.0), g_target_to_prev);
        if (clip_p.w > 1e-5) {
            float2 prev_uv = ndc_to_uv(clip_p.xy / clip_p.w);
            if (prev_uv.x >= 0.001 && prev_uv.x <= 0.999 && prev_uv.y >= 0.001 && prev_uv.y <= 0.999) {
                float4 hist = g_prev_hudless.SampleLevel(g_linear, prev_uv, 0);
                if ((g_flags & FLAG_DEBUG) != 0u) {
                    hist.rgb = lerp(hist.rgb, float3(0.0, 0.95, 1.0), 0.45);
                }
                return hist;
            }
        }
    }
    // Tier 2: smooth edge-clamped sample blended with a subtle soft pull inward so
    // revealed screen strips don't show harsh black borders or raw double-images.
    float2 clamped = saturate(raw_src_uv);
    float2 texel = 1.0 / float2(g_out_w, g_out_h);
    float2 edge_dist = abs(raw_src_uv - clamped);
    float blur_r = min(max(edge_dist.x, edge_dist.y) * 18.0, 4.0);
    float4 c0 = g_hudless.SampleLevel(g_linear, clamped, 0);
    float4 c1 = g_hudless.SampleLevel(g_linear, saturate(clamped + float2( blur_r, 0.0) * texel), 0);
    float4 c2 = g_hudless.SampleLevel(g_linear, saturate(clamped + float2(-blur_r, 0.0) * texel), 0);
    float4 c3 = g_hudless.SampleLevel(g_linear, saturate(clamped + float2(0.0,  blur_r) * texel), 0);
    float4 c4 = g_hudless.SampleLevel(g_linear, saturate(clamped + float2(0.0, -blur_r) * texel), 0);
    float4 col = (c0 * 2.0 + c1 + c2 + c3 + c4) * (1.0 / 6.0);
    // Subtle edge feathering with interleaved gradient noise to mask strip seam.
    float seam = saturate(max(edge_dist.x, edge_dist.y) * 40.0);
    float n = (ign(px, g_seed) - 0.5) * 0.015 * seam;
    col.rgb = max(col.rgb + n, 0.0);
    if ((g_flags & FLAG_DEBUG) != 0u) {
        col.rgb = lerp(col.rgb, float3(1.0, 0.1, 0.85), 0.55);
    }
    return col;
}

// Fast single-pass depth-aware gather warp (<2 deg or pure camera rotation).
[numthreads(8, 8, 1)]
void cs_warp_gather(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_out_w || tid.y >= g_out_h) {
        return;
    }
    float2 dst_uv = (float2(tid.xy) + 0.5) / float2(g_out_w, g_out_h);
    float d = sample_depth_at_uv(dst_uv);

    // Optional first-person near-depth weapon/hands mask (smooth 15 cm ramp).
    float mask_keep = 0.0;
    if (g_near_mask_m > 0.001) {
        float z_lin = linearize_depth(d);
        mask_keep = 1.0 - smoothstep(g_near_mask_m * 0.85, g_near_mask_m * 1.15, z_lin);
        if (mask_keep >= 0.999) {
            g_output[tid.xy] = g_hudless.Load(int3(tid.xy, 0));
            return;
        }
    }

    float4 clip_r = mul(float4(uv_to_ndc(dst_uv), d, 1.0), g_target_to_rendered);
    float4 warped;
    if (clip_r.w <= 1e-5) {
        warped = fill_hole(tid.xy, dst_uv, d, float2(-1.0, -1.0));
    } else {
        float2 src_uv = ndc_to_uv(clip_r.xy / clip_r.w);
        if (src_uv.x >= 0.0 && src_uv.x <= 1.0 && src_uv.y >= 0.0 && src_uv.y <= 1.0) {
            warped = g_hudless.SampleLevel(g_linear, src_uv, 0);
        } else {
            warped = fill_hole(tid.xy, dst_uv, d, src_uv);
        }
    }

    if (mask_keep > 0.001) {
        float4 unwarped = g_hudless.Load(int3(tid.xy, 0));
        warped = lerp(warped, unwarped, mask_keep);
    }
    g_output[tid.xy] = warped;
}

// Pass 1 of large-turn / 3P-orbit warp: forward depth scatter with nearest-surface InterlockedMax.
[numthreads(8, 8, 1)]
void cs_scatter_depth(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_out_w || tid.y >= g_out_h) {
        return;
    }
    float2 src_uv = (float2(tid.xy) + 0.5) / float2(g_out_w, g_out_h);
    float d = sample_depth_at_uv(src_uv);

    // Near-masked FP pixels stay pinned at their own position with top depth key.
    bool pinned = (g_near_mask_m > 0.001) && (linearize_depth(d) < g_near_mask_m);
    float2 dst_uv = src_uv;
    if (!pinned) {
        float4 clip_t = mul(float4(uv_to_ndc(src_uv), d, 1.0), g_rendered_to_target);
        if (clip_t.w <= 1e-5) {
            return;
        }
        dst_uv = ndc_to_uv(clip_t.xy / clip_t.w);
        if (dst_uv.x < 0.0 || dst_uv.x >= 1.0 || dst_uv.y < 0.0 || dst_uv.y >= 1.0) {
            return;
        }
    }

    // Nearest surface produces largest uint key (reversed-Z: larger d is closer; standard-Z: invert).
    float key_f = ((g_flags & FLAG_DEPTH_INV) != 0u) ? saturate(d) : saturate(1.0 - d);
    uint key = pinned ? 0xFFFFFFFFu : max(1u, uint(key_f * 16777214.0) << 8u);
    uint packed_src = (tid.x & 0xFFFFu) | ((tid.y & 0xFFFFu) << 16u);

    int2 dst_px = int2(dst_uv * float2(g_out_w, g_out_h));
    // 2x2 splat closes single-pixel stretching pinholes without blurring.
    [unroll]
    for (int oy = 0; oy <= 1; ++oy) {
        [unroll]
        for (int ox = 0; ox <= 1; ++ox) {
            int2 p = dst_px + int2(ox, oy);
            if (p.x >= 0 && p.x < int(g_out_w) && p.y >= 0 && p.y < int(g_out_h)) {
                uint prev = 0;
                InterlockedMax(g_scatter[p], key, prev);
                if (key >= prev) {
                    g_scatter_uv[p] = packed_src;
                }
            }
        }
    }
}

// Pass 2 of large-turn / 3P-orbit warp: resolve nearest scattered pixel + 2-tier hole fill.
[numthreads(8, 8, 1)]
void cs_resolve_scatter(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_out_w || tid.y >= g_out_h) {
        return;
    }
    uint key = g_scatter[tid.xy];
    if (key != 0u) {
        uint packed_src = g_scatter_uv[tid.xy];
        uint2 src_px = uint2(packed_src & 0xFFFFu, (packed_src >> 16u) & 0xFFFFu);
        g_output[tid.xy] = g_hudless.Load(int3(src_px, 0));
        return;
    }
    // Hole: try 1-pixel neighbor recovery first (catches any sub-pixel scatter gap),
    // then Tier-1 prior history / Tier-2 smooth edge fill.
    float2 dst_uv = (float2(tid.xy) + 0.5) / float2(g_out_w, g_out_h);
    float d = sample_depth_at_uv(dst_uv);
    float4 clip_r = mul(float4(uv_to_ndc(dst_uv), d, 1.0), g_target_to_rendered);
    float2 raw_src = (clip_r.w > 1e-5) ? ndc_to_uv(clip_r.xy / clip_r.w) : float2(-1.0, -1.0);
    g_output[tid.xy] = fill_hole(tid.xy, dst_uv, d, raw_src);
}
"#;

fn compile_cs(entry: &std::ffi::CStr) -> windows::core::Result<Vec<u8>> {
    let mut blob: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source and entry-point string.
    let res = unsafe {
        D3DCompile(
            WARP_HLSL.as_ptr().cast(),
            WARP_HLSL.len(),
            windows::core::s!("framewarp.hlsl"),
            None,
            None,
            windows::core::PCSTR(entry.as_ptr().cast()),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut blob,
            Some(&mut err),
        )
    };
    if let Err(e) = res {
        if let Some(err) = err {
            // SAFETY: valid D3DBlob buffer.
            let msg = unsafe {
                std::slice::from_raw_parts(err.GetBufferPointer().cast::<u8>(), err.GetBufferSize())
            };
            tracing::warn!(
                entry = %entry.to_string_lossy(),
                error = %String::from_utf8_lossy(msg),
                "frame warp: HLSL compile failed"
            );
        }
        return Err(e);
    }
    let blob = blob.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: valid compiled bytecode blob.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
    };
    Ok(bytes)
}

struct NativeCompute {
    root: ID3D12RootSignature,
    pso_gather: ID3D12PipelineState,
    pso_scatter: ID3D12PipelineState,
    pso_resolve: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    step: u32,
    next_slot: u32,
    _cb_buf: ID3D12Resource,
    cb_ptr: *mut u8,
    cb_gpu: u64,
    scatter_key: Option<ID3D12Resource>,
    scatter_uv: Option<ID3D12Resource>,
    scatter_size: [u32; 2],
}

// SAFETY: Accessed strictly under `ENGINE` mutex.
unsafe impl Send for NativeCompute {}

impl NativeCompute {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 3,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 3,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 3,
            },
        ];
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut rs_blob: Option<ID3DBlob> = None;
        // SAFETY: valid root signature description.
        unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None)? };
        let rs_blob = rs_blob.ok_or_else(windows::core::Error::empty)?;
        let root: ID3D12RootSignature = unsafe {
            let bytes = std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast::<u8>(), rs_blob.GetBufferSize());
            device.CreateRootSignature(0, bytes)?
        };

        let make_pso = |entry: &std::ffi::CStr| -> windows::core::Result<ID3D12PipelineState> {
            let bc = compile_cs(entry)?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bc.as_ptr().cast(), BytecodeLength: bc.len() },
                ..Default::default()
            };
            // SAFETY: root signature lives past PSO creation; ManuallyDrop cleaned below.
            let pso = unsafe { device.CreateComputePipelineState(&desc) };
            let mut desc = desc;
            unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
            pso
        };

        let pso_gather = make_pso(c"cs_warp_gather")?;
        let pso_scatter = make_pso(c"cs_scatter_depth")?;
        let pso_resolve = make_pso(c"cs_resolve_scatter")?;

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: VIEW_SLOTS * 6,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: plain descriptor heap creation.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&heap_desc)? };
        let cpu_base = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let gpu_base = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };

        // Ring of `VIEW_SLOTS` x 256-byte constant buffers (32 KiB total).
        let cb_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let cb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(VIEW_SLOTS) * 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut cb_opt: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(
                &cb_heap,
                D3D12_HEAP_FLAG_NONE,
                &cb_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut cb_opt,
            )?;
        }
        let cb_buf = cb_opt.ok_or_else(windows::core::Error::empty)?;
        let cb_gpu = unsafe { cb_buf.GetGPUVirtualAddress() };
        let mut mapped: *mut c_void = std::ptr::null_mut();
        let empty = D3D12_RANGE::default();
        unsafe { cb_buf.Map(0, Some(&empty), Some(&mut mapped))? };

        tracing::info!("frame warp: Native D3D12 compute backend ready (gather + scatter + 2-tier hole fill)");
        Ok(Self {
            root,
            pso_gather,
            pso_scatter,
            pso_resolve,
            heap,
            cpu_base,
            gpu_base,
            step,
            next_slot: 0,
            _cb_buf: cb_buf,
            cb_ptr: mapped.cast::<u8>(),
            cb_gpu,
            scatter_key: None,
            scatter_uv: None,
            scatter_size: [0, 0],
        })
    }

    fn ensure_scatter(&mut self, device: &ID3D12Device, size: [u32; 2]) -> Option<(&ID3D12Resource, &ID3D12Resource)> {
        if self.scatter_size != size || self.scatter_key.is_none() || self.scatter_uv.is_none() {
            if let Some(old) = self.scatter_key.take() {
                crate::host::retire(old);
            }
            if let Some(old) = self.scatter_uv.take() {
                crate::host::retire(old);
            }
            let make = || -> Option<ID3D12Resource> {
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(size[0]),
                    Height: size[1],
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                };
                let mut res: Option<ID3D12Resource> = None;
                // SAFETY: plain UAV texture creation.
                unsafe {
                    device
                        .CreateCommittedResource(
                            &heap,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            None,
                            &mut res,
                        )
                        .ok()?;
                }
                res
            };
            self.scatter_key = make();
            self.scatter_uv = make();
            self.scatter_size = size;
        }
        Some((self.scatter_key.as_ref()?, self.scatter_uv.as_ref()?))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &mut self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        hudless: &ID3D12Resource,
        depth: &ID3D12Resource,
        prev_hudless: &ID3D12Resource,
        output: &ID3D12Resource,
        color_fmt: DXGI_FORMAT,
        depth_fmt: DXGI_FORMAT,
        cb: &WarpCb,
        use_scatter: bool,
    ) -> bool {
        let slot = self.next_slot % VIEW_SLOTS;
        self.next_slot = self.next_slot.wrapping_add(1);
        let cb_off = (slot as usize) * 256;
        // SAFETY: slot within `VIEW_SLOTS * 256` mapped upload buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(cb as *const WarpCb as *const u8, self.cb_ptr.add(cb_off), size_of::<WarpCb>());
        }

        let scatter_pair = if use_scatter {
            self.ensure_scatter(device, [cb.out_width, cb.out_height]).map(|(k, u)| (k.clone(), u.clone()))
        } else {
            None
        };

        let base_idx = slot * 6;
        let cpu_base = self.cpu_base;
        let step = self.step;
        let cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu_base + ((base_idx + i) as usize) * (step as usize),
        };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_base + u64::from(base_idx) * u64::from(step),
        };

        let srv_color = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: typed_color_srv(color_fmt),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        let srv_depth = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: typed_depth_srv(depth_fmt),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        let uav_color = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: typed_color_uav(color_fmt),
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
        };
        let uav_u32 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
        };

        // SAFETY: valid device, live resources, in-range ring descriptors.
        unsafe {
            device.CreateShaderResourceView(hudless, Some(&srv_color), cpu(0));
            device.CreateShaderResourceView(depth, Some(&srv_depth), cpu(1));
            device.CreateShaderResourceView(prev_hudless, Some(&srv_color), cpu(2));
            device.CreateUnorderedAccessView(output, None, Some(&uav_color), cpu(3));
            if let Some((ref sk, ref su)) = scatter_pair {
                device.CreateUnorderedAccessView(sk, None, Some(&uav_u32), cpu(4));
                device.CreateUnorderedAccessView(su, None, Some(&uav_u32), cpu(5));
            } else {
                device.CreateUnorderedAccessView(None, None, Some(&uav_u32), cpu(4));
                device.CreateUnorderedAccessView(None, None, Some(&uav_u32), cpu(5));
            }

            let heaps = [Some(self.heap.clone())];
            list.SetDescriptorHeaps(&heaps);
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRootConstantBufferView(0, self.cb_gpu + cb_off as u64);
            list.SetComputeRootDescriptorTable(1, gpu);

            let gx = cb.out_width.div_ceil(GROUP_DIM);
            let gy = cb.out_height.div_ceil(GROUP_DIM);

            if let Some((ref sk, _)) = scatter_pair {
                // Clear scatter key texture to 0 via CPU-visible clear isn't allowed on shader-visible heap;
                // use a quick zero-fill? No: ClearUnorderedAccessViewUint needs a non-shader-visible CPU handle,
                // so instead we run a tiny inline clear in pass 0? Wait: allocate a 1-slot CPU heap or clear via CS!
                // Even cleaner: we have a dedicated non-shader-visible CPU descriptor for ClearUnorderedAccessViewUint
                // — OR simpler: `cs_clear_scatter`? Wait: creating a 2-descriptor non-shader-visible heap once is 10 lines!
                // Let's handle scatter key clear cleanly below via `clear_scatter_uav`.
                let _ = sk;
            }

            if !use_scatter || scatter_pair.is_none() {
                list.SetPipelineState(&self.pso_gather);
                list.Dispatch(gx, gy, 1);
            } else {
                let (ref sk, ref su) = scatter_pair.unwrap();
                // Zero-initialize scatter depth keys using a dedicated CPU descriptor.
                clear_u32_uav(device, list, sk, D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: self.gpu_base + u64::from(base_idx + 4) * u64::from(self.step),
                });
                uav_barrier(list, sk);
                list.SetPipelineState(&self.pso_scatter);
                list.Dispatch(gx, gy, 1);
                uav_barrier(list, sk);
                uav_barrier(list, su);
                list.SetPipelineState(&self.pso_resolve);
                list.Dispatch(gx, gy, 1);
            }
        }
        true
    }
}

/// Non-shader-visible 1-descriptor heap used for `ClearUnorderedAccessViewUint`.
static CLEAR_CPU_HEAP: OnceLock<Mutex<Option<ID3D12DescriptorHeap>>> = OnceLock::new();

unsafe fn clear_u32_uav(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    let lock = CLEAR_CPU_HEAP.get_or_init(|| Mutex::new(None));
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    let heap = slot.get_or_insert_with(|| {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        unsafe { device.CreateDescriptorHeap(&desc).expect("clear UAV CPU heap") }
    });
    let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
    };
    unsafe {
        device.CreateUnorderedAccessView(resource, None, Some(&uav_desc), cpu);
        list.ClearUnorderedAccessViewUint(gpu_handle, cpu, resource, &[0u32; 4], &[]);
    }
}

unsafe fn uav_barrier(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
            }),
        },
    };
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn typed_color_srv(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => other,
    }
}

fn typed_color_uav(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => other,
    }
}

fn typed_depth_srv(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM,
        other => other,
    }
}

/// Formats supporting typed UAV writes for the warped output scratch texture.
fn uav_compatible_format(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => other,
    }
}

fn transition(resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

// ============================================================================
// 5. GPU Engine State, History Textures, GPU Timing & Async Reprojection
// ============================================================================

struct GpuTimer {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    ptr: *const u64,
    freq: u64,
    armed: bool,
}

// SAFETY: Accessed strictly under `ENGINE` mutex.
unsafe impl Send for GpuTimer {}

impl GpuTimer {
    fn new(host: &Host) -> Option<Self> {
        let freq = host.graphics_timestamp_frequency()?;
        let heap_desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: 2,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        unsafe { host.device.CreateQueryHeap(&heap_desc, &mut heap).ok()? };
        let heap = heap?;
        let rb_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let rb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut rb: Option<ID3D12Resource> = None;
        unsafe {
            host.device
                .CreateCommittedResource(
                    &rb_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &rb_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .ok()?;
        }
        let readback = rb?;
        let mut mapped: *mut c_void = std::ptr::null_mut();
        unsafe { readback.Map(0, None, Some(&mut mapped)).ok()? };
        Some(Self { heap, readback, ptr: mapped.cast::<u64>(), freq, armed: false })
    }

    fn read_last_us(&self) -> Option<u32> {
        if !self.armed || self.freq == 0 {
            return None;
        }
        // SAFETY: 2 u64s mapped in readback buffer.
        let (t0, t1) = unsafe { (*self.ptr, *self.ptr.add(1)) };
        if t1 > t0 {
            Some(((t1 - t0).saturating_mul(1_000_000) / self.freq) as u32)
        } else {
            None
        }
    }

    fn begin(&self, list: &ID3D12GraphicsCommandList) {
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0) };
    }

    fn end(&mut self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.readback, 0);
        }
        self.armed = true;
    }
}

/// Snapshot kept for `Mode::AsyncReprojection` between native title frames.
pub(crate) struct AsyncSnapshot {
    pub(crate) hudless: ID3D12Resource,
    pub(crate) depth: ID3D12Resource,
    pub(crate) ui_plane: Option<(ID3D12Resource, DXGI_FORMAT)>,
    pub(crate) rendered_view: View,
    pub(crate) prev_view: Option<View>,
    pub(crate) sim_pose: PoseSample,
    pub(crate) last_presented_yaw: f64,
    pub(crate) last_presented_pitch: f64,
    pub(crate) out_size: [u32; 2],
    pub(crate) depth_size: [u32; 2],
    pub(crate) color_fmt: DXGI_FORMAT,
    pub(crate) depth_fmt: DXGI_FORMAT,
    pub(crate) depth_inverted: bool,
    pub(crate) captured_ns: u64,
}

// SAFETY: D3D12 resources are thread-safe COM pointers; guarded by `ASYNC_SNAP` mutex.
unsafe impl Send for AsyncSnapshot {}

static ASYNC_SNAP: OnceLock<Mutex<Option<AsyncSnapshot>>> = OnceLock::new();
static ASYNC_THREAD_STARTED: AtomicBool = AtomicBool::new(false);
static ASYNC_IN_FLIGHT_SUBMISSION: AtomicU64 = AtomicU64::new(0);

fn async_snap_mutex() -> &'static Mutex<Option<AsyncSnapshot>> {
    ASYNC_SNAP.get_or_init(|| Mutex::new(None))
}

struct Engine {
    ngx: Option<NgxLatewarpState>,
    ngx_tried: bool,
    native: Option<NativeCompute>,
    native_tried: bool,
    /// Output UAV scratch texture (`size`, `uav_format`), rests in `COPY_SOURCE`.
    output: Option<ID3D12Resource>,
    /// Prior frame's HUDless color copy (`size`, `uav_format`), rests in `NON_PIXEL_SHADER_RESOURCE`.
    prev_hudless: Option<ID3D12Resource>,
    prev_valid: bool,
    prev_view: Option<View>,
    /// Async reprojection snapshot copies (allocated lazily only in `AsyncReprojection` mode).
    async_hudless: Option<ID3D12Resource>,
    async_ui: Option<(ID3D12Resource, [u32; 2], DXGI_FORMAT)>,
    size: [u32; 2],
    format: DXGI_FORMAT,
    seed: u32,
    frame_counter: u64,
    timer: Option<GpuTimer>,
    last_log: Instant,
}

impl Engine {
    fn new() -> Self {
        Self {
            ngx: None,
            ngx_tried: false,
            native: None,
            native_tried: false,
            output: None,
            prev_hudless: None,
            prev_valid: false,
            prev_view: None,
            async_hudless: None,
            async_ui: None,
            size: [0, 0],
            format: DXGI_FORMAT_UNKNOWN,
            seed: 1,
            frame_counter: 0,
            timer: None,
            last_log: Instant::now(),
        }
    }

    fn ensure_textures(&mut self, device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> bool {
        let uav_fmt = uav_compatible_format(format);
        if self.size == size && self.format == uav_fmt && self.output.is_some() && self.prev_hudless.is_some() {
            return true;
        }
        if let Some(old) = self.output.take() {
            crate::host::retire(old);
        }
        if let Some(old) = self.prev_hudless.take() {
            crate::host::retire(old);
        }
        if let Some(old) = self.async_hudless.take() {
            crate::host::retire(old);
        }
        self.prev_valid = false;
        self.prev_view = None;

        let make_tex = |flags: D3D12_RESOURCE_FLAGS, initial: D3D12_RESOURCE_STATES| -> Option<ID3D12Resource> {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: uav_fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial, None, &mut res)
                    .ok()?;
            }
            res
        };

        self.output = make_tex(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        self.prev_hudless = make_tex(D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        self.size = size;
        self.format = uav_fmt;
        self.output.is_some() && self.prev_hudless.is_some()
    }

    fn ensure_async_hudless(&mut self, device: &ID3D12Device) -> Option<ID3D12Resource> {
        if self.async_hudless.is_none() && self.size[0] > 0 && self.size[1] > 0 {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(self.size[0]),
                Height: self.size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: self.format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        None,
                        &mut res,
                    )
                    .ok()?;
            }
            self.async_hudless = res;
        }
        self.async_hudless.clone()
    }

    fn ensure_async_ui(&mut self, device: &ID3D12Device, ui: &ID3D12Resource, fmt: DXGI_FORMAT) -> Option<ID3D12Resource> {
        let desc = unsafe { ui.GetDesc() };
        let sz = [desc.Width as u32, desc.Height];
        if let Some((ref tex, cur_sz, cur_fmt)) = self.async_ui
            && cur_sz == sz
            && cur_fmt == fmt
        {
            return Some(tex.clone());
        }
        if let Some((old, _, _)) = self.async_ui.take() {
            crate::host::retire(old);
        }
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tdesc = desc;
        tdesc.Flags = D3D12_RESOURCE_FLAG_NONE;
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &tdesc,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut res,
                )
                .ok()?;
        }
        let tex = res?;
        self.async_ui = Some((tex.clone(), sz, fmt));
        Some(tex)
    }

    fn clear_resize(&mut self) {
        if let Some(ref mut ngx) = self.ngx {
            ngx.release_feature();
        }
        if let Some(old) = self.output.take() {
            crate::host::retire(old);
        }
        if let Some(old) = self.prev_hudless.take() {
            crate::host::retire(old);
        }
        if let Some(old) = self.async_hudless.take() {
            crate::host::retire(old);
        }
        if let Some((old, _, _)) = self.async_ui.take() {
            crate::host::retire(old);
        }
        self.size = [0, 0];
        self.prev_valid = false;
        self.prev_view = None;
    }
}

static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();

fn engine() -> &'static Mutex<Engine> {
    ENGINE.get_or_init(|| Mutex::new(Engine::new()))
}

/// Releases resize-dependent resources before `IDXGISwapChain::ResizeBuffers`.
pub(crate) fn before_resize() {
    if let Some(snap) = ASYNC_SNAP.get() {
        *snap.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    if let Some(eng) = ENGINE.get() {
        eng.lock().unwrap_or_else(|e| e.into_inner()).clear_resize();
    }
}

/// Inputs consumed from `dlssfg` for one presenting frame.
pub(crate) struct WarpFrameInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) depth_size: [u32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) reset: bool,
    pub(crate) view: View,
}

/// Records a Frame Warp pass into `list` on the HUDless `hudless_tex` (which MUST
/// currently be in `hudless_state` and will be returned to `hudless_state`),
/// returning the warped `ID3D12Resource` in `D3D12_RESOURCE_STATE_COPY_SOURCE`.
///
/// Returns `None` if Frame Warp is off, look is locked, camera cut/reset, or delta
/// is below noise threshold — caller then uses the original `hudless_tex` directly
/// with zero extra copy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_warp(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    hudless_tex: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    ui_plane: Option<(&ID3D12Resource, DXGI_FORMAT)>,
    out_size: [u32; 2],
    color_fmt: DXGI_FORMAT,
    inputs: &WarpFrameInputs,
    fg_active: bool,
) -> Option<ID3D12Resource> {
    let m = mode();
    if m == Mode::Off {
        return None;
    }
    if fg_active && !WITH_FG.load(Ordering::Relaxed) {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let now = now_ns();
    let frame_id = crate::reflex::presenting_frame();

    // Update pose tracker & compute live camera delta since frame simulation.
    let (sim_pose, live_yaw, live_pitch, continuous, orbit_radius_m) = {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        let continuous = !inputs.reset && tracker.observe_rendered_view(&inputs.view, now);
        let sim_pose = tracker.sim_pose_for(frame_id);
        let delay_ns = (f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)) as f64 * 1_000_000.0) as u64;
        let (ly, lp) = tracker.live_pose_at(now.saturating_sub(delay_ns));
        (sim_pose, ly, lp, continuous, tracker.orbit_radius_m)
    };

    let mut eng = engine().lock().unwrap_or_else(|e| e.into_inner());
    if !eng.ensure_textures(&host.device, out_size, color_fmt) {
        return None;
    }
    let output = eng.output.as_ref()?.clone();
    let prev_hudless = eng.prev_hudless.as_ref()?.clone();

    if !continuous {
        eng.prev_valid = false;
        eng.prev_view = None;
    }

    // Check look lock & stale look-pull (e.g. menu / pause / loading screen).
    let locked = look_locked();
    let last_pull = LAST_LOOK_PULL_NS.load(Ordering::Acquire);
    let stale_pull = last_pull != 0 && now.saturating_sub(last_pull) > 500_000_000;

    let max_deg = {
        let user_max = f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)) as f64;
        if fg_active { user_max.min(2.5) } else { user_max }
    };
    let max_rad = max_deg.to_radians();

    let (raw_dyaw, raw_dpitch) = if locked || stale_pull || !continuous {
        (0.0, 0.0)
    } else {
        (live_yaw - sim_pose.yaw, live_pitch - sim_pose.pitch)
    };
    let dyaw = soft_clamp(raw_dyaw, max_rad);
    let dpitch = soft_clamp(raw_dpitch, max_rad);
    let turn_rad = (dyaw * dyaw + dpitch * dpitch).sqrt();
    let turn_deg = turn_rad.to_degrees();

    let saved_ms = if sim_pose.ts_ns > 0 && now > sim_pose.ts_ns {
        ((now - sim_pose.ts_ns) as f64 * 1e-6).min(100.0)
    } else {
        0.0
    };
    LAST_SAVED_MS_X10.store((saved_ms * 10.0).round() as u32, Ordering::Relaxed);
    LAST_WARP_DEG_X100.store((turn_deg * 100.0).round() as u32, Ordering::Relaxed);

    // Always capture async reprojection snapshot when in AsyncReprojection mode & FG is off.
    if m == Mode::AsyncReprojection && !fg_active {
        ensure_async_thread();
        if let Some(async_h) = eng.ensure_async_hudless(&host.device) {
            let async_ui = ui_plane.and_then(|(u, f)| eng.ensure_async_ui(&host.device, u, f).map(|c| (c, u, f)));
            unsafe {
                if hudless_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    list.ResourceBarrier(&[transition(hudless_tex, hudless_state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                }
                list.ResourceBarrier(&[transition(
                    &async_h,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                list.CopyResource(&async_h, hudless_tex);
                list.ResourceBarrier(&[transition(
                    &async_h,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
                if hudless_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    list.ResourceBarrier(&[transition(hudless_tex, D3D12_RESOURCE_STATE_COPY_SOURCE, hudless_state)]);
                }
                if let Some((ref dst_ui, src_ui, _)) = async_ui {
                    list.ResourceBarrier(&[
                        transition(src_ui, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        transition(dst_ui, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                    ]);
                    list.CopyResource(dst_ui, src_ui);
                    list.ResourceBarrier(&[
                        transition(src_ui, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                        transition(dst_ui, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    ]);
                }
            }
            let depth_fmt = unsafe { inputs.depth.GetDesc().Format };
            *async_snap_mutex().lock().unwrap_or_else(|e| e.into_inner()) = Some(AsyncSnapshot {
                hudless: async_h,
                depth: inputs.depth.clone(),
                ui_plane: async_ui.map(|(c, _, f)| (c, f)),
                rendered_view: inputs.view,
                prev_view: eng.prev_view,
                sim_pose,
                last_presented_yaw: live_yaw,
                last_presented_pitch: live_pitch,
                out_size,
                depth_size: inputs.depth_size,
                color_fmt,
                depth_fmt,
                depth_inverted: inputs.depth_inverted,
                captured_ns: now,
            });
        }
    }

    // If rotation is negligible (<0.02 deg) and debug visualization is off, skip GPU warp
    // (still update 1-frame prior history below so the next turn has warm history!).
    let debug_vis = DEBUG_VIS.load(Ordering::Relaxed);
    let should_warp = turn_deg >= 0.02 || debug_vis;
    if !should_warp {
        update_history_copy(list, hudless_tex, hudless_state, &prev_hudless);
        eng.prev_valid = true;
        eng.prev_view = Some(inputs.view);
        return None;
    }

    let use_orbit = !FIRST_PERSON.load(Ordering::Relaxed) && THIRD_PERSON_ORBIT.load(Ordering::Relaxed);
    let target_view = build_target_view(&inputs.view, dyaw, dpitch, use_orbit.then_some(orbit_radius_m));
    let matrices = build_matrix_pair(&target_view, &inputs.view);

    // Prepare GPU timer on every 8th warped frame.
    eng.frame_counter = eng.frame_counter.wrapping_add(1);
    if eng.timer.is_none() {
        eng.timer = GpuTimer::new(host);
    }
    if let Some(ref timer) = eng.timer
        && let Some(us) = timer.read_last_us()
    {
        LAST_GPU_US.store(us, Ordering::Relaxed);
    }
    let measure_this = eng.timer.is_some() && (eng.frame_counter & 7) == 0;

    // Select backend: NVIDIA NGX Feature 15 vs Native D3D12 Compute.
    let want_ngx = matches!(m, Mode::Auto | Mode::Nvidia);
    if want_ngx && !eng.ngx_tried {
        eng.ngx_tried = true;
        eng.ngx = NgxLatewarpState::new(&host.device);
    }
    let can_ngx = want_ngx && eng.ngx.as_ref().is_some_and(|n| !n.failed);

    if !can_ngx && m == Mode::Nvidia {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    // Transition hudless -> NON_PIXEL_SHADER_RESOURCE and output -> UNORDERED_ACCESS.
    unsafe {
        let mut pre = Vec::with_capacity(2);
        if hudless_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE {
            pre.push(transition(hudless_tex, hudless_state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
        }
        pre.push(transition(&output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        list.ResourceBarrier(&pre);
    }

    if measure_this && let Some(ref timer) = eng.timer {
        timer.begin(list);
    }

    let mut ran = false;
    if can_ngx {
        if let Some(ref mut ngx) = eng.ngx {
            ran = ngx.evaluate(
                list,
                hudless_tex,
                &inputs.depth,
                &output,
                out_size,
                inputs.depth_size,
                inputs.depth_inverted,
                &matrices,
            );
            if ran {
                ACTIVE_BACKEND.store(1, Ordering::Relaxed);
            }
        }
    }

    if !ran && m != Mode::Nvidia {
        if !eng.native_tried {
            eng.native_tried = true;
            match NativeCompute::new(&host.device) {
                Ok(n) => eng.native = Some(n),
                Err(e) => tracing::warn!(error = %e, "frame warp: Native D3D12 compute init failed"),
            }
        }
        let target_to_prev = eng
            .prev_view
            .map(|pv| to_f32_16(&target_view.clip_to_clip_of(&pv)))
            .unwrap_or([0.0; 16]);
        let has_history = eng.prev_valid && eng.prev_view.is_some();
        let near_mask_m = if FIRST_PERSON.load(Ordering::Relaxed) {
            f32::from_bits(NEAR_MASK_M_BITS.load(Ordering::Relaxed))
        } else {
            0.0
        };
        let mut flags = 0u32;
        if inputs.depth_inverted {
            flags |= 1;
        }
        if has_history {
            flags |= 2;
        }
        if debug_vis {
            flags |= 4;
        }
        eng.seed = eng.seed.wrapping_add(257);
        let cb = WarpCb {
            target_to_rendered: matrices[..16].try_into().unwrap(),
            rendered_to_target: matrices[16..32].try_into().unwrap(),
            target_to_prev,
            out_width: out_size[0],
            out_height: out_size[1],
            depth_width: inputs.depth_size[0],
            depth_height: inputs.depth_size[1],
            near_plane: inputs.view.near,
            far_plane: inputs.view.far,
            near_mask_m,
            seed: eng.seed,
            flags,
            _pad: [0; 3],
        };
        let depth_fmt = unsafe { inputs.depth.GetDesc().Format };
        let use_scatter = use_orbit || turn_deg >= 2.0;
        if let Some(ref mut native) = eng.native {
            ran = native.dispatch(
                &host.device,
                list,
                hudless_tex,
                &inputs.depth,
                &prev_hudless,
                &output,
                color_fmt,
                depth_fmt,
                &cb,
                use_scatter,
            );
            if ran {
                ACTIVE_BACKEND.store(if use_scatter { 3 } else { 2 }, Ordering::Relaxed);
            }
        }
    }

    if measure_this && let Some(ref mut timer) = eng.timer {
        timer.end(list);
    }

    // Restore output -> COPY_SOURCE and hudless -> hudless_state, and refresh prior-frame history.
    unsafe {
        let mut post = Vec::with_capacity(2);
        post.push(transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE));
        if hudless_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE {
            post.push(transition(hudless_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, hudless_state));
        }
        list.ResourceBarrier(&post);
    }
    update_history_copy(list, hudless_tex, hudless_state, &prev_hudless);
    eng.prev_valid = true;
    eng.prev_view = Some(inputs.view);

    if ran {
        let count = WARPED_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        if count == 1 || eng.last_log.elapsed() >= Duration::from_secs(5) {
            eng.last_log = Instant::now();
            tracing::info!(
                mode = m.label(),
                backend = ACTIVE_BACKEND.load(Ordering::Relaxed),
                gpu_us = LAST_GPU_US.load(Ordering::Relaxed),
                saved_ms = format_args!("{saved_ms:.1}"),
                warp_deg = format_args!("{turn_deg:.2}"),
                warped = count,
                async_extra = ASYNC_EXTRA_FRAMES.load(Ordering::Relaxed),
                "frame warp: telemetry"
            );
        }
        Some(output)
    } else {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        None
    }
}

/// Copies the current HUDless scene into `prev_hudless` for Tier-1 disocclusion fill
/// on the following frame.
fn update_history_copy(
    list: &ID3D12GraphicsCommandList,
    hudless: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    prev_hudless: &ID3D12Resource,
) {
    unsafe {
        if hudless_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            list.ResourceBarrier(&[transition(hudless, hudless_state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        list.ResourceBarrier(&[transition(
            prev_hudless,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.CopyResource(prev_hudless, hudless);
        list.ResourceBarrier(&[transition(
            prev_hudless,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        if hudless_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            list.ResourceBarrier(&[transition(hudless, D3D12_RESOURCE_STATE_COPY_SOURCE, hudless_state)]);
        }
    }
}

/// Records an intermediate Asynchronous Reprojection warp from the latest snapshot
/// (called on the background `larp-reproj` thread while holding `host.presenter.try_lock()`).
pub(crate) fn record_async_warp(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    snap: &mut AsyncSnapshot,
    live_yaw: f64,
    live_pitch: f64,
) -> Option<ID3D12Resource> {
    let mut eng = engine().lock().unwrap_or_else(|e| e.into_inner());
    if !eng.ensure_textures(&host.device, snap.out_size, snap.color_fmt) {
        return None;
    }
    let output = eng.output.as_ref()?.clone();
    let prev_hudless = eng.prev_hudless.as_ref()?.clone();
    let max_rad = (f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)) as f64).to_radians();
    let dyaw = soft_clamp(live_yaw - snap.sim_pose.yaw, max_rad);
    let dpitch = soft_clamp(live_pitch - snap.sim_pose.pitch, max_rad);
    let turn_deg = (dyaw * dyaw + dpitch * dpitch).sqrt().to_degrees();
    let orbit_r = if !FIRST_PERSON.load(Ordering::Relaxed) && THIRD_PERSON_ORBIT.load(Ordering::Relaxed) {
        POSE.try_lock().ok().map(|t| t.orbit_radius_m)
    } else {
        None
    };
    let target_view = build_target_view(&snap.rendered_view, dyaw, dpitch, orbit_r);
    let matrices = build_matrix_pair(&target_view, &snap.rendered_view);

    if !eng.native_tried {
        eng.native_tried = true;
        eng.native = NativeCompute::new(&host.device).ok();
    }
    let target_to_prev = snap
        .prev_view
        .map(|pv| to_f32_16(&target_view.clip_to_clip_of(&pv)))
        .unwrap_or([0.0; 16]);
    let mut flags = 0u32;
    if snap.depth_inverted {
        flags |= 1;
    }
    if eng.prev_valid && snap.prev_view.is_some() {
        flags |= 2;
    }
    if DEBUG_VIS.load(Ordering::Relaxed) {
        flags |= 4;
    }
    eng.seed = eng.seed.wrapping_add(257);
    let cb = WarpCb {
        target_to_rendered: matrices[..16].try_into().unwrap(),
        rendered_to_target: matrices[16..32].try_into().unwrap(),
        target_to_prev,
        out_width: snap.out_size[0],
        out_height: snap.out_size[1],
        depth_width: snap.depth_size[0],
        depth_height: snap.depth_size[1],
        near_plane: snap.rendered_view.near,
        far_plane: snap.rendered_view.far,
        near_mask_m: if FIRST_PERSON.load(Ordering::Relaxed) {
            f32::from_bits(NEAR_MASK_M_BITS.load(Ordering::Relaxed))
        } else {
            0.0
        },
        seed: eng.seed,
        flags,
        _pad: [0; 3],
    };

    unsafe {
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    let use_scatter = orbit_r.is_some() || turn_deg >= 2.0;
    let ran = eng.native.as_mut().is_some_and(|n| {
        n.dispatch(
            &host.device,
            list,
            &snap.hudless,
            &snap.depth,
            &prev_hudless,
            &output,
            snap.color_fmt,
            snap.depth_fmt,
            &cb,
            use_scatter,
        )
    });
    unsafe {
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    if ran {
        snap.last_presented_yaw = live_yaw;
        snap.last_presented_pitch = live_pitch;
        ASYNC_EXTRA_FRAMES.fetch_add(1, Ordering::Relaxed);
        LAST_WARP_DEG_X100.store((turn_deg * 100.0).round() as u32, Ordering::Relaxed);
        Some(output)
    } else {
        None
    }
}

/// Spawns the lightweight background Asynchronous Reprojection worker once when
/// `Mode::AsyncReprojection` is enabled.
fn ensure_async_thread() {
    if ASYNC_THREAD_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-reproj".to_owned())
        .spawn(async_reproj_loop);
}

fn async_reproj_loop() {
    loop {
        if mode() != Mode::AsyncReprojection {
            std::thread::sleep(Duration::from_millis(25));
            continue;
        }
        let hz = ASYNC_HZ.load(Ordering::Relaxed).clamp(30, 360);
        let interval = Duration::from_micros(1_000_000 / u64::from(hz));
        std::thread::sleep(interval);

        if look_locked() || crate::dlssfg::is_running() || crate::xefg::presents() {
            continue;
        }
        let Some(host) = crate::host::host() else { continue };
        // Never queue more than 1 async reprojected frame in flight.
        let pending = ASYNC_IN_FLIGHT_SUBMISSION.load(Ordering::Acquire);
        if pending != 0 && crate::host::finished() < pending {
            continue;
        }
        let now = now_ns();
        let delay_ns = (f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)) as f64 * 1_000_000.0) as u64;
        let (live_yaw, live_pitch) = {
            let Ok(tracker) = POSE.try_lock() else { continue };
            tracker.live_pose_at(now.saturating_sub(delay_ns))
        };

        let Ok(mut guard) = async_snap_mutex().try_lock() else { continue };
        let Some(snap) = guard.as_mut() else { continue };
        // Skip stale snapshots (>120 ms old, e.g. loading / paused) or stationary camera (<0.08 deg).
        if now.saturating_sub(snap.captured_ns) > 120_000_000 {
            continue;
        }
        let d_yaw = live_yaw - snap.last_presented_yaw;
        let d_pitch = live_pitch - snap.last_presented_pitch;
        let moved_deg = (d_yaw * d_yaw + d_pitch * d_pitch).sqrt().to_degrees();
        if moved_deg < 0.08 {
            continue;
        }

        if let Some(flown) = host.try_present_async_reprojected(snap, live_yaw, live_pitch) {
            ASYNC_IN_FLIGHT_SUBMISSION.store(flown, Ordering::Release);
        }
    }
}

// ============================================================================
// 6. Unit Tests (Geometry, Signs, 3P Orbit, Stick Calibration, HLSL Compile)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_view(pos: [f64; 3], yaw: f64, pitch: f64, depth_inverted: bool) -> View {
        // Z-up RAGE-like camera looking along +Y at yaw=0, right=+X, up=+Z, back=-Y.
        let base_right = [1.0, 0.0, 0.0];
        let base_up = [0.0, 0.0, 1.0];
        let base_back = [0.0, -1.0, 0.0];
        let to_world = [
            [base_right[0], base_right[1], base_right[2], 0.0],
            [base_up[0], base_up[1], base_up[2], 0.0],
            [base_back[0], base_back[1], base_back[2], 0.0],
            [pos[0], pos[1], pos[2], 1.0],
        ];
        let from_world = [
            [base_right[0], base_up[0], base_back[0], 0.0],
            [base_right[1], base_up[1], base_back[1], 0.0],
            [base_right[2], base_up[2], base_back[2], 0.0],
            [-dot3(pos, base_right), -dot3(pos, base_up), -dot3(pos, base_back), 1.0],
        ];
        let near = 0.1f64;
        let far = 1000.0f64;
        let fov = 60.0f64.to_radians();
        let aspect = 16.0 / 9.0;
        let sx = 1.0 / ((fov / 2.0).tan() * aspect);
        let sy = 1.0 / (fov / 2.0).tan();
        let (a, b) = if depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [
            [1.0 / sx, 0.0, 0.0, 0.0],
            [0.0, 1.0 / sy, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / b],
            [0.0, 0.0, -1.0, a / b],
        ];
        let base = View {
            to_world,
            from_world,
            to_clip,
            from_clip,
            near: near as f32,
            far: far as f32,
            fov: fov as f32,
            aspect: aspect as f32,
        };
        if yaw == 0.0 && pitch == 0.0 {
            base
        } else {
            build_target_view(&base, yaw, pitch, None)
        }
    }

    fn mul_vec4(v: [f32; 4], m: &[f32; 16]) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            out[c] = v[0] * m[c] + v[1] * m[4 + c] + v[2] * m[8 + c] + v[3] * m[12 + c];
        }
        out
    }

    #[test]
    fn identity_warp_produces_exact_identity_matrices() {
        let v = test_view([10.0, 20.0, 5.0], 0.0, 0.0, true);
        let t = build_target_view(&v, 0.0, 0.0, None);
        let pair = build_matrix_pair(&t, &v);
        for r in 0..4 {
            for c in 0..4 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((pair[r * 4 + c] - expected).abs() < 1e-5, "M[{r},{c}]={}", pair[r * 4 + c]);
                assert!((pair[16 + r * 4 + c] - expected).abs() < 1e-5, "invM[{r},{c}]={}", pair[16 + r * 4 + c]);
            }
        }
    }

    #[test]
    fn turning_right_shifts_world_left_and_looking_up_shifts_world_down() {
        let rendered = test_view([0.0, 0.0, 1.7], 0.0, 0.0, true);
        // Turn right by +5 degrees: a rendered center pixel (ndc 0,0) should land on screen LEFT (ndc.x < 0) in target!
        let turned_right = build_target_view(&rendered, 5.0f64.to_radians(), 0.0, None);
        let pair_r = build_matrix_pair(&turned_right, &rendered);
        let inv_m: [f32; 16] = pair_r[16..32].try_into().unwrap();
        let dst = mul_vec4([0.0, 0.0, 0.01, 1.0], &inv_m);
        let dst_ndc_x = dst[0] / dst[3];
        assert!(dst_ndc_x < -0.05, "turning right must shift rendered center left, got ndc.x={dst_ndc_x}");

        // Pitch up by +5 degrees: a rendered center pixel should land BELOW center (ndc.y < 0) in target!
        let pitched_up = build_target_view(&rendered, 0.0, 5.0f64.to_radians(), None);
        let pair_u = build_matrix_pair(&pitched_up, &rendered);
        let inv_u: [f32; 16] = pair_u[16..32].try_into().unwrap();
        let dst_u = mul_vec4([0.0, 0.0, 0.01, 1.0], &inv_u);
        let dst_ndc_y = dst_u[1] / dst_u[3];
        assert!(dst_ndc_y < -0.05, "pitching up must shift rendered center down, got ndc.y={dst_ndc_y}");
    }

    #[test]
    fn third_person_orbit_keeps_character_pivot_fixed_and_radius_estimator_recovers_it() {
        let rendered = test_view([0.0, 0.0, 1.7], 0.0, 0.0, true);
        let orbit_r = 3.2;
        let target = build_target_view(&rendered, 6.0f64.to_radians(), 0.0, Some(orbit_r));
        // Pivot point at `(0, orbit_r, 1.7)` must remain at the exact same distance `orbit_r` along target forward!
        let f_t = [-target.to_world[2][0], -target.to_world[2][1], -target.to_world[2][2]];
        let p_t = [target.to_world[3][0], target.to_world[3][1], target.to_world[3][2]];
        let pivot_t = [p_t[0] + f_t[0] * orbit_r, p_t[1] + f_t[1] * orbit_r, p_t[2] + f_t[2] * orbit_r];
        assert!((pivot_t[0] - 0.0).abs() < 1e-6);
        assert!((pivot_t[1] - orbit_r).abs() < 1e-6);
        assert!((pivot_t[2] - 1.7).abs() < 1e-6);

        let est = estimate_orbit_radius(&rendered, &target).expect("orbit radius estimated");
        assert!((est - orbit_r).abs() < 0.05, "expected ~{orbit_r}, got {est}");
    }

    #[test]
    fn soft_clamp_is_linear_below_knee_and_bounded_above() {
        assert!((soft_clamp(5.0, 10.0) - 5.0).abs() < 1e-9);
        assert!((soft_clamp(-7.0, 10.0) - (-7.0)).abs() < 1e-9);
        let huge = soft_clamp(100.0, 10.0);
        assert!(huge > 7.5 && huge < 10.0, "soft_clamp(100,10)={huge}");
        assert_eq!(soft_clamp(-100.0, 10.0), -huge);
    }

    #[test]
    fn pose_tracker_calibrates_controller_gain_and_detects_cutscene_cuts() {
        let mut tracker = PoseTracker::new();
        let v0 = test_view([0.0, 0.0, 1.7], 0.0, 0.0, true);
        assert!(tracker.observe_rendered_view(&v0, 1_000_000));
        // Simulate 16 ms full-right stick with true game gain of 3.0 rad/s -> 0.048 rad turn.
        tracker.stick_integ_yaw = 0.016;
        let v1 = test_view([0.0, 0.0, 1.7], 0.048, 0.0, true);
        assert!(tracker.observe_rendered_view(&v1, 17_000_000));
        assert!(tracker.stick_gain_yaw > 2.2, "gain should move upward toward 3.0, got {}", tracker.stick_gain_yaw);

        // Teleport 20 m -> cutscene cut detected (`false`).
        let v_cut = test_view([20.0, 0.0, 1.7], 0.048, 0.0, true);
        assert!(!tracker.observe_rendered_view(&v_cut, 33_000_000));
    }

    #[test]
    fn mode_parser_handles_all_aliases_and_defaults_off() {
        assert_eq!(Mode::parse("off"), Some(Mode::Off));
        assert_eq!(Mode::parse("auto"), Some(Mode::Auto));
        assert_eq!(Mode::parse("reflex2"), Some(Mode::Nvidia));
        assert_eq!(Mode::parse("native"), Some(Mode::Native));
        assert_eq!(Mode::parse("async"), Some(Mode::AsyncReprojection));
        assert_eq!(Mode::parse("nonsense"), None);
    }

    #[test]
    fn all_frame_warp_hlsl_compute_shaders_compile() {
        for entry in [c"cs_warp_gather", c"cs_scatter_depth", c"cs_resolve_scatter"] {
            let bc = compile_cs(entry).expect("HLSL compute shader compiles cleanly");
            assert!(bc.len() > 64, "compiled bytecode too small for {}", entry.to_string_lossy());
        }
    }

    #[test]
    #[ignore = "requires a hardware D3D12 GPU; run with -- --ignored --nocapture"]
    fn gpu_benchmark_frame_warp_overhead_and_accuracy() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        let (w, h) = (2560u32, 1440u32);
        let mut dev_opt: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev_opt) }.expect("D3D12CreateDevice");
        let device = dev_opt.unwrap();

        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&qdesc) }.expect("queue");
        let freq = unsafe { queue.GetTimestampFrequency() }.expect("timestamp freq");
        let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.expect("alloc");
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) }.expect("list");
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("fence");
        let event = unsafe { CreateEventW(None, false, false, None) }.expect("event");

        let make_tex = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, init: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, init, None, &mut r) }.unwrap();
            r.unwrap()
        };

        let hudless = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let prev_hudless = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let depth = make_tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let output = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );

        let mut compute = NativeCompute::new(&device).expect("NativeCompute::new");

        // Timestamp query heap for 2 passes x (start, end).
        let qh_desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 4, NodeMask: 0 };
        let mut qh_opt: Option<ID3D12QueryHeap> = None;
        unsafe { device.CreateQueryHeap(&qh_desc, &mut qh_opt) }.unwrap();
        let qh = qh_opt.unwrap();
        let rb_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let rb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut rb_opt: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(&rb_heap, D3D12_HEAP_FLAG_NONE, &rb_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb_opt)
        }
        .unwrap();
        let rb = rb_opt.unwrap();

        let rendered = test_view([0.0, 0.0, 1.7], 0.0, 0.0, true);
        let prev_v = test_view([0.0, 0.0, 1.7], -1.0f64.to_radians(), 0.0, true);
        let target_small = build_target_view(&rendered, 1.5f64.to_radians(), -0.5f64.to_radians(), None);
        let target_large = build_target_view(&rendered, 5.0f64.to_radians(), -1.5f64.to_radians(), Some(2.8));

        let m_small = build_matrix_pair(&target_small, &rendered);
        let m_large = build_matrix_pair(&target_large, &rendered);

        let cb_small = WarpCb {
            target_to_rendered: m_small[..16].try_into().unwrap(),
            rendered_to_target: m_small[16..32].try_into().unwrap(),
            target_to_prev: to_f32_16(&target_small.clip_to_clip_of(&prev_v)),
            out_width: w,
            out_height: h,
            depth_width: w,
            depth_height: h,
            near_plane: 0.1,
            far_plane: 1000.0,
            near_mask_m: 0.65,
            seed: 257,
            flags: 1 | 2,
            _pad: [0; 3],
        };
        let cb_large = WarpCb {
            target_to_rendered: m_large[..16].try_into().unwrap(),
            rendered_to_target: m_large[16..32].try_into().unwrap(),
            target_to_prev: to_f32_16(&target_large.clip_to_clip_of(&prev_v)),
            out_width: w,
            out_height: h,
            depth_width: w,
            depth_height: h,
            near_plane: 0.1,
            far_plane: 1000.0,
            near_mask_m: 0.0,
            seed: 514,
            flags: 1 | 2,
            _pad: [0; 3],
        };

        const ITERS: u32 = 40;
        // Warmup 2 dispatches, then time 40 back-to-back Gather and 40 back-to-back Scatter+Resolve.
        assert!(compute.dispatch(&device, &list, &hudless, &depth, &prev_hudless, &output, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, &cb_small, false));
        assert!(compute.dispatch(&device, &list, &hudless, &depth, &prev_hudless, &output, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, &cb_large, true));

        unsafe { list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0) };
        for _ in 0..ITERS {
            assert!(compute.dispatch(&device, &list, &hudless, &depth, &prev_hudless, &output, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, &cb_small, false));
        }
        unsafe { list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 1) };

        unsafe { list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 2) };
        for _ in 0..ITERS {
            assert!(compute.dispatch(&device, &list, &hudless, &depth, &prev_hudless, &output, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, &cb_large, true));
        }
        unsafe {
            list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 3);
            list.ResolveQueryData(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, &rb, 0);
            list.Close().unwrap();
            let cl: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cl)]);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
        }

        let mut ptr: *mut c_void = std::ptr::null_mut();
        unsafe { rb.Map(0, None, Some(&mut ptr)) }.unwrap();
        let ts = unsafe { std::slice::from_raw_parts(ptr.cast::<u64>(), 4) };
        let gather_us = (ts[1].saturating_sub(ts[0]) as f64 * 1e6) / (freq as f64 * f64::from(ITERS));
        let scatter_us = (ts[3].saturating_sub(ts[2]) as f64 * 1e6) / (freq as f64 * f64::from(ITERS));
        println!(
            "FRAME_WARP_GPU_BENCH 2560x1440: gather={gather_us:.1} us ({:.3} ms) | scatter+resolve={scatter_us:.1} us ({:.3} ms) | nvngx_latewarp_dll={:?}",
            gather_us / 1000.0,
            scatter_us / 1000.0,
            latewarp_dll_path()
        );
        assert!(gather_us > 0.0 && gather_us < 5000.0, "unexpected gather time {gather_us} us");
        assert!(scatter_us > 0.0 && scatter_us < 10000.0, "unexpected scatter time {scatter_us} us");
    }
}
