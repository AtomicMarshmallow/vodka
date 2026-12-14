//! Host pads through SDL3's gamepad API: XInput's pads, and those XInput
//! does not see, the DualShock 4 and the DualSense over USB and Bluetooth.
//! `SDL3.dll` is loaded at run time from the folder `LARP_SDL_PATH` names,
//! else from beside the executable; without it, or when SDL's gamepads do
//! not start, the pads come from XInput (`super::host`). The keyboard is
//! read as with XInput (`host::keys`).
//!
//! One thread owns SDL. It starts it, then every [`TICK`] updates the pads,
//! opens those that came and closes those that went, writes each slot's
//! state into a snapshot, and applies the motor speeds the title asked for
//! (to a DualSense in the PS5 build's reports, `dualsense`).
//! [`Sdl::pad`] reads the snapshot and never calls SDL. Pads take the lowest
//! free slot in the order SDL lists them (the order they connected); a slot
//! is free again when its pad goes. A pad beyond the slots gets one when
//! one is free.
//!
//! SDL has no packet number: the thread counts the changes of each pad's
//! state it sees, and that count stands in for XInput's in the counters and
//! the edge lines ([`super::Packets`]): it rises by more than one between
//! two polls when the pad changed more than once between them.
//!
//! SDL's video subsystem is not started, so SDL makes no window to show;
//! its joystick code makes message-only windows, which no enumeration of
//! windows lists.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::mpsc::{RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, TranslateMessage,
};

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, Motors, PADS, Packets, PadState,
    RIGHT, RIGHT_SHOULDER, RIGHT_STICK, Rumbler, Source, UP, VIEW, X, Y, dualsense, host, lock,
};
use super::touchpad::{self, TouchFrame, TouchPackets, TouchPoint, TouchpadMode, TouchpadTracker};

/// The thread's period. XInput is read at each poll (`super::POLL`, 8 ms);
/// a snapshot is at most this much older than SDL's state when a poll
/// reads it.
const TICK: Duration = Duration::from_millis(1);
/// How long the hub's start waits for SDL to start before it gives up on it.
const START_WAIT: Duration = Duration::from_secs(10);
/// SDL runs a rumble for a duration; the title, as XInput, sets a speed
/// that holds until the next. A speed is sent for this long and sent again
/// after [`RUMBLE_RESEND`] (SDL then only moves its end), so it holds until
/// the title changes it, and ends by itself should this thread stop.
const RUMBLE_HOLD_MS: u32 = 2000;
const RUMBLE_RESEND: Duration = Duration::from_secs(1);
/// A trigger at least this far down (of 32767) counts as down in the edge
/// lines: half way, as XInput's 128 of 255.
const TRIGGER_DOWN: i16 = 16384;

const SDL_INIT_GAMEPAD: u32 = 0x2000;
/// `SDL_JOYSTICK_CONNECTION_WIRELESS`.
const SDL_JOYSTICK_CONNECTION_WIRELESS: c_int = 2;

/// `SDL_GamepadButton` by position (south: Xbox A, PlayStation cross), and
/// our bit for it. Touchpad click (20) maps to `VIEW` alongside Back (4),
/// matching native PlayStation HID (`super::playstation`). Not given to the
/// title: guide, paddles, misc.
const BUTTONS: [(c_int, u32); 15] = [
    (0, A), // south
    (1, B), // east
    (2, X), // west
    (3, Y), // north
    (4, VIEW),
    (6, MENU), // start
    (7, LEFT_STICK),
    (8, RIGHT_STICK),
    (9, LEFT_SHOULDER),
    (10, RIGHT_SHOULDER),
    (11, UP),
    (12, DOWN),
    (13, LEFT),
    (14, RIGHT),
    (20, VIEW), // touchpad click
];
/// `SDL_GAMEPAD_BUTTON_BACK` (Xbox View, a DualSense's Create) and
/// `SDL_GAMEPAD_BUTTON_TOUCHPAD` (the touchpad's click), as [`Touch`] reads
/// them.
const BACK: c_int = 4;
const TOUCHPAD_CLICK: c_int = 20;
/// `SDL_GamepadAxis`: left x and y, right x and y, left and right trigger.
const AXES: usize = 6;

/// SDL's hints for a process that is not SDL's app, set before it starts
/// (`SDL_hints.h`).
const HINTS: [(&CStr, &CStr); 3] = [
    // SDL would set the system timer to 1 ms for the process: the title's
    // timing would then differ with SDL3.dll there or not.
    (c"SDL_TIMER_RESOLUTION", c"0"),
    // SDL would turn SIGINT and SIGTERM into a quit event nobody here reads
    // (documented for POSIX; set wherever).
    (c"SDL_NO_SIGNAL_HANDLERS", c"1"),
    // The pads are read whatever window has focus, as XInput reads them;
    // focus is the layer's to judge (the keyboard's).
    (c"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", c"1"),
];

/// Hints that keep SDL away from Sony's pads (its HIDAPI drivers and its
/// gamepad list), so the layer's own HID reader (`playstation.rs`) owns them:
/// only that reader sends the title's adaptive-trigger effects, light bar and
/// PS5 rumble. SDL would otherwise read them first and the HID reader would
/// stand aside (larpcity/larp's docs: "Not with SDL3.dll").
const PS_TO_HID_HINTS: [(&CStr, &CStr); 3] = [
    (c"SDL_JOYSTICK_HIDAPI_PS4", c"0"),
    (c"SDL_JOYSTICK_HIDAPI_PS5", c"0"),
    (
        c"SDL_GAMECONTROLLER_IGNORE_DEVICES",
        c"0x054C/0x05C4,0x054C/0x09CC,0x054C/0x0BA0,0x054C/0x0CE6,0x054C/0x0DF2",
    ),
];

/// The same for the DualShock 4 alone, when DualSenses are SDL's for the PS5
/// build's behaviour ([`super::dualsense_through_sdl`]): SDL's own DualSense
/// driver carries those reports (`dualsense`), and the HID reader leaves
/// DualSenses alone ([`owns_dualsense`]).
const DS4_TO_HID_HINTS: [(&CStr, &CStr); 2] = [
    (c"SDL_JOYSTICK_HIDAPI_PS4", c"0"),
    (c"SDL_GAMECONTROLLER_IGNORE_DEVICES", c"0x054C/0x05C4,0x054C/0x09CC,0x054C/0x0BA0"),
];

/// Set once SDL's gamepads run.
static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether DualSenses are SDL's, with the PS5 build's behaviour: SDL runs
/// and [`super::dualsense_through_sdl`]. The HID reader then opens none.
pub(super) fn owns_dualsense() -> bool {
    STARTED.load(std::sync::atomic::Ordering::Acquire) && super::dualsense_through_sdl()
}

/// Whether there is an `SDL3.dll` for [`Api::load`] to load: decided before
/// the title runs, when SDL has not started yet.
pub(super) fn dll_present() -> bool {
    Api::folder().is_ok_and(|folder| folder.join("SDL3.dll").is_file())
}

/// An explicit Native preference takes precedence over an inherited
/// LARP_DS_SDL=1. Otherwise keep SDL and disabled-reader overrides.
fn prefer_hid(mode: super::playstation::Mode, sdl_requested: bool) -> bool {
    use super::playstation::Mode;
    match mode {
        Mode::Native => true,
        Mode::Off => false,
        Mode::Auto | Mode::Both => !sdl_requested,
    }
}

fn ps_pads_to_hid() -> bool {
    prefer_hid(
        super::playstation::mode(),
        std::env::var("LARP_DS_SDL").is_ok_and(|v| v.trim() == "1"),
    )
}

type Gamepad = *mut c_void;
type Export = unsafe extern "system" fn() -> isize;

/// The SDL functions used, with their signatures from SDL 3.4's headers.
macro_rules! api {
    ($($field:ident: $name:literal => $ty:ty,)*) => {
        struct Api {
            $($field: $ty,)*
        }

        impl Api {
            fn bind(find: impl Fn(&CStr) -> Result<Export, String>) -> Result<Api, String> {
                Ok(Api {
                    $($field: {
                        let f = find($name)?;
                        // SAFETY: SDL's export of that name, of that signature.
                        unsafe { std::mem::transmute::<Export, $ty>(f) }
                    },)*
                })
            }
        }
    };
}

api! {
    get_version: c"SDL_GetVersion" => unsafe extern "C" fn() -> c_int,
    set_main_ready: c"SDL_SetMainReady" => unsafe extern "C" fn(),
    set_hint: c"SDL_SetHint" => unsafe extern "C" fn(*const c_char, *const c_char) -> bool,
    init: c"SDL_Init" => unsafe extern "C" fn(u32) -> bool,
    quit: c"SDL_Quit" => unsafe extern "C" fn(),
    get_error: c"SDL_GetError" => unsafe extern "C" fn() -> *const c_char,
    free: c"SDL_free" => unsafe extern "C" fn(*mut c_void),
    set_joystick_events_enabled: c"SDL_SetJoystickEventsEnabled" => unsafe extern "C" fn(bool),
    set_gamepad_events_enabled: c"SDL_SetGamepadEventsEnabled" => unsafe extern "C" fn(bool),
    update_gamepads: c"SDL_UpdateGamepads" => unsafe extern "C" fn(),
    get_gamepads: c"SDL_GetGamepads" => unsafe extern "C" fn(*mut c_int) -> *mut u32,
    open_gamepad: c"SDL_OpenGamepad" => unsafe extern "C" fn(u32) -> Gamepad,
    close_gamepad: c"SDL_CloseGamepad" => unsafe extern "C" fn(Gamepad),
    gamepad_connected: c"SDL_GamepadConnected" => unsafe extern "C" fn(Gamepad) -> bool,
    get_gamepad_name: c"SDL_GetGamepadName" => unsafe extern "C" fn(Gamepad) -> *const c_char,
    get_gamepad_button: c"SDL_GetGamepadButton" => unsafe extern "C" fn(Gamepad, c_int) -> bool,
    get_gamepad_axis: c"SDL_GetGamepadAxis" => unsafe extern "C" fn(Gamepad, c_int) -> i16,
    get_gamepad_touchpad_finger: c"SDL_GetGamepadTouchpadFinger"
        => unsafe extern "C" fn(Gamepad, c_int, c_int, *mut bool, *mut f32, *mut f32, *mut f32) -> bool,
    rumble_gamepad: c"SDL_RumbleGamepad" => unsafe extern "C" fn(Gamepad, u16, u16, u32) -> bool,
    get_real_gamepad_type: c"SDL_GetRealGamepadType" => unsafe extern "C" fn(Gamepad) -> c_int,
    get_gamepad_path: c"SDL_GetGamepadPath" => unsafe extern "C" fn(Gamepad) -> *const c_char,
    get_gamepad_connection_state: c"SDL_GetGamepadConnectionState" => unsafe extern "C" fn(Gamepad) -> c_int,
    send_gamepad_effect: c"SDL_SendGamepadEffect" => unsafe extern "C" fn(Gamepad, *const c_void, c_int) -> bool,
    hid_open_path: c"SDL_hid_open_path" => unsafe extern "C" fn(*const c_char) -> *mut c_void,
    hid_write: c"SDL_hid_write" => unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int,
    hid_close: c"SDL_hid_close" => unsafe extern "C" fn(*mut c_void) -> c_int,
}

impl Api {
    /// The folder `SDL3.dll` is loaded from: `LARP_SDL_PATH`, else the
    /// executable's.
    fn folder() -> Result<PathBuf, String> {
        Ok(match std::env::var_os("LARP_SDL_PATH").filter(|p| !p.is_empty()) {
            Some(folder) => PathBuf::from(folder),
            None => std::env::current_exe()
                .map_err(|e| format!("no SDL3.dll: the executable's folder is not known ({e})"))?
                .parent()
                .map(PathBuf::from)
                .unwrap_or_default(),
        })
    }

    /// `SDL3.dll` from `LARP_SDL_PATH`'s folder or the executable's, and its
    /// path.
    fn load() -> Result<(Api, PathBuf), String> {
        let path = Api::folder()?.join("SDL3.dll");
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            return Err(format!(
                "SDL3.dll not loaded from {} ({}; LARP_SDL_PATH names its folder)",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        let api = Api::bind(|name| {
            // SAFETY: a loaded module and a terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
                .ok_or_else(|| format!("{} has no {}", path.display(), name.to_string_lossy()))
        })?;
        Ok((api, path))
    }

    /// SDL's message for the last error on this thread.
    fn error(&self) -> String {
        // SAFETY: SDL's own string, valid until its next call on this thread.
        unsafe { text((self.get_error)()) }
    }

    /// The pads SDL lists now, in the order they connected; `None` when SDL
    /// fails to say.
    fn gamepads(&self) -> Option<Vec<u32>> {
        let mut count = 0;
        // SAFETY: room for the count.
        let list = unsafe { (self.get_gamepads)(&mut count) };
        if list.is_null() {
            return None;
        }
        // SAFETY: SDL's array of `count` ids, freed with SDL_free.
        let ids = unsafe { std::slice::from_raw_parts(list, count.max(0) as usize) }.to_vec();
        // SAFETY: as above.
        unsafe { (self.free)(list.cast()) };
        Some(ids)
    }
}

/// A C string of SDL's, or "" for none.
///
/// # Safety
/// `s` is null or a terminated string.
unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        String::new()
    } else {
        // SAFETY: the caller's.
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

fn is_playstation_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("dualsense")
        || lower.contains("dualshock")
        || lower.contains("playstation")
        || lower.contains("ps5")
        || lower.contains("ps4")
        || lower.contains("sony")
}

/// A slot's pad as the poll reads it.
#[derive(Clone, Copy)]
struct Snapshot {
    id: u32,
    state: PadState,
    /// What is down, in [`Packets`]' layout.
    down: u32,
    /// The changes of the slot's state the thread has seen.
    changes: u32,
    /// Whether this pad is a PlayStation controller (DualSense / DualShock 4).
    is_playstation: bool,
}

/// Between the thread and the source.
struct Shared {
    pads: Mutex<[Option<Snapshot>; PADS]>,
    /// The motor speeds the title asked for last per slot (low, high) that
    /// the thread has not sent yet.
    rumble: Mutex<[Option<Motors>; PADS]>,
}

/// The source: SDL's pads, the keyboard as with XInput.
pub(super) struct Sdl {
    shared: Arc<Shared>,
    packets: Packets,
}

impl Source for Sdl {
    fn pad(&mut self, slot: usize) -> Option<(PadState, u32)> {
        let Some(pad) = lock(&self.shared.pads)[slot] else {
            self.packets.gone(slot);
            return None;
        };
        self.packets.read(slot, pad.changes, pad.down);
        Some((pad.state, pad.id))
    }

    fn pad_is_playstation(&self, slot: usize) -> bool {
        lock(&self.shared.pads)[slot].is_some_and(|p| p.is_playstation)
    }

    fn keys(&mut self) -> Vec<KeyState> {
        host::keys()
    }

    /// Leaves the speeds for the thread, which owns SDL.
    fn rumbler(&self) -> Rumbler {
        let shared = self.shared.clone();
        Box::new(move |slot, request| lock(&shared.rumble)[slot] = Some(request))
    }
}

/// Starts SDL on a thread of its own and, once its gamepads run and the pads
/// there are open, the source over them; why not, when it does not start.
pub(super) fn start() -> Result<Box<dyn Source>, String> {
    let shared = Arc::new(Shared {
        pads: Mutex::new([None; PADS]),
        rumble: Mutex::new([None; PADS]),
    });
    // Unbuffered: a thread that starts after the wait gave up finds no one
    // to tell, and stops SDL.
    let (ready, started) = std::sync::mpsc::sync_channel(0);
    let theirs = shared.clone();
    std::thread::spawn(move || {
        larp_tracy::thread_name("gameinput: sdl");
        run(ready, &theirs);
    });
    match started.recv_timeout(START_WAIT) {
        Ok(Ok(what)) => {
            tracing::info!("host pads: from {what}");
            Ok(Box::new(Sdl {
                shared,
                packets: Packets::default(),
            }))
        }
        Ok(Err(why)) => Err(why),
        Err(RecvTimeoutError::Timeout) => Err(format!(
            "SDL's gamepads did not start within {} s",
            START_WAIT.as_secs()
        )),
        Err(RecvTimeoutError::Disconnected) => Err("SDL's thread ended before SDL started".into()),
    }
}

/// SDL loaded, its hints set and its gamepads started.
fn sdl() -> Result<(Api, String), String> {
    let (api, path) = Api::load()?;
    // SAFETY: SDL's functions, called on the one thread that calls SDL, with
    // terminated strings.
    unsafe {
        // SDL_Init refuses a process whose entry point is not SDL's without it.
        (api.set_main_ready)();
        for (name, value) in HINTS {
            (api.set_hint)(name.as_ptr(), value.as_ptr());
        }
        if ps_pads_to_hid() {
            let (hints, what): (&[(&CStr, &CStr)], &str) = if super::dualsense_through_sdl() {
                (
                    &DS4_TO_HID_HINTS,
                    "DualSense pads to SDL, with the PS5 build's triggers, light bar, rumble and haptics; DualShock 4 pads left to the HID reader",
                )
            } else {
                (
                    &PS_TO_HID_HINTS,
                    "PlayStation pads left to the HID reader (adaptive triggers, light bar, rumble). LARP_DS_SDL=1 selects SDL in Auto or Both mode only",
                )
            };
            for (name, value) in hints {
                (api.set_hint)(name.as_ptr(), value.as_ptr());
            }
            tracing::info!("host pads: {what}");
        }
        if !(api.init)(SDL_INIT_GAMEPAD) {
            let why = api.error();
            (api.quit)();
            return Err(format!("SDL's gamepads did not start: {why}"));
        }
        STARTED.store(true, std::sync::atomic::Ordering::Release);
        // Nothing reads SDL's events here: the state is read from the pads.
        (api.set_joystick_events_enabled)(false);
        (api.set_gamepad_events_enabled)(false);
    }
    // SAFETY: as above.
    let version = unsafe { (api.get_version)() };
    let what = format!(
        "SDL {}.{}.{} ({})",
        version / 1_000_000,
        version / 1000 % 1000,
        version % 1000,
        path.display()
    );
    Ok((api, what))
}

/// A pad SDL opened, in a slot.
struct Pad {
    id: u32,
    gamepad: Gamepad,
    name: String,
    raw: Raw,
    /// The speeds being held, and when they were last sent.
    rumble: Option<(Motors, Instant)>,
    /// A DualSense's reports, which carry its motors (`dualsense`).
    dualsense: Option<DualSense>,
}

/// A DualSense's motor levels as the title asked last, its reports, and its
/// HID path. The levels are read through [`Motors::speeds`], as for any
/// other pad, so the in-game Vibration & Haptics Strength at 0 stops them.
struct DualSense {
    motors: Motors,
    output: dualsense::Output,
    path: Option<CString>,
    touch: Touch,
}

/// VODKA's touchpad gestures (`super::touchpad`, `LARP_DS_TOUCHPAD`) for a
/// DualSense on SDL, as the HID reader gives them: a swipe is a short D-pad
/// press, and with `split` a click on the right half is Menu. SDL gives the
/// pad's two touch points (0 to 1 across and down, from the top left); they
/// go to the HID reader's own tracker in its 1920 x 1080.
#[derive(Default)]
struct Touch {
    tracker: TouchpadTracker,
    /// The contact number of each touch point now down, `None` when up. A
    /// new touch gets a new number, as the pad numbers its contacts.
    contacts: [Option<u8>; 2],
    next: u8,
    /// A swipe's D-pad bit and until when it is held.
    pulse: Option<(u32, Instant)>,
}

/// A touch point as SDL gives it: down, and where (0 to 1).
type Finger = Option<(f32, f32)>;

impl Touch {
    /// Reads the touch points and applies the gestures to `raw`'s buttons.
    fn read(&mut self, api: &Api, gamepad: Gamepad, raw: &mut Raw) {
        let mode = touchpad::mode();
        if mode == TouchpadMode::Off {
            return;
        }
        let fingers: [Finger; 2] = std::array::from_fn(|finger| {
            let (mut down, mut x, mut y, mut pressure) = (false, 0.0, 0.0, 0.0);
            // SAFETY: an open gamepad, its first touchpad, and our outputs.
            let read = unsafe {
                (api.get_gamepad_touchpad_finger)(gamepad, 0, finger as c_int, &mut down, &mut x, &mut y, &mut pressure)
            };
            (read && down).then_some((x, y))
        });
        // SAFETY: an open gamepad and SDL's button numbers.
        let (clicked, create) = unsafe {
            (
                (api.get_gamepad_button)(gamepad, TOUCHPAD_CLICK),
                (api.get_gamepad_button)(gamepad, BACK),
            )
        };
        let map_open = crate::mouselook::map_active();
        raw.buttons = self.step(mode, fingers, clicked, create, map_open, raw.buttons, Instant::now());
    }

    /// One read: the tracker's output applied to `buttons`, the swipe's
    /// D-pad press held for [`touchpad::PULSE_DURATION`].
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        mode: TouchpadMode,
        fingers: [Finger; 2],
        clicked: bool,
        create: bool,
        map_open: bool,
        mut buttons: u32,
        now: Instant,
    ) -> u32 {
        let mut frame = TouchFrame {
            width: touchpad::DS_WIDTH,
            height: touchpad::DS_HEIGHT,
            points: [None; 2],
        };
        let at = |v: f32, size: u16| (v.clamp(0.0, 1.0) * f32::from(size - 1)).round() as u16;
        for (slot, finger) in fingers.into_iter().enumerate() {
            let Some((x, y)) = finger else {
                self.contacts[slot] = None;
                continue;
            };
            let id = *self.contacts[slot].get_or_insert_with(|| {
                self.next = self.next.wrapping_add(1) & 0x7f;
                self.next
            });
            frame.points[slot] = Some(TouchPoint {
                id,
                x: at(x, frame.width),
                y: at(y, frame.height),
            });
        }
        let out = self.tracker.update(mode, &TouchPackets::one(frame), clicked, map_open, false, now);
        if out.click_as_menu {
            // As the HID reader's `apply_split_click`: Menu, and View only
            // while Create is held too.
            if !create {
                buttons &= !VIEW;
            }
            buttons |= MENU;
        }
        if out.clear_pulse {
            self.pulse = None;
        }
        if out.pulse_buttons != 0 {
            self.pulse = Some((out.pulse_buttons, now + touchpad::PULSE_DURATION));
        }
        match self.pulse {
            Some((bits, until)) if now < until => buttons | bits,
            Some(_) => {
                self.pulse = None;
                buttons
            }
            None => buttons,
        }
    }
}

/// A pad's state as SDL gives it: our button bits, the axes.
#[derive(Clone, Copy, Default, PartialEq)]
struct Raw {
    buttons: u32,
    axes: [i16; AXES],
}

fn buttons_from(mut pressed: impl FnMut(c_int) -> bool) -> u32 {
    BUTTONS
        .iter()
        .filter(|&&(button, _)| pressed(button))
        .fold(0, |all, (_, bit)| all | bit)
}

impl Raw {
    fn read(api: &Api, gamepad: Gamepad) -> Raw {
        // SAFETY: an open gamepad and SDL's button and axis numbers.
        unsafe {
            Raw {
                buttons: buttons_from(|button| (api.get_gamepad_button)(gamepad, button)),
                axes: std::array::from_fn(|axis| (api.get_gamepad_axis)(gamepad, axis as c_int)),
            }
        }
    }

    /// Raw values, no dead zone, as XInput's (`host::convert`): sticks -1
    /// to 1 with up positive (SDL's y is positive down), triggers 0 to 1.
    fn state(&self) -> PadState {
        let [
            left_x,
            left_y,
            right_x,
            right_y,
            left_trigger,
            right_trigger,
        ] = self.axes.map(f32::from);
        let stick = |v: f32| (v / 32767.0).clamp(-1.0, 1.0);
        let trigger = |v: f32| (v / 32767.0).clamp(0.0, 1.0);
        PadState {
            buttons: self.buttons,
            left_trigger: trigger(left_trigger),
            right_trigger: trigger(right_trigger),
            left_x: stick(left_x),
            left_y: stick(-left_y),
            right_x: stick(right_x),
            right_y: stick(-right_y),
        }
    }

    /// What is down, in [`Packets`]' layout: XInput's button bits, the
    /// triggers past half way above them.
    fn down(&self) -> u32 {
        u32::from(host::xinput_buttons(self.buttons))
            | u32::from(self.axes[4] >= TRIGGER_DOWN) << 16
            | u32::from(self.axes[5] >= TRIGGER_DOWN) << 17
    }
}

/// What the thread keeps across ticks.
struct Thread<'a> {
    api: Api,
    shared: &'a Shared,
    pads: [Option<Pad>; PADS],
    /// Per slot, the changes of its state seen, a pad coming counting as
    /// one: it only rises, whichever pad is in the slot.
    changes: [u32; PADS],
    /// Pads SDL did not open, not tried again while it lists them.
    refused: Vec<u32>,
    /// SDL refused a rumble (said once).
    rumble_refused: bool,
    /// SDL refused a DualSense report (said once).
    effect_refused: bool,
}

/// The thread that owns SDL: starts it, tells `ready` how it went, then
/// ticks for as long as the process runs.
fn run(ready: SyncSender<Result<String, String>>, shared: &Shared) {
    let (api, what) = match sdl() {
        Ok(started) => started,
        Err(why) => {
            let _ = ready.send(Err(why));
            return;
        }
    };
    let mut thread = Thread {
        api,
        shared,
        pads: [const { None }; PADS],
        changes: [0; PADS],
        refused: Vec::new(),
        rumble_refused: false,
        effect_refused: false,
    };
    // The first poll sees the pads there are.
    thread.tick();
    if ready.send(Ok(what)).is_err() {
        thread.stop();
        return;
    }
    loop {
        std::thread::sleep(TICK);
        thread.tick();
    }
}

impl Thread<'_> {
    fn tick(&mut self) {
        pump();
        // SAFETY: SDL's call, on its thread.
        unsafe { (self.api.update_gamepads)() };
        self.plug();
        self.read();
        self.rumble();
    }

    /// Closes the pads that went, opens those that came.
    fn plug(&mut self) {
        let Some(listed) = self.api.gamepads() else {
            return;
        };
        for slot in 0..PADS {
            let Some(pad) = &self.pads[slot] else {
                continue;
            };
            // SAFETY: an open gamepad.
            if listed.contains(&pad.id) && unsafe { (self.api.gamepad_connected)(pad.gamepad) } {
                continue;
            }
            tracing::info!(slot, "host pads: disconnected: {}", pad.name);
            if let Some(ds) = &pad.dualsense {
                dualsense::closed(ds.path.as_ref());
            }
            // SAFETY: an open gamepad, closed once.
            unsafe { (self.api.close_gamepad)(pad.gamepad) };
            self.pads[slot] = None;
            lock(&self.shared.pads)[slot] = None;
        }
        self.refused.retain(|id| listed.contains(id));
        for id in listed {
            if self.refused.contains(&id) || self.pads.iter().flatten().any(|p| p.id == id) {
                continue;
            }
            let Some(slot) = self.pads.iter().position(Option::is_none) else {
                return;
            };
            // SAFETY: an id SDL listed.
            let gamepad = unsafe { (self.api.open_gamepad)(id) };
            if gamepad.is_null() {
                tracing::warn!(
                    id,
                    "host pads: SDL did not open a pad, it is left out: {}",
                    self.api.error()
                );
                self.refused.push(id);
                continue;
            }
            // SAFETY: an open gamepad; its name or null.
            let name = unsafe { text((self.api.get_gamepad_name)(gamepad)) };
            let is_playstation = is_playstation_name(&name);
            tracing::info!(slot, is_playstation, "host pads: connected: {name}");
            let dualsense = self.dualsense(gamepad);
            let raw = Raw::read(&self.api, gamepad);
            self.pads[slot] = Some(Pad {
                id,
                gamepad,
                name,
                raw,
                rumble: None,
                dualsense,
            });
            self.changes[slot] = self.changes[slot].wrapping_add(1);
            lock(&self.shared.pads)[slot] = Some(Snapshot {
                id,
                state: raw.state(),
                down: raw.down(),
                changes: self.changes[slot],
                is_playstation,
            });
        }
    }

    /// The open pads' states into the snapshot.
    fn read(&mut self) {
        let mut changed = [None; PADS];
        for (slot, pad) in self.pads.iter_mut().enumerate() {
            let Some(pad) = pad else {
                continue;
            };
            let mut raw = Raw::read(&self.api, pad.gamepad);
            if let Some(ds) = &mut pad.dualsense {
                ds.touch.read(&self.api, pad.gamepad, &mut raw);
            }
            if raw != pad.raw {
                pad.raw = raw;
                self.changes[slot] = self.changes[slot].wrapping_add(1);
                changed[slot] = Some(Snapshot {
                    id: pad.id,
                    state: raw.state(),
                    down: raw.down(),
                    changes: self.changes[slot],
                    is_playstation: is_playstation_name(&pad.name),
                });
            }
        }
        if changed.iter().any(Option::is_some) {
            let mut snapshot = lock(&self.shared.pads);
            for (slot, pad) in changed.into_iter().enumerate() {
                if pad.is_some() {
                    snapshot[slot] = pad;
                }
            }
        }
    }

    /// A DualSense's reports, for a pad SDL just opened that is one.
    fn dualsense(&self, gamepad: Gamepad) -> Option<DualSense> {
        // SAFETY: an open gamepad.
        if !super::dualsense_through_sdl() || unsafe { (self.api.get_real_gamepad_type)(gamepad) } != dualsense::SDL_PS5 {
            return None;
        }
        // SAFETY: as above; SDL's string or null, copied at once.
        let path = unsafe {
            let path = (self.api.get_gamepad_path)(gamepad);
            (!path.is_null()).then(|| CStr::from_ptr(path).to_owned())
        };
        // SAFETY: as above.
        let bluetooth = unsafe { (self.api.get_gamepad_connection_state)(gamepad) } == SDL_JOYSTICK_CONNECTION_WIRELESS;
        let hid = dualsense::Hid {
            open: self.api.hid_open_path,
            write: self.api.hid_write,
            close: self.api.hid_close,
        };
        dualsense::opened(hid, path.clone(), bluetooth);
        Some(DualSense {
            motors: Motors::default(),
            output: dualsense::Output::default(),
            path,
            touch: Touch::default(),
        })
    }

    /// Sends the speeds the title asked for, and again those held (a request
    /// for an empty slot is dropped, as XInput's fails); 0, 0 stops. A
    /// DualSense gets a report when its motors, triggers or light bar change.
    fn rumble(&mut self) {
        let asked = std::mem::take(&mut *lock(&self.shared.rumble));
        for (slot, pad) in self.pads.iter_mut().enumerate() {
            let Some(pad) = pad else {
                continue;
            };
            if let Some(ds) = &mut pad.dualsense {
                if let Some(motors) = asked[slot] {
                    ds.motors = motors;
                }
                let Some(report) = ds.output.next(ds.motors.speeds()) else {
                    continue;
                };
                // SAFETY: an open gamepad and our report.
                if unsafe { (self.api.send_gamepad_effect)(pad.gamepad, report.as_ptr().cast(), report.len() as c_int) } {
                    ds.output.delivered();
                } else {
                    ds.output.refused();
                    if !self.effect_refused {
                        self.effect_refused = true;
                        tracing::warn!(slot, "DualSense: SDL refused a report: {}", self.api.error());
                    }
                }
                continue;
            }
            let held = pad
                .rumble
                .filter(|(request, sent)| {
                    request.speeds() == (0, 0) || sent.elapsed() >= RUMBLE_RESEND
                })
                .map(|(request, _)| request);
            let Some(request) = asked[slot].or(held) else {
                continue;
            };
            let speeds @ (low, high) = request.speeds();
            let stop = speeds == (0, 0);
            // SAFETY: an open gamepad.
            let sent = unsafe {
                (self.api.rumble_gamepad)(
                    pad.gamepad,
                    low,
                    high,
                    if stop { 0 } else { RUMBLE_HOLD_MS },
                )
            };
            if !sent && !self.rumble_refused {
                self.rumble_refused = true;
                tracing::warn!(
                    slot,
                    "host pads: SDL refused a rumble, the pad stays still: {}",
                    self.api.error()
                );
            }
            pad.rumble = (!stop).then(|| (request, Instant::now()));
        }
    }

    /// Closes the pads and stops SDL.
    fn stop(&mut self) {
        for pad in self.pads.iter_mut().filter_map(Option::take) {
            if let Some(ds) = &pad.dualsense {
                dualsense::closed(ds.path.as_ref());
            }
            // SAFETY: an open gamepad, closed once.
            unsafe { (self.api.close_gamepad)(pad.gamepad) };
        }
        // SAFETY: SDL's call, on the thread that started it.
        unsafe { (self.api.quit)() };
    }
}

/// The messages of this thread's windows: any window SDL made on it gets
/// them here, as an app's event loop would give them.
fn pump() {
    // SAFETY: room for a message; a message taken is handed on as is.
    unsafe {
        let mut message: MSG = std::mem::zeroed();
        while PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_native_wins_over_sdl_without_changing_other_modes() {
        use super::super::playstation::Mode;
        for sdl in [false, true] {
            assert!(prefer_hid(Mode::Native, sdl));
            assert!(!prefer_hid(Mode::Off, sdl));
            assert_eq!(prefer_hid(Mode::Auto, sdl), !sdl);
            assert_eq!(prefer_hid(Mode::Both, sdl), !sdl);
        }
    }

    #[test]
    fn touchpad_click_and_back_both_map_to_view() {
        const SDL_GAMEPAD_BUTTON_BACK: c_int = 4;
        const SDL_GAMEPAD_BUTTON_TOUCHPAD: c_int = 20;

        assert_eq!(buttons_from(|b| b == SDL_GAMEPAD_BUTTON_TOUCHPAD), VIEW);
        assert_eq!(buttons_from(|b| b == SDL_GAMEPAD_BUTTON_BACK), VIEW);
        assert_eq!(
            buttons_from(|b| b == SDL_GAMEPAD_BUTTON_TOUCHPAD || b == SDL_GAMEPAD_BUTTON_BACK),
            VIEW
        );

        let raw = Raw {
            buttons: buttons_from(|b| b == SDL_GAMEPAD_BUTTON_TOUCHPAD),
            axes: [0; AXES],
        };
        assert_eq!(raw.state().buttons, VIEW);
        // XINPUT_GAMEPAD_BACK (0x0020) is reflected in edge-line `down()`.
        assert_eq!(raw.down(), 0x0020);
    }

    #[test]
    fn unmapped_sdl_buttons_do_not_leak_bits() {
        // Guide (5), Misc1 (15), Paddles (16..=19), Misc2+ (21..=25).
        assert_eq!(buttons_from(|b| matches!(b, 5 | 15..=19 | 21..=25)), 0);
        assert_eq!(buttons_from(|b| b == 0 || b == 6 || b == 20), A | MENU | VIEW);
    }

    /// A DualSense on SDL gets the HID reader's swipes: a right swipe is a
    /// D-pad Right press held for the pulse, then let go; lifting and
    /// touching again starts a new swipe.
    #[test]
    fn a_touchpad_swipe_on_sdl_presses_the_d_pad_for_the_pulse() {
        let mut touch = Touch::default();
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let step = |touch: &mut Touch, finger: Finger, at| {
            touch.step(TouchpadMode::Full, [finger, None], false, false, false, A, at)
        };
        assert_eq!(step(&mut touch, Some((0.2, 0.5)), ms(0)), A);
        assert_eq!(step(&mut touch, Some((0.4, 0.5)), ms(30)), A);
        assert_eq!(step(&mut touch, Some((0.6, 0.5)), ms(60)), A | RIGHT);
        // Held for the pulse, whatever the finger does.
        assert_eq!(step(&mut touch, Some((0.7, 0.5)), ms(100)), A | RIGHT);
        assert_eq!(step(&mut touch, None, ms(130)), A | RIGHT);
        let end = 60 + touchpad::PULSE_DURATION.as_millis() as u64;
        assert_eq!(step(&mut touch, None, ms(end)), A);
        // A new touch, after the cooldown, swipes again: up this time.
        assert_eq!(step(&mut touch, Some((0.5, 0.8)), ms(400)), A);
        assert_eq!(step(&mut touch, Some((0.5, 0.3)), ms(450)), A | UP);
        // No swipes with the map open.
        let mut touch = Touch::default();
        let map = |touch: &mut Touch, x, at| {
            touch.step(TouchpadMode::Full, [Some((x, 0.5)), None], false, false, true, 0, at)
        };
        assert_eq!(map(&mut touch, 0.2, ms(0)), 0);
        assert_eq!(map(&mut touch, 0.8, ms(60)), 0);
    }

    /// `LARP_DS_TOUCHPAD=split`: a click on the right half is Menu, on the
    /// left half View, and Create held keeps View, as on the HID reader.
    #[test]
    fn a_split_touchpad_click_on_sdl_is_menu_on_the_right_half() {
        let click = |x: f32, create: bool| {
            let mut touch = Touch::default();
            let now = Instant::now();
            // What SDL reads: the click is View, Create too.
            let buttons = VIEW;
            let finger = Some((x, 0.5));
            touch.step(TouchpadMode::Split, [finger, None], false, create, false, 0, now);
            touch.step(TouchpadMode::Split, [finger, None], true, create, false, buttons, now)
        };
        assert_eq!(click(0.8, false), MENU);
        assert_eq!(click(0.8, true), VIEW | MENU);
        assert_eq!(click(0.2, false), VIEW);
        // Without split the click stays View.
        let mut touch = Touch::default();
        let now = Instant::now();
        assert_eq!(touch.step(TouchpadMode::Full, [Some((0.8, 0.5)), None], true, false, false, VIEW, now), VIEW);
    }
}
