//! The Adaptive Speed Limiter, as the PS5 build has it.
//!
//! Both builds' driving routine (PS5 `0x370cd00`, Xbox `0x14381fd30`) ends
//! the same way: the vehicle's navigation component holds a target speed
//! (+0x460 PS5, +0x470 Xbox), set from the road while the player's
//! "limit speed" control flag (0x20) is on, and the title's speed
//! controller (`0x64e920` / `0x1454155c0`) caps the gas to it and adds
//! brake above it. What only the PS5 has is the gate that turns the flag
//! on (`0x370ce19`..`0x370cee1`); at that point the Xbox build calls the
//! gate's kill-switch lookup and drops its answer, then stamps the
//! re-arm time (+0x114) as the PS5 does when the gate fails. The call is
//! redirected here ([`stub`]), and the gate runs as on the PS5:
//!
//! - the setting: the menu's Adaptive Speed Limiter (+0x27c of the PS5's
//!   settings); here a DualSense being open, unless
//!   `LARP_DS_SPEED_LIMITER=0` ([`super::limiter_setting`]; the notch
//!   follows it, as on the PS5);
//! - the vehicle's driving object (+8 of the state) has its script flag
//!   +0x14d set; accelerate below 0.88 and no brake; state +0x28 clear;
//!   the vehicle's slot-18 component without bit 0x10 of +0x12; and the
//!   re-arm time clear (the title clears it 1750 ms after it was set);
//! - the kill switch: on the PS5, while the system its lookup names is
//!   active, the gate also needs two globals to differ; the Xbox build has
//!   no counterpart of them (nothing there writes or compares them), so
//!   the lookup is called, as the Xbox code does, and not held against it.
//!
//! When it passes, the flag goes on, the controls update runs, and the
//! PS5's output block for a frame with the limiter on (`0x370cee9`..,
//! `bl` = 1) sets the gas; the title then resumes at its target-speed cap
//! (`0x14381ff77`). When it fails, the Xbox code runs as it was (the stamp,
//! the controls update, the output block with `bl` = 0, which is the
//! Xbox's own).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// The kill-switch lookup's call in the Xbox driving routine, and where the
/// routine reaches its target-speed cap.
const CALL_SITE: usize = 0x381_fee6;
const CALL: [u8; 5] = [0xe8, 0xa5, 0x75, 0x78, 0x01];
const RESUME: usize = 0x381_ff77;
/// The title functions the PS5 gate and its output block call, in the Xbox
/// build (PS5 in brackets).
const KILL_SWITCH: usize = 0x4fa_7490; // 0x370dac0
const VEHICLE_SLOT_18: usize = 0x505_72a0; // 0x28bdb0
const SET_FLAG: usize = 0x1a7_b4d0; // 0x370ca00
const UPDATE_CONTROLS: usize = 0x2e1_6180; // 0x370d2f0
const DRIVER_CHECK: usize = 0x4fe_3840; // 0x73b180
const VEHICLE_CHECK: usize = 0x4eb_36c0; // 0xdf6560
const NAVIGATION: usize = 0x4db_7a10; // 0x174910

type Plain = extern "system" fn() -> u8;
type Lookup = extern "system" fn(u32) -> usize;
type SetFlag = extern "system" fn(usize, u32, u8);
type Update = extern "system" fn(usize);
type Check = extern "system" fn(usize, u8) -> u8;
type CheckId = extern "system" fn(u32, u8) -> u8;

static BASE: AtomicUsize = AtomicUsize::new(0);
/// `RESUME` in the image, for [`stub`].
static RESUME_AT: AtomicUsize = AtomicUsize::new(0);
/// For `LARP_DS_LOG`: whether the limiter held in the last driving frame,
/// the navigation target then (f32 bits), and the kill switch's answer.
static HELD: AtomicBool = AtomicBool::new(false);
static TARGET: AtomicU32 = AtomicU32::new(0);
static KILL: AtomicBool = AtomicBool::new(false);

/// What the driving routine holds where it is redirected, as [`stub`]
/// passes it.
#[repr(C)]
struct Frame {
    gas: *mut f32,
    brake: *mut f32,
    out: *mut f32,
    accelerate: f32,
    braking: f32,
}

/// Redirects the kill-switch call.
///
/// # Safety
/// The image of `crate::mouselook::BUILD` is mapped at `base` and no title
/// code runs yet.
pub(super) unsafe fn install(base: usize) -> Result<(), String> {
    BASE.store(base, Ordering::Release);
    RESUME_AT.store(base + RESUME, Ordering::Release);
    // SAFETY: the caller's; the call is compared first.
    unsafe { larp_loader::call_site(base + CALL_SITE, &CALL, stub as *const () as usize) }.map_err(|e| e.to_string())
}

/// The last frame's limiter state, the navigation target in m/s (`None`
/// while there is none) and the kill switch, for `LARP_DS_LOG`.
pub(super) fn state() -> (bool, Option<f32>, bool) {
    let target = f32::from_bits(TARGET.load(Ordering::Relaxed));
    (HELD.load(Ordering::Relaxed), (0.0..f32::MAX).contains(&target).then_some(target), KILL.load(Ordering::Relaxed))
}

fn at<T>(offset: usize) -> T {
    let address = BASE.load(Ordering::Acquire) + offset;
    // SAFETY: `T` is the type of the title function at `offset` (above).
    unsafe { std::mem::transmute_copy(&address) }
}

/// At the call: the state (rsi), the controls (rdi), the gas, brake and
/// output slots (r15, r14, rbx) and the accelerate and brake values (xmm7,
/// xmm6) go to [`gate`]. A frame it did not take returns to the routine,
/// as the call would; a frame it took leaves for the target-speed cap.
#[unsafe(naked)]
extern "system" fn stub() {
    core::arch::naked_asm!(
        "sub rsp, 0x48",
        "mov [rsp + 0x20], r15",
        "mov [rsp + 0x28], r14",
        "mov [rsp + 0x30], rbx",
        "movss [rsp + 0x38], xmm7",
        "movss [rsp + 0x3c], xmm6",
        "mov rcx, rsi",
        "mov rdx, rdi",
        "lea r8, [rsp + 0x20]",
        "call {gate}",
        "add rsp, 0x48",
        "test al, al",
        "jnz 2f",
        "ret",
        "2:",
        "add rsp, 8",
        "jmp qword ptr [rip + {resume}]",
        gate = sym gate,
        resume = sym RESUME_AT,
    )
}

/// The PS5 gate for one driving frame; true when it held and the frame is
/// done up to the target-speed cap.
extern "system" fn gate(state: usize, controls: usize, frame: *const Frame) -> u8 {
    // The call the Xbox code makes here, made as it was.
    let kill = at::<Plain>(KILL_SWITCH)() != 0;
    KILL.store(kill, Ordering::Relaxed);
    // SAFETY: the routine's own state, controls and slots, live for the
    // frame; the calls are the title's, on its thread, with the arguments
    // the PS5 code gives them.
    let held = unsafe { super::limiter_setting() && holds(state, &*frame) };
    HELD.store(held, Ordering::Relaxed);
    if !held {
        return 0;
    }
    // SAFETY: as above.
    unsafe {
        at::<SetFlag>(SET_FLAG)(controls, 0x20, 1);
        at::<Update>(UPDATE_CONTROLS)(controls);
        output(state, controls, &*frame);
    }
    1
}

/// The gate's conditions (PS5 `0x370ce19`..`0x370cecd`), with the target
/// noted for the log.
///
/// # Safety
/// As [`gate`].
unsafe fn holds(state: usize, frame: &Frame) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let driving = *((state + 8) as *const usize);
        if driving == 0 {
            return false;
        }
        let vehicle = *((driving + 8) as *const usize) & !0xf;
        if vehicle == 0 {
            return false;
        }
        let id = *((vehicle + 0x9c) as *const u32);
        let target = match at::<Lookup>(NAVIGATION)(id) {
            0 => f32::MAX,
            n => *((n + 0x470) as *const f32),
        };
        TARGET.store(target.to_bits(), Ordering::Relaxed);
        let slot = at::<Lookup>(VEHICLE_SLOT_18)(id);
        *((driving + 0x14d) as *const u8) == 1
            && pedals(frame.accelerate, frame.braking)
            && *((state + 0x28) as *const u8) == 0
            && (slot == 0 || *((slot + 0x12) as *const u8) & 0x10 == 0)
            && *((state + 0x114) as *const u32) == 0
    }
}

/// As compared there: brake at or below 0 and accelerate below 0.88 (a NaN
/// fails both).
fn pedals(accelerate: f32, braking: f32) -> bool {
    0.0 >= braking && 0.88 > accelerate
}

/// The PS5's output block for a frame with the limiter on (`0x370cee9`,
/// `bl` = 1): only while the controls hold a pedal state (+0x44), the gas
/// takes the controls' (bounded by the accelerate value where the driver
/// checks pass) and the brake is left as it is.
///
/// # Safety
/// As [`gate`].
unsafe fn output(state: usize, controls: usize, frame: &Frame) {
    // SAFETY: the caller's.
    unsafe {
        if *((controls + 0x44) as *const u8) != 1 {
            return;
        }
        let pedal = *((controls + 0x38) as *const f32);
        let flags = *((controls + 0x204) as *const u32);
        let gas = if flags & 0x20004 != 0 {
            pedal
        } else {
            let link = *((*((state + 8) as *const usize) + 8) as *const usize);
            let vehicle = link & !0xf;
            let bounded = at::<Check>(DRIVER_CHECK)(vehicle, 0) == 0
                || at::<CheckId>(VEHICLE_CHECK)(*((vehicle + 0x9c) as *const u32), 0) != 0;
            if bounded { lesser(frame.accelerate, pedal) } else { pedal }
        };
        *frame.gas = gas;
        *frame.out = *frame.brake;
    }
}

/// `vminss a, b`: `a` when below `b`, else `b` (also when either is NaN).
fn lesser(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pedals_as_compared() {
        assert!(pedals(0.7, 0.0));
        assert!(pedals(0.0, -0.1));
        assert!(!pedals(0.88, 0.0));
        assert!(!pedals(0.5, 0.01));
        assert!(!pedals(f32::NAN, 0.0));
        assert!(!pedals(0.5, f32::NAN));
    }

    #[test]
    fn lesser_is_vminss() {
        assert_eq!(lesser(0.3, 0.6), 0.3);
        assert_eq!(lesser(0.6, 0.3), 0.3);
        assert_eq!(lesser(f32::NAN, 0.3), 0.3);
        assert!(lesser(0.3, f32::NAN).is_nan());
    }

    #[test]
    fn call_reaches_the_kill_switch() {
        let rel = i32::from_le_bytes(CALL[1..].try_into().unwrap());
        assert_eq!((CALL_SITE + 5).wrapping_add_signed(rel as isize), KILL_SWITCH);
    }
}
