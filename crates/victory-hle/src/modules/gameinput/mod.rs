//! `gameinput.dll`: input devices from the host. Gamepads come from native
//! PS5 DualSense / DualSense Edge HID (wired USB, Pico 2 W `DS5Dongle`, and
//! Bluetooth `0x31`) and XInput (host slots 0-3); while none is connected, the
//! keyboard drives one stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is
//! a device of its own too. A poll thread turns host state into readings and
//! runs device and system-button callbacks.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod dualsense;
pub mod host;

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use victory_core::InputConfig;

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// System button mask (`GameInputSystemButtons`).
pub const SYSTEM_BUTTON_GUIDE: u32 = 0x1;
pub const SYSTEM_BUTTON_SHARE: u32 = 0x2;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
pub(crate) const MENU: u32 = 0x1;
pub(crate) const VIEW: u32 = 0x2;
pub(crate) const A: u32 = 0x4;
pub(crate) const B: u32 = 0x8;
pub(crate) const X: u32 = 0x10;
pub(crate) const Y: u32 = 0x20;
pub(crate) const UP: u32 = 0x40;
pub(crate) const DOWN: u32 = 0x80;
pub(crate) const LEFT: u32 = 0x100;
pub(crate) const RIGHT: u32 = 0x200;
pub(crate) const LEFT_SHOULDER: u32 = 0x400;
pub(crate) const RIGHT_SHOULDER: u32 = 0x800;
pub(crate) const LEFT_STICK: u32 = 0x1000;
pub(crate) const RIGHT_STICK: u32 = 0x2000;
pub(crate) const PADDLE_LEFT_1: u32 = 0x4000;
pub(crate) const PADDLE_RIGHT_1: u32 = 0x1_0000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
pub(crate) const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups (~2+ s at 250 Hz so slow
/// world frames or high-rate DualSense updates never hit `REFERENCE_TOO_OLD`).
const HISTORY: usize = 512;
const POLL: Duration = Duration::from_millis(4);

/// Analog sub-LSB thermal jitter threshold coalesced between consecutive readings.
const ANALOG_EPSILON: f32 = 0.002;

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PadState {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

impl PadState {
    /// True when `self` differs from `prev` by a button edge, an exact rest/full
    /// boundary transition, or an analog delta above `ANALOG_EPSILON`.
    fn meaningfully_changed(&self, prev: &Self) -> bool {
        if self.buttons != prev.buttons {
            return true;
        }
        let axis_changed = |a: f32, b: f32| {
            if a == b {
                return false;
            }
            let boundary = |v: f32| v == 0.0 || v.abs() == 1.0;
            boundary(a) != boundary(b) || (a - b).abs() >= ANALOG_EPSILON
        };
        axis_changed(self.left_trigger, prev.left_trigger)
            || axis_changed(self.right_trigger, prev.right_trigger)
            || axis_changed(self.left_x, prev.left_x)
            || axis_changed(self.left_y, prev.left_y)
            || axis_changed(self.right_x, prev.right_x)
            || axis_changed(self.right_y, prev.right_y)
    }
}

/// Battery telemetry (`IGameInputDevice::GetBatteryState`, vtable `0x28`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatteryState {
    pub status: i32,
    pub charge_rate: f32,
    pub remaining_capacity: f32,
    pub full_charge_capacity: f32,
}

impl BatteryState {
    pub const fn unknown() -> Self {
        Self {
            status: -1,
            charge_rate: 0.0,
            remaining_capacity: 0.0,
            full_charge_capacity: 0.0,
        }
    }
}

/// Combined pad frame produced by a host input backend.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PadReading {
    pub pad: PadState,
    pub battery: BatteryState,
    pub system_buttons: u32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeyState {
    pub scan_code: u32,
    pub code_point: u32,
    pub virtual_key: u8,
    pub dead_key: bool,
}

const _: () = assert!(
    size_of::<KeyState>() == 12 && size_of::<PadState>() == 28 && size_of::<BatteryState>() == 16
);

/// Host input, or a fake in tests.
pub trait Source: Send {
    fn begin_poll(&mut self) {}
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadReading>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Scripted keys (`VICTORY_KEYS`), independent of focus.
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        Vec::new()
    }
    /// Four motor levels (`0.0..=1.0`): low, high, left trigger, right trigger.
    fn rumble(&mut self, slot: usize, motors: [f32; 4]);
    /// The mouse, as `c` says to read it; nothing while the title's window
    /// lacks focus.
    fn mouse(&mut self, _c: &Controls) -> Mouse {
        Mouse::default()
    }
    /// Updates runtime input configuration.
    fn set_config(&mut self, _config: InputConfig) {}
}

/// The stand-in pad's functions as the controls file names them, in its
/// order: what each does on the pad, and its keys by default (two per
/// function: virtual keys, 0 for none; 0x01, 0x02, 0x04, 0x05 and 0x06 are
/// the mouse's left, right, middle and side buttons).
const FUNCTIONS: [(&str, Does, [u8; 2]); 24] = [
    ("menu", Does::Button(MENU), [0x1B, 0]),
    ("view", Does::Button(VIEW), [0x09, 0]),
    ("a", Does::Button(A), [0x0D, 0x20]),
    ("b", Does::Button(B), [0x08, 0]),
    ("x", Does::Button(X), [b'X', 0]),
    ("y", Does::Button(Y), [b'Y', 0]),
    ("up", Does::Button(UP), [0x26, 0]),
    ("down", Does::Button(DOWN), [0x28, 0]),
    ("left", Does::Button(LEFT), [0x25, 0]),
    ("right", Does::Button(RIGHT), [0x27, 0]),
    ("lb", Does::Button(LEFT_SHOULDER), [b'Q', 0]),
    ("rb", Does::Button(RIGHT_SHOULDER), [b'E', 0]),
    ("ls", Does::Button(LEFT_STICK), [b'F', 0x10]),
    ("rs", Does::Button(RIGHT_STICK), [b'H', 0x04]),
    ("lt", Does::LeftTrigger, [b'Z', 0x02]),
    ("rt", Does::RightTrigger, [b'C', 0x01]),
    ("move_up", Does::Left(0, 1), [b'W', 0]),
    ("move_down", Does::Left(0, -1), [b'S', 0]),
    ("move_left", Does::Left(-1, 0), [b'A', 0]),
    ("move_right", Does::Left(1, 0), [b'D', 0]),
    ("look_up", Does::Right(0, 1), [b'I', 0]),
    ("look_down", Does::Right(0, -1), [b'K', 0]),
    ("look_left", Does::Right(-1, 0), [b'J', 0]),
    ("look_right", Does::Right(1, 0), [b'L', 0]),
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Does {
    Button(u32),
    LeftTrigger,
    RightTrigger,
    /// A stick direction (x, y; up positive).
    Left(i8, i8),
    Right(i8, i8),
}

/// The keyboard and mouse controls (`VICTORY_CONTROLS_FILE`, written by the
/// launcher; read again when it changes): keys per pad function, and the
/// mouse moving the right stick.
#[derive(Clone, Debug, PartialEq)]
pub struct Controls {
    keys: [[u8; 2]; 24],
    /// The mouse turns the camera (the right stick), and the cursor is
    /// hidden and kept in the window while the title is in front.
    pub(crate) mouse: bool,
    /// Mouse counts a second that push the stick all the way, at 1.0: 1200.
    sensitivity: f32,
    invert_y: bool,
    /// The least deflection the stick is given when the mouse moves at all:
    /// a title ignores small ones (its own dead zone).
    deadzone: f32,
}

impl Default for Controls {
    fn default() -> Self {
        Controls {
            keys: FUNCTIONS.map(|(_, _, keys)| keys),
            mouse: true,
            sensitivity: 1.0,
            invert_y: false,
            deadzone: 0.2,
        }
    }
}

impl Controls {
    /// Lines `<function> <key> [<key>]` (keys in hex), and `mouse 0|1`,
    /// `sensitivity <x>`, `invert_y 0|1`, `deadzone <x>`. What is not
    /// there keeps its default.
    fn parse(text: &str) -> Controls {
        let mut c = Controls::default();
        for line in text.lines() {
            let mut words = line.split_whitespace();
            let Some(name) = words.next() else { continue };
            let number = |w: Option<&str>| w.and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite());
            match name {
                "mouse" => c.mouse = words.next() != Some("0"),
                "invert_y" => c.invert_y = words.next() == Some("1"),
                "sensitivity" => c.sensitivity = number(words.next()).map_or(c.sensitivity, |v| v.clamp(0.05, 20.0)),
                "deadzone" => c.deadzone = number(words.next()).map_or(c.deadzone, |v| v.clamp(0.0, 0.9)),
                _ => {
                    if let Some(i) = FUNCTIONS.iter().position(|(n, ..)| *n == name) {
                        let mut keys = [0u8; 2];
                        for (key, word) in keys.iter_mut().zip(words) {
                            *key = u8::from_str_radix(word, 16).unwrap_or(0);
                        }
                        c.keys[i] = keys;
                    }
                }
            }
        }
        c
    }
}

/// The controls in effect: the file's, looked at again every half second.
pub(crate) fn controls() -> Controls {
    struct Read {
        looked: Option<Instant>,
        stamp: Option<std::time::SystemTime>,
        controls: Controls,
    }
    static READ: Mutex<Read> = Mutex::new(Read {
        looked: None,
        stamp: None,
        controls: Controls {
            keys: [[0; 2]; 24],
            mouse: true,
            sensitivity: 1.0,
            invert_y: false,
            deadzone: 0.2,
        },
    });
    let mut read = lock(&READ);
    if read.looked.is_none_or(|t| t.elapsed() >= Duration::from_millis(500)) {
        let first = read.looked.is_none();
        read.looked = Some(Instant::now());
        let path = std::env::var_os("VICTORY_CONTROLS_FILE");
        let stamp = path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
        if first || stamp != read.stamp {
            read.stamp = stamp;
            read.controls = match path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()) {
                Some(text) => Controls::parse(&text),
                None => Controls::default(),
            };
            if !first {
                tracing::info!("controls read again from VICTORY_CONTROLS_FILE");
            }
        }
    }
    read.controls.clone()
}

/// The mouse as the stand-in pad sees it: buttons held, and the right
/// stick it moves.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mouse {
    pub buttons: Vec<u8>,
    pub x: f32,
    pub y: f32,
}

/// Mouse movement the title's window was told of since the last poll
/// (raw input, `lifecycle`).
pub(crate) static MOUSE_MOVED: [std::sync::atomic::AtomicI32; 2] =
    [const { std::sync::atomic::AtomicI32::new(0) }; 2];

pub(crate) fn mouse_moved(dx: i32, dy: i32) {
    MOUSE_MOVED[0].fetch_add(dx, Ordering::Relaxed);
    MOUSE_MOVED[1].fetch_add(dy, Ordering::Relaxed);
}

/// Mouse velocity (counts a second, smoothed over about 25 ms) to a stick:
/// at least `deadzone` when it moves at all, all the way at 1200 counts a
/// second times `sensitivity`.
pub(crate) fn mouse_stick(vx: f32, vy: f32, c: &Controls) -> (f32, f32) {
    let speed = vx.hypot(vy);
    let push = speed * c.sensitivity / 1200.0;
    if push < 0.01 {
        return (0.0, 0.0);
    }
    let m = c.deadzone + (1.0 - c.deadzone) * push.min(1.0);
    let flip = if c.invert_y { 1.0 } else { -1.0 };
    (m * vx / speed, flip * m * vy / speed)
}

fn fallback_with(keys: &[KeyState], mouse: &Mouse, c: &Controls) -> PadState {
    let has = |vk: u8| keys.iter().any(|k| k.virtual_key == vk);
    // Shift, Ctrl and Alt as either of their keys; mouse buttons from the mouse.
    let down = |vk: u8| match vk {
        0 => false,
        0x01..=0x06 => mouse.buttons.contains(&vk),
        0x10 => has(0xA0) || has(0xA1),
        0x11 => has(0xA2) || has(0xA3),
        0x12 => has(0xA4) || has(0xA5),
        _ => has(vk),
    };
    let mut pad = PadState::default();
    for (i, (_, does, _)) in FUNCTIONS.iter().enumerate() {
        if !c.keys[i].iter().any(|&vk| down(vk)) {
            continue;
        }
        match *does {
            Does::Button(bit) => pad.buttons |= bit,
            Does::LeftTrigger => pad.left_trigger = 1.0,
            Does::RightTrigger => pad.right_trigger = 1.0,
            Does::Left(x, y) => {
                pad.left_x += f32::from(x);
                pad.left_y += f32::from(y);
            }
            Does::Right(x, y) => {
                pad.right_x += f32::from(x);
                pad.right_y += f32::from(y);
            }
        }
    }
    let clamp = |v: f32| v.clamp(-1.0, 1.0);
    (pad.left_x, pad.left_y) = (clamp(pad.left_x), clamp(pad.left_y));
    (pad.right_x, pad.right_y) = (clamp(pad.right_x), clamp(pad.right_y));
    // The mouse's stick where it is pushed further than the keys'.
    if mouse.x.hypot(mouse.y) > pad.right_x.hypot(pad.right_y) {
        (pad.right_x, pad.right_y) = (mouse.x, mouse.y);
    }
    pad
}

fn fallback(keys: &[KeyState]) -> PadState {
    fallback_with(keys, &Mouse::default(), &Controls::default())
}

/// Two pads as one: buttons of both, and of each axis and trigger the one
/// pushed further.
fn merged(a: PadState, b: PadState) -> PadState {
    let further = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: further(a.left_trigger, b.left_trigger),
        right_trigger: further(a.right_trigger, b.right_trigger),
        left_x: further(a.left_x, b.left_x),
        left_y: further(a.left_y, b.left_y),
        right_x: further(a.right_x, b.right_x),
        right_y: further(a.right_y, b.right_y),
    }
}

/// Whether the title sees one pad that is always there, fed by the keyboard
/// and by every host pad (on by default; `VICTORY_ONE_PAD=0` shows each host
/// pad as a device of its own, and the stand-in only while there is none).
/// The title keeps to the pad it started with: with the stand-in taken away
/// when a pad was switched on, it showed its controller-disconnected screen
/// until the pad was off again. It also keeps a pad the host lists twice (its
/// own slot and a remapper's) from being two players.
fn one_pad() -> bool {
    std::env::var_os("VICTORY_ONE_PAD").is_none_or(|v| v != "0")
}

/// Applies `scripted` keys to the first connected host pad, so `VICTORY_KEYS`
/// works even when a DualSense, XInput, or virtual controller disables `FALLBACK`.
fn merge_scripted(pads: &mut [Option<PadReading>; PADS], scripted: &[KeyState]) {
    if scripted.is_empty() {
        return;
    }
    let extra = fallback(scripted);
    if let Some(reading) = pads.iter_mut().flatten().next() {
        reading.pad = merged(reading.pad, extra);
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..7].copy_from_slice(b"victory");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low frequency, high frequency, left trigger, and right trigger (`0xF`).
            rumble_motors: if index <= FALLBACK { 0xF } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

impl Value {
    fn meaningfully_changed(&self, prev: &Self) -> bool {
        match (self, prev) {
            (Value::Pad(a), Value::Pad(b)) => a.meaningfully_changed(b),
            (Value::Keys(a), Value::Keys(b)) => a != b,
            _ => true,
        }
    }
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);
type SystemButtonCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            token: self.token,
            context: self.context,
            callback: self.callback,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

#[derive(Clone, Copy)]
struct SystemRegistration {
    token: u64,
    device: usize,
    buttons: u32,
    context: usize,
    callback: SystemButtonCallback,
}

impl SystemRegistration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize, changed: u32) -> bool {
        changed & self.buttons != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }
}

struct Event {
    token: u64,
    context: usize,
    callback: DeviceCallback,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

struct Slot {
    connected: bool,
    sequence: u64,
    battery: BatteryState,
    system_buttons: u32,
    history: VecDeque<Ref>,
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            connected: false,
            sequence: 0,
            battery: BatteryState::unknown(),
            system_buttons: 0,
            history: VecDeque::new(),
        }
    }
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    system_callbacks: Vec<SystemRegistration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// The title sees one pad ([`one_pad`]).
    one_pad: bool,
    state: Mutex<State>,
    /// A callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            one_pad,
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                system_callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source, one_pad());
        hub.poll();
        let _ = std::thread::Builder::new()
            .name("victory gameinput poll".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(POLL);
                    hub.poll();
                }
            });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; callbacks run on the calling thread.
    fn poll(&self) {
        let c = controls();
        let (pads, keys, mouse) = {
            let mut source = lock(&self.source);
            source.begin_poll();
            let pads = {
                let mut pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
                // In `one_pad` mode, `source.keys()` already includes scripted keys
                // and feeds `fallback_with(&keys, &mouse, &c)` directly; merging them
                // again into a connected pad would double-apply scripted directions
                // and break opposite-key cancellation.
                if !self.one_pad {
                    let scripted = source.scripted_keys();
                    merge_scripted(&mut pads, &scripted);
                }
                pads
            };
            let keys = source.keys();
            let mouse = source.mouse(&c);
            (pads, keys, mouse)
        };
        let events = self
            .state()
            .poll(&self.devices, self.one_pad, pads, keys, &mouse, &c);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            {
                let mut state = self.state();
                let active = state.callbacks.iter().any(|c| c.token == e.token)
                    || state.system_callbacks.iter().any(|c| c.token == e.token);
                if !active {
                    continue;
                }
                state.running.push((e.token, me));
            }
            (e.callback)(
                e.token,
                e.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (e.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        one_pad: bool,
        pads: [Option<PadReading>; PADS],
        keys: Vec<KeyState>,
        mouse: &Mouse,
        controls: &Controls,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        if one_pad {
            let mut pad = fallback_with(&keys, mouse, controls);
            let mut battery = BatteryState::unknown();
            let mut system_buttons = 0u32;
            for reading in pads.into_iter().flatten() {
                pad = merged(pad, reading.pad);
                if battery.status == -1 && reading.battery.status != -1 {
                    battery = reading.battery;
                }
                system_buttons |= reading.system_buttons;
            }
            self.update(
                devices,
                FALLBACK,
                Some(Value::Pad(pad)),
                battery,
                system_buttons,
                now,
                &mut events,
            );
            self.update(
                devices,
                KEYBOARD,
                Some(Value::Keys(keys)),
                BatteryState::unknown(),
                0,
                now,
                &mut events,
            );
            return events;
        }
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            let (val, batt, sys) = match pad {
                Some(r) => (Some(Value::Pad(r.pad)), r.battery, r.system_buttons),
                None => (None, BatteryState::unknown(), 0),
            };
            self.update(devices, slot, val, batt, sys, now, &mut events);
        }
        let fallback = (!any_pad).then(|| Value::Pad(fallback_with(&keys, mouse, controls)));
        self.update(
            devices,
            FALLBACK,
            fallback,
            BatteryState::unknown(),
            0,
            now,
            &mut events,
        );
        self.update(
            devices,
            KEYBOARD,
            Some(Value::Keys(keys)),
            BatteryState::unknown(),
            0,
            now,
            &mut events,
        );
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came/went or a system button changed.
    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        battery: BatteryState,
        system_buttons: u32,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        slot.battery = battery;

        let prev_sys = slot.system_buttons;
        slot.system_buttons = if slot.connected { system_buttons } else { 0 };
        let sys_changed = prev_sys ^ slot.system_buttons;

        if let Some(value) = value
            && (!was
                || slot
                    .history
                    .back()
                    .is_none_or(|r| value.meaningfully_changed(&r.value)))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
        if sys_changed != 0 {
            let cur = slot.system_buttons;
            events.extend(
                self.system_callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index, sys_changed))
                    .map(|r| Event {
                        token: r.token,
                        context: r.context,
                        callback: r.callback,
                        device: index,
                        timestamp: now,
                        current: cur & r.buttons,
                        previous: prev_sys & r.buttons,
                    }),
            );
        }
    }
}

static INITIAL_CONFIG: Mutex<Option<InputConfig>> = Mutex::new(None);

#[cfg(windows)]
fn host_source() -> Box<dyn Source> {
    let mut h = host::Host::default();
    if let Some(cfg) = lock(&INITIAL_CONFIG).clone() {
        h.set_config(cfg);
    }
    Box::new(h)
}

#[cfg(not(windows))]
fn host_source() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadReading> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: [f32; 4]) {}
    }
    Box::new(Nothing)
}

static HUB_STARTED: AtomicBool = AtomicBool::new(false);
static HUB: LazyLock<&'static Hub> = LazyLock::new(|| {
    HUB_STARTED.store(true, Ordering::Release);
    Hub::start(host_source())
});

/// Applies user configuration from `victory.toml` / environment variables and
/// installs console Ctrl+C / close cleanup so DualSense triggers never stay stiff.
pub fn configure(config: InputConfig) {
    *lock(&INITIAL_CONFIG) = Some(config.clone());
    if HUB_STARTED.load(Ordering::Acquire) {
        lock(&HUB.source).set_config(config);
    }
    #[cfg(windows)]
    install_console_reset_handler();
}

/// Cleanly shuts down DualSense hardware on normal title/process exit or
/// `end_title`: halts spawning and signals all HID and WASAPI audio-haptics
/// workers to stop, waits within a bounded budget (`250 ms`) for all non-hung
/// workers to exit cleanly, and then runs the final emergency neutral reset.
pub fn shutdown() {
    dualsense::shutdown_and_join();
}

/// Best-effort lock-free hardware reset that zeroes rumble, disengages
/// adaptive triggers, and halts background DualSense output/audio haptics
/// from Ctrl+C / console control handlers (does not join threads or acquire
/// Rust mutexes).
pub fn reset_hardware() {
    dualsense::emergency_reset_all(true);
}

/// Crash and panic cleanup hook registered with `victory_loader::on_crash`.
///
/// When `fatal` is `true` (unhandled exception or fatal host crash), halts
/// background DualSense output and audio-haptics before sending neutral reset
/// reports. When `fatal` is `false` (Rust panic hook, which may be caught by
/// `catch_unwind`), sends neutral release reports without permanently shutting
/// down live DualSense workers.
pub fn on_crash_reset(fatal: bool) {
    dualsense::emergency_reset_all(fatal);
}

#[cfg(windows)]
fn install_console_reset_handler() {
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    unsafe extern "system" fn ctrl_handler(_ctrl_type: u32) -> i32 {
        reset_hardware();
        0
    }
    // SAFETY: registers a process-lifetime console control handler that performs
    // best-effort lock-free overlapped HID reset writes and returns FALSE to chain
    // default handling.
    unsafe {
        let _ = windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(ctrl_handler), 1);
    }
}

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    hand(out, found)
}

/// The reading after (`forward`) or before `reference`: on `device`, or with
/// none given on any device, in time order (ties by device, then sequence).
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    if state.slots[index]
        .history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    // On one device this order is its sequence order.
    let at = (reference.timestamp, index, reference.sequence);
    let devices = if device.is_null() {
        0..DEVICES
    } else {
        index..index + 1
    };
    let candidates = devices
        .flat_map(|i| {
            let history = &state.slots[i].history;
            history
                .iter()
                .map(move |r| ((r.timestamp, i, r.sequence), r))
        })
        .filter(|(_, r)| r.kind() & kind != 0);
    let found = if forward {
        candidates
            .filter(|(key, _)| *key > at)
            .min_by_key(|(key, _)| *key)
    } else {
        candidates
            .filter(|(key, _)| *key < at)
            .max_by_key(|(key, _)| *key)
    };
    hand(out, found.map(|(_, r)| r))
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}

/// `IGameInput::RegisterSystemButtonCallback` (slot `0x50`): fires on short
/// press of the DualSense PS / Guide button.
extern "system" fn register_system_button(
    this: This,
    device: *const Device,
    buttons: u32,
    context: *mut c_void,
    callback: Option<SystemButtonCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let reg = SystemRegistration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        buttons,
        context: context as usize,
        callback,
    };
    hub.state().system_callbacks.push(reg);
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(reg.token) };
    }
    S_OK
}

/// Keyboard layout callbacks: never changes here.
extern "system" fn register_keyboard_layout(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.system_callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),             // 0x00
    add_ref as *const (),                  // 0x08 AddRef
    add_ref as *const (),                  // 0x10 Release
    timestamp as *const (),                // 0x18
    current_reading as *const (),          // 0x20
    next_reading as *const (),             // 0x28
    previous_reading as *const (),         // 0x30
    temporal_reading as *const (),         // 0x38
    register_reading as *const (),         // 0x40
    register_device as *const (),          // 0x48
    register_system_button as *const (),   // 0x50 guide / share button
    register_keyboard_layout as *const (), // 0x58 keyboard layout
    stop_callback as *const (),            // 0x60
    unregister_callback as *const (),      // 0x68
    create_dispatcher as *const (),        // 0x70
    create_aggregate as *const (),         // 0x78
    find_by_id as *const (),               // 0x80
    find_device as *const (),              // 0x88 by object
    find_device as *const (),              // 0x90 by platform handle
    find_device as *const (),              // 0x98 by platform string
    enable_oem_device as *const (),        // 0xa0
    set_focus_policy as *const (),         // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
extern "system" fn battery_state(this: *const Device, out: *mut BatteryState) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: one of our devices; `out` checked non-null.
    let device = unsafe { &*this };
    let batt = device.hub().state().slots[device.index].battery;
    // SAFETY: checked non-null above.
    unsafe { out.write(batt) };
    S_OK
}
/// Drives grip rumble (`low`, `high`) and trigger feedback (`left_trigger`,
/// `right_trigger`); DualSense translates the trigger levels into adaptive
/// trigger pulse/resistance effects while XInput uses the two grip motors.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    let one_pad = device.hub().one_pad;
    if device.index >= PADS && !(one_pad && device.index == FALLBACK) {
        return;
    }
    let motors = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }.map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
    };
    let mut source = lock(&device.hub().source);
    if one_pad {
        // The one pad is every host pad.
        for slot in 0..PADS {
            if source.pad(slot).is_some() {
                source.rumble(slot, motors);
            }
        }
    } else {
        source.rumble(device.index, motors);
    }
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    battery_state as *const (),       // 0x28 battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    };
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use victory_loader::Provenance;
    use victory_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadReading>; PADS],
        keys: Vec<KeyState>,
        scripted: Vec<KeyState>,
        rumble: Vec<(usize, [f32; 4])>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadReading> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().scripted.clone()
        }
        fn rumble(&mut self, slot: usize, motors: [f32; 4]) {
            self.0.lock().unwrap().rumble.push((slot, motors));
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with(false)
    }

    fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
        hub.poll();
        (hub, host)
    }

    fn simple_pad(pad: PadState) -> Option<PadReading> {
        Some(PadReading {
            pad,
            battery: BatteryState {
                status: 1,
                charge_rate: -0.8,
                remaining_capacity: 4.5,
                full_charge_capacity: 5.7,
            },
            system_buttons: 0,
        })
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Callbacks seen: device index, current and previous status/buttons.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = simple_pad(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // Sub-threshold analog thermal noise (< 0.002) is coalesced.
        host.lock().unwrap().pads[1].as_mut().unwrap().pad.left_x = 0.5005;
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().pad.buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn with_no_device_readings_are_walked_across_devices_in_time_order() {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let any = |hub: &Hub, offset, from, kind| {
            let mut out = std::ptr::null();
            let walk = slot::<Walk, _>(&hub.object, offset);
            result(
                walk(&hub.object, from, kind, std::ptr::null(), &mut out),
                out,
            )
        };
        let both = GAMEPAD_KIND | KEYBOARD_KIND;
        let tick = || std::thread::sleep(Duration::from_millis(2));
        let (hub, host) = fake();
        // The first poll: the stand-in pad and the keyboard, at one time.
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let no_keys = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1] = simple_pad(PadState::default());
        hub.poll();
        let pad_a = current(hub, GAMEPAD_KIND, 1).unwrap();
        tick();
        host.lock().unwrap().keys = vec![key(b'W')];
        hub.poll();
        let w = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1].as_mut().unwrap().pad.buttons = B;
        hub.poll();
        let pad_b = current(hub, GAMEPAD_KIND, 1).unwrap();

        let order = [stand_in, no_keys, pad_a, w, pad_b];
        for pair in order.windows(2) {
            assert_eq!(any(hub, 0x28, pair[0], both), Ok(pair[1]));
            assert_eq!(any(hub, 0x30, pair[1], both), Ok(pair[0]));
        }
        assert_eq!(any(hub, 0x30, stand_in, both), Err(READING_NOT_FOUND));
        assert_eq!(any(hub, 0x28, pad_b, both), Err(READING_NOT_FOUND));
        // Only gamepads: the keyboard's readings are skipped.
        assert_eq!(any(hub, 0x28, stand_in, GAMEPAD_KIND), Ok(pad_a));
        assert_eq!(any(hub, 0x28, pad_a, GAMEPAD_KIND), Ok(pad_b));
        assert_eq!(any(hub, 0x30, pad_a, GAMEPAD_KIND), Ok(stand_in));
        // Naming the device keeps the walk on it.
        assert_eq!(walk(hub, 0x30, pad_a), Err(READING_NOT_FOUND));
        for r in order {
            release(r);
        }
    }

    #[test]
    fn high_rate_burst_stays_within_history_without_reference_too_old() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[0] = simple_pad(PadState::default());
        hub.poll();
        let anchor = current(hub, GAMEPAD_KIND, 0).unwrap();

        // Simulate 400 consecutive distinct stick updates (~1.6 s at 250 Hz, well past
        // a 33 ms 30fps frame or slow world frame) while holding `anchor`.
        for step in 1..=400u16 {
            host.lock().unwrap().pads[0].as_mut().unwrap().pad.right_x =
                (f32::from(step) / 400.0).min(1.0);
            hub.poll();
        }
        let next = walk(hub, 0x28, anchor).expect("anchor must not expire with REFERENCE_TOO_OLD");
        release(next);
        release(anchor);
    }

    #[test]
    fn battery_four_motor_rumble_and_system_guide_callbacks_work() {
        let (hub, host) = fake();
        let sys_log = Log::default();
        type RegSys = extern "system" fn(
            This,
            *const Device,
            u32,
            *mut c_void,
            Option<SystemButtonCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut sys_token = 0u64;
        assert_eq!(
            slot::<RegSys, _>(&hub.object, 0x50)(
                &hub.object,
                std::ptr::null(),
                SYSTEM_BUTTON_GUIDE,
                (&raw const sys_log).cast_mut().cast(),
                Some(record),
                &mut sys_token,
            ),
            S_OK
        );

        let mut reading = simple_pad(PadState::default()).unwrap();
        reading.system_buttons = SYSTEM_BUTTON_GUIDE;
        host.lock().unwrap().pads[2] = Some(reading);
        hub.poll();
        assert_eq!(*sys_log.lock().unwrap(), [(2, SYSTEM_BUTTON_GUIDE, 0)]);

        let device = &hub.devices[2] as *const Device;
        type GetBattery = extern "system" fn(*const Device, *mut BatteryState) -> HRESULT;
        let mut batt = BatteryState::default();
        assert_eq!(slot::<GetBattery, _>(device, 0x28)(device, &mut batt), S_OK);
        assert_eq!(batt.status, 1);
        assert!(batt.remaining_capacity > 4.0);

        // Four-motor rumble (`[low, high, left_trigger, right_trigger]`) reaches the backend intact.
        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let levels = [0.25f32, 0.5, 0.75, 1.0];
        slot::<Rumble, _>(device, 0x50)(device, &levels);
        assert_eq!(host.lock().unwrap().rumble, [(2, levels)]);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn a_host_pad_feeds_the_one_pad_which_never_goes() {
        let (hub, host) = fake_with(true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        let pad = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            Value::Keys(_) => unreachable!(),
        };
        host.lock().unwrap().keys = vec![key(b'D')];
        hub.poll();
        assert_eq!(pad(hub).left_x, 1.0);
        // A pad is switched on, in any slot: its input arrives, beside the
        // keyboard's, and no device comes or goes.
        host.lock().unwrap().pads[2] = simple_pad(PadState { buttons: A, left_y: -0.5, ..Default::default() });
        hub.poll();
        let p = pad(hub);
        assert_eq!((p.buttons, p.left_x, p.left_y), (A, 1.0, -0.5));
        let device: *const Device = &hub.devices[FALLBACK];
        let motors = [1.0f32, 0.25, 0.5, 0.75];
        set_rumble(device, &motors);
        assert_eq!(host.lock().unwrap().rumble, [(2, motors)]);
        // And off again.
        host.lock().unwrap().pads[2] = None;
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(pad(hub), PadState::default());
        assert_eq!(log.lock().unwrap().len(), 1);
        assert!(!hub.state().slots[2].connected);
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = simple_pad(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn devices_are_found_by_id_and_declare_all_four_rumble_motors() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = simple_pad(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const DeviceInfo, _>(device, 0x18);
        // SAFETY: `info` returns our static DeviceInfo.
        let info_ref = unsafe { &*info(device) };
        assert_ne!(info_ref.id, [0; 32]);
        assert_eq!(info_ref.rumble_motors, 0xF);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let mut found = std::ptr::null();
        assert_eq!(
            slot::<Find, _>(&hub.object, 0x80)(&hub.object, &info_ref.id, &mut found),
            S_OK
        );
        assert_eq!(found, device.cast());
    }

    #[test]
    fn scripted_keys_merge_into_connected_host_pad() {
        let (hub, host) = fake();
        let physical = PadState {
            buttons: B,
            left_x: -0.5,
            ..Default::default()
        };
        {
            let mut h = host.lock().unwrap();
            h.pads[1] = simple_pad(physical);
            h.scripted = vec![key(0x0D), key(b'W'), key(b'C')];
        }
        hub.poll();

        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: B | A,
                left_x: -0.5,
                left_y: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);

        host.lock().unwrap().scripted.clear();
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(r), physical);
        release(r);
    }

    #[test]
    fn one_pad_does_not_double_merge_scripted_keys() {
        let (hub, host) = fake_with(true);
        {
            let mut h = host.lock().unwrap();
            // A connected host pad at rest + physical S held + scripted W active.
            // Like `Host::poll_keys()`, `keys` already contains scripted keys.
            h.pads[0] = simple_pad(PadState {
                buttons: A,
                ..Default::default()
            });
            h.keys = vec![key(b'W'), key(b'S')];
            h.scripted = vec![key(b'W')];
        }
        hub.poll();

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let state = pad(r);
        release(r);
        assert_eq!(state.buttons, A);
        assert_eq!(
            state.left_y, 0.0,
            "physical S and scripted W must cancel to 0.0 without double-merging scripted W into the host pad"
        );
    }
}
