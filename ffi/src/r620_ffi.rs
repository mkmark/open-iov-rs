//! C ABI for the R620 guest codec (`vgpu_hw::r620`).

#![allow(unsafe_code)]

use core::ptr;
use core::slice;

use vgpu_hw::guest_event::{event_client, event_vm, translate_event};
use vgpu_hw::r620::{
    self, RecordKind, RequestAction, TX_HDR, decode_record, encode_gmcapi_reply, encode_rpc,
    encode_tx_header, is_r620_args, parse_args, request_len, translate_reply, translate_request,
};

use crate::{
    VGPU_ERR_BAD_PROTOCOL, VGPU_ERR_BUF_TOO_SMALL, VGPU_ERR_INVAL, VGPU_ERR_UNSUPPORTED, VGPU_OK,
};

/// `vgpu_r620_request`: `out` holds a 570 request for the mediator.
pub const VGPU_R620_FORWARD: i32 = 0;
/// `vgpu_r620_request`: `guest` was turned into the reply.
pub const VGPU_R620_REPLY: i32 = 1;

/// `VgpuR620Record.kind`: VRPC message.
pub const VGPU_R620_KIND_RPC: u32 = 0;
/// `VgpuR620Record.kind`: GMCAPI message.
pub const VGPU_R620_KIND_GMCAPI: u32 = 1;

/// Queue location from the guest's `GSP ` argument block.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VgpuR620QueueArgs {
    /// Guest physical address of the queue page table.
    pub shared_mem_pa: u64,
    /// Offset of the command queue in the shared memory.
    pub cmd_queue_off: u64,
    /// Offset of the status queue in the shared memory.
    pub stat_queue_off: u64,
    /// Number of 4 KiB pages.
    pub pte_count: u32,
    /// Reserved, 0.
    pub pad0: u32,
}

/// Decoded command queue record header.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VgpuR620Record {
    /// `VGPU_R620_KIND_*`.
    pub kind: u32,
    /// Queue elements the record occupies.
    pub elem_count: u32,
    /// RPC function or GMCAPI command id.
    pub function: u32,
    /// RPC sequence number.
    pub rpc_seq: u32,
    /// Offset of the payload in the record.
    pub payload_off: u32,
    /// Length of the payload.
    pub payload_len: u32,
}

/// # Safety
/// `p` must be readable for `len` bytes when `len > 0`.
unsafe fn input<'a>(p: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees `len` readable bytes.
    Some(unsafe { slice::from_raw_parts(p, len) })
}

/// # Safety
/// `p` must be writable for `len` bytes and not aliased while the slice lives.
unsafe fn output<'a>(p: *mut u8, len: usize) -> Option<&'a mut [u8]> {
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees `len` writable bytes.
    Some(unsafe { slice::from_raw_parts_mut(p, len) })
}

/// # Safety
/// `out`, when non-null and aligned, must be writable.
unsafe fn store<T>(out: *mut T, val: T) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return VGPU_ERR_INVAL;
    }
    // SAFETY: checked non-null and aligned; writable by the caller's contract.
    unsafe { ptr::write(out, val) };
    VGPU_OK
}

/// Parses the guest's argument block. Returns `-ENOENT` for a guest older than
/// R620 and `-EOPNOTSUPP` for an R620 guest with an unsupported framing.
///
/// # Safety
/// `buf` must be readable for `len` bytes and `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_r620_parse_args(
    buf: *const u8,
    len: usize,
    out: *mut VgpuR620QueueArgs,
) -> i32 {
    // SAFETY: the caller guarantees `buf`.
    let Some(b) = (unsafe { input(buf, len) }) else {
        return VGPU_ERR_INVAL;
    };
    if !is_r620_args(b) {
        return crate::VGPU_ERR_NOT_FOUND;
    }
    let Some(q) = parse_args(b) else {
        return VGPU_ERR_UNSUPPORTED;
    };
    let args = VgpuR620QueueArgs {
        shared_mem_pa: q.shared_mem_pa,
        cmd_queue_off: q.cmd_queue_off,
        stat_queue_off: q.stat_queue_off,
        pte_count: q.pte_count,
        pad0: 0,
    };
    // SAFETY: the caller guarantees `out`.
    unsafe { store(out, args) }
}

/// Writes the 32-byte MSGQ 2.0 header of the status queue.
///
/// # Safety
/// `out` must be writable for 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_r620_encode_tx_header(size: u32, entry_off: u32, out: *mut u8) -> i32 {
    let Some(h) = encode_tx_header(size, entry_off) else {
        return VGPU_ERR_INVAL;
    };
    // SAFETY: the caller guarantees 32 writable bytes; `[u8; 32]` has alignment 1.
    unsafe { store(out.cast::<[u8; TX_HDR]>(), h) }
}

/// Decodes a record header from its first queue element.
///
/// # Safety
/// `buf` must be readable for `len` bytes and `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_r620_decode_record(
    buf: *const u8,
    len: usize,
    out: *mut VgpuR620Record,
) -> i32 {
    // SAFETY: the caller guarantees `buf`.
    let Some(b) = (unsafe { input(buf, len) }) else {
        return VGPU_ERR_INVAL;
    };
    let Some(r) = decode_record(b) else {
        return VGPU_ERR_BAD_PROTOCOL;
    };
    let (Ok(payload_off), Ok(payload_len)) =
        (u32::try_from(r.payload_off), u32::try_from(r.payload_len))
    else {
        return VGPU_ERR_BAD_PROTOCOL;
    };
    let rec = VgpuR620Record {
        kind: match r.kind {
            RecordKind::Rpc => VGPU_R620_KIND_RPC,
            RecordKind::Gmcapi => VGPU_R620_KIND_GMCAPI,
        },
        elem_count: r.elem_count,
        function: r.function,
        rpc_seq: r.rpc_seq,
        payload_off,
        payload_len,
    };
    // SAFETY: the caller guarantees `out`.
    unsafe { store(out, rec) }
}

/// Length of the whole request, including continuation records, that starts
/// with the record payload `first`.
///
/// # Safety
/// `first` must be readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_r620_request_len(function: u32, first: *const u8, len: usize) -> usize {
    // SAFETY: the caller guarantees `first`.
    match unsafe { input(first, len) } {
        Some(b) => request_len(function, b),
        None => 0,
    }
}

/// Translates a guest request to its 570 form in `out` (`VGPU_R620_FORWARD`), or
/// turns `guest` into the reply (`VGPU_R620_REPLY`).
///
/// # Safety
/// `guest` must be writable for `len` bytes, `out` for `cap` bytes, and the two
/// must not overlap. `out_len` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_r620_request(
    function: u32,
    guest: *mut u8,
    len: usize,
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    // SAFETY: the caller guarantees `guest`.
    let guest = unsafe { output(guest, len) };
    // SAFETY: the caller guarantees `out`, disjoint from `guest`.
    let out = unsafe { output(out, cap) };
    let (Some(guest), Some(out)) = (guest, out) else {
        return VGPU_ERR_INVAL;
    };
    let (action, n) = match translate_request(function, guest, out) {
        Some(RequestAction::Forward { len }) => (VGPU_R620_FORWARD, len),
        Some(RequestAction::Reply) => (VGPU_R620_REPLY, 0),
        None => return VGPU_ERR_BAD_PROTOCOL,
    };
    // SAFETY: the caller guarantees `out_len`.
    match unsafe { store(out_len, n) } {
        VGPU_OK => action,
        e => e,
    }
}

/// Translates the 570 reply `fw` to the guest's request `guest`.
///
/// # Safety
/// `guest` and `fw` must be readable for their lengths, `out` writable for
/// `cap` bytes and disjoint from both, and `out_len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_r620_reply(
    function: u32,
    guest: *const u8,
    guest_len: usize,
    fw: *const u8,
    fw_len: usize,
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    // SAFETY: the caller guarantees `guest`.
    let guest = unsafe { input(guest, guest_len) };
    // SAFETY: the caller guarantees `fw`.
    let fw = unsafe { input(fw, fw_len) };
    // SAFETY: the caller guarantees `out`, disjoint from the inputs.
    let out = unsafe { output(out, cap) };
    let (Some(guest), Some(fw), Some(out)) = (guest, fw, out) else {
        return VGPU_ERR_INVAL;
    };
    let Some(n) = translate_reply(function, guest, fw, out) else {
        return VGPU_ERR_BUF_TOO_SMALL;
    };
    // SAFETY: the caller guarantees `out_len`.
    unsafe { store(out_len, n) }
}

/// VM that a firmware event belongs to, 0 if none. `*client` gets the host
/// client it names, or 0.
///
/// # Safety
/// `payload` must be readable for `len` bytes and `client` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_event_vm(
    function: u32,
    payload: *const u8,
    len: usize,
    vm_channels: u32,
    client: *mut u32,
) -> u32 {
    // SAFETY: the caller guarantees `payload`.
    let Some(payload) = (unsafe { input(payload, len) }) else {
        return 0;
    };
    if client.is_null() || !client.is_aligned() {
        return 0;
    }
    // SAFETY: checked above; the caller guarantees it is writable.
    unsafe { client.write(event_client(function, payload).unwrap_or(0)) };
    event_vm(function, payload, vm_channels).unwrap_or(0)
}

/// Rewrites a firmware event for its guest, see [`translate_event`].
///
/// # Safety
/// `payload` must be readable for `len` bytes, `out` writable for `cap` bytes
/// and disjoint from it, and `out_len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_event_translate(
    function: u32,
    payload: *const u8,
    len: usize,
    client: u32,
    r620: u32,
    vm_channels: u32,
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    // SAFETY: the caller guarantees `payload`.
    let payload = unsafe { input(payload, len) };
    // SAFETY: the caller guarantees `out`, disjoint from `payload`.
    let out = unsafe { output(out, cap) };
    let (Some(payload), Some(out)) = (payload, out) else {
        return VGPU_ERR_INVAL;
    };
    let Some(n) = translate_event(function, payload, client, r620 != 0, vm_channels, out) else {
        return VGPU_ERR_BUF_TOO_SMALL;
    };
    // SAFETY: the caller guarantees `out_len`.
    unsafe { store(out_len, n) }
}

/// Encodes one RPC record of at most `VGPU_R620_MAX_PAYLOAD` payload bytes.
///
/// # Safety
/// `payload` must be readable for `len` bytes, `out` writable for `cap` bytes
/// and disjoint from it, and `out_total` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_r620_encode_rpc(
    function: u32,
    rpc_result: u32,
    rpc_seq: u32,
    payload: *const u8,
    len: usize,
    out: *mut u8,
    cap: usize,
    out_total: *mut usize,
) -> i32 {
    // SAFETY: the caller guarantees `payload`.
    let payload = unsafe { input(payload, len) };
    // SAFETY: the caller guarantees `out`, disjoint from `payload`.
    let out = unsafe { output(out, cap) };
    let (Some(payload), Some(out)) = (payload, out) else {
        return VGPU_ERR_INVAL;
    };
    let Some(n) = encode_rpc(function, rpc_result, rpc_seq, payload, out) else {
        return VGPU_ERR_BUF_TOO_SMALL;
    };
    // SAFETY: the caller guarantees `out_total`.
    unsafe { store(out_total, n) }
}

/// Encodes the reply to a GMCAPI message. `static_info` is the 570.144 static
/// info for `GSP_INIT`, or null for a reply without data.
///
/// # Safety
/// `req` and `static_info` must be readable for their lengths, `out` writable
/// for `cap` bytes and disjoint from both, and `out_total` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vgpu_r620_encode_gmcapi_reply(
    req: *const u8,
    req_len: usize,
    status: u32,
    static_info: *const u8,
    static_info_len: usize,
    out: *mut u8,
    cap: usize,
    out_total: *mut usize,
) -> i32 {
    // SAFETY: the caller guarantees `req`.
    let req = unsafe { input(req, req_len) };
    // SAFETY: the caller guarantees `static_info` when non-null.
    let sci = unsafe { input(static_info, static_info_len) };
    // SAFETY: the caller guarantees `out`, disjoint from the inputs.
    let out = unsafe { output(out, cap) };
    let (Some(req), Some(sci), Some(out)) = (req, sci, out) else {
        return VGPU_ERR_INVAL;
    };
    let sci = (!sci.is_empty()).then_some(sci);
    let Some(n) = encode_gmcapi_reply(req, status, sci, out) else {
        return VGPU_ERR_BUF_TOO_SMALL;
    };
    // SAFETY: the caller guarantees `out_total`.
    unsafe { store(out_total, n) }
}

const _: () = assert!(r620::MAX_PAYLOAD == 65480);
