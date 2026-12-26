//! Firmware events for guests.
//!
//! The firmware reports to one RM, the host module. An event that belongs to a
//! guest is rewritten to the guest's own handles and channel numbers, in the
//! layout of the guest's driver, and put on the guest's status queue.

use crate::rpc_codec::{EV_POST_EVENT, EV_RC_TRIGGERED};

/// `hClient` of host clients made for VM `n` is `HOST_CLIENT_BASE + (n << 16) + k`.
const HOST_CLIENT_BASE: u32 = 0xc1a0_0000;
/// Most VMs on one GPU.
const MAX_VMS: u32 = 32;

/// `rpc_post_event_v17_00` up to `eventData`.
const POST_EVENT_LEN: usize = 29;
/// `rpc_rc_triggered_v17_02` of 570.144 up to and including `rcJournalBufferSize`.
const RC_LEN_570: usize = 48;
/// The same in R620, with the fields below.
const RC_LEN_R620: usize = 68;
/// Both layouts are the same up to and including `bCallbackNeeded`.
const RC_COMMON: usize = 41;

/// `NV2080_NOTIFIERS_RUNLIST_PREEMPT_COMPLETE`. Firmware sends it to the clients of
/// every VM. Its data is `pRunlistPreemptEvent` of the disable-channels control: a
/// pointer into the kernel of the guest that sent the control.
const RUNLIST_PREEMPT_COMPLETE: u32 = 139;
/// `notifyIndex`, `eventDataSize` and `eventData` in `rpc_post_event_v17_00`.
const NOTIFY_INDEX: usize = 8;
const EVENT_DATA_SIZE: usize = 24;
const EVENT_DATA: usize = 29;

/// The bits above are copies of bit 56 in every x86 kernel or user pointer, also
/// with 5-level page tables.
const PTR_BITS: u32 = 57;
const PTR_MASK: u64 = (1 << PTR_BITS) - 1;

/// Marks an event pointer of VM `vm`, so that [`untag_event_ptr`] can tell whose it
/// is. Firmware only passes it on. `None` if `ptr` is not a pointer.
#[must_use]
pub fn tag_event_ptr(vm: u32, ptr: u64) -> Option<u64> {
    if ptr == 0 {
        return Some(0);
    }
    if !(1..=MAX_VMS).contains(&vm) || extend_ptr(ptr) != ptr {
        return None;
    }
    Some((u64::from(vm) << PTR_BITS) | (ptr & PTR_MASK))
}

/// The pointer behind a tag, if it belongs to VM `vm`.
#[must_use]
pub fn untag_event_ptr(vm: u32, tagged: u64) -> Option<u64> {
    (tagged >> PTR_BITS == u64::from(vm)).then(|| extend_ptr(tagged))
}

/// Fills the bits above [`PTR_BITS`] with the highest pointer bit.
fn extend_ptr(ptr: u64) -> u64 {
    if ptr >> (PTR_BITS - 1) & 1 == 1 {
        ptr | !PTR_MASK
    } else {
        ptr & PTR_MASK
    }
}

fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    let b = b.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes(b.try_into().ok()?))
}

fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    let b = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes(b.try_into().ok()?))
}

fn wr_u32(b: &mut [u8], off: usize, v: u32) -> Option<()> {
    b.get_mut(off..off.checked_add(4)?)?
        .copy_from_slice(&v.to_le_bytes());
    Some(())
}

/// VM that the event `function` belongs to; `None` for events of the host or
/// that guests do not get. Each VM has `vm_channels` channel numbers.
#[must_use]
pub fn event_vm(function: u32, payload: &[u8], vm_channels: u32) -> Option<u32> {
    let vm = match function {
        EV_POST_EVENT if payload.len() >= POST_EVENT_LEN => {
            let vm = rd_u32(payload, 0)?.checked_sub(HOST_CLIENT_BASE)? >> 16;
            if is_preempt_event(payload) {
                preempt_event_ptr(payload, vm)?;
            }
            vm
        }
        EV_RC_TRIGGERED if payload.len() >= RC_LEN_570 => {
            rd_u32(payload, 4)?.checked_div(vm_channels)?.checked_add(1)?
        }
        _ => return None,
    };
    (1..=MAX_VMS).contains(&vm).then_some(vm)
}

fn is_preempt_event(payload: &[u8]) -> bool {
    rd_u32(payload, NOTIFY_INDEX) == Some(RUNLIST_PREEMPT_COMPLETE)
}

/// Pointer in a [`RUNLIST_PREEMPT_COMPLETE`] event, if VM `vm` sent it.
fn preempt_event_ptr(payload: &[u8], vm: u32) -> Option<u64> {
    if rd_u32(payload, EVENT_DATA_SIZE)? != 8 {
        return None;
    }
    untag_event_ptr(vm, rd_u64(payload, EVENT_DATA)?)
}

/// Host client named by an event, to be mapped to the guest's handle.
#[must_use]
pub fn event_client(function: u32, payload: &[u8]) -> Option<u32> {
    (function == EV_POST_EVENT)
        .then(|| rd_u32(payload, 0))
        .flatten()
}

/// Rewrites an event for its guest. `client` is the guest's handle of
/// [`event_client`]. Returns the length in `out`.
#[must_use]
pub fn translate_event(
    function: u32,
    payload: &[u8],
    client: u32,
    r620: bool,
    vm_channels: u32,
    out: &mut [u8],
) -> Option<usize> {
    let vm = event_vm(function, payload, vm_channels)?;
    if function == EV_POST_EVENT {
        let out = out.get_mut(..payload.len())?;
        out.copy_from_slice(payload);
        wr_u32(out, 0, client)?;
        if is_preempt_event(payload) {
            let ptr = preempt_event_ptr(payload, vm)?;
            out.get_mut(EVENT_DATA..EVENT_DATA + 8)?
                .copy_from_slice(&ptr.to_le_bytes());
        }
        return Some(payload.len());
    }
    // The journal is left out: its records differ between driver versions.
    let len = if r620 { RC_LEN_R620 } else { RC_LEN_570 };
    let out = out.get_mut(..len)?;
    out.fill(0);
    out.get_mut(..RC_COMMON)?
        .copy_from_slice(payload.get(..RC_COMMON)?);
    wr_u32(out, 4, rd_u32(payload, 4)?.checked_rem(vm_channels)?)?;
    // R620: rcChannelInfoType 0, the channel is named by its number.
    Some(len)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn post_event_gets_the_guest_client() {
        let mut ev = [0u8; 33];
        wr_u32(&mut ev, 0, 0xc1a1_0002).unwrap();
        wr_u32(&mut ev, 4, 0xff0e_0001).unwrap();
        wr_u32(&mut ev, 8, 0x21).unwrap();
        ev[32] = 7;
        assert_eq!(event_vm(EV_POST_EVENT, &ev, 128), Some(1));
        assert_eq!(event_client(EV_POST_EVENT, &ev), Some(0xc1a1_0002));
        let mut out = [0u8; 64];
        let n = translate_event(EV_POST_EVENT, &ev, 0xc1d0_0002, true, 128, &mut out).unwrap();
        assert_eq!(n, 33);
        assert_eq!(rd_u32(&out, 0), Some(0xc1d0_0002));
        assert_eq!(out[4..33], ev[4..33]);
        assert!(translate_event(EV_POST_EVENT, &ev, 1, true, 128, &mut out[..32]).is_none());
    }

    #[test]
    fn event_pointer_reaches_only_its_vm() {
        for ptr in [0xffff_c68a_1da8_5900u64, 0x7ff6_0000_1000, 0xff12_3456_789a_bcd0] {
            let tagged = tag_event_ptr(1, ptr).unwrap();
            assert_ne!(tagged, ptr);
            let mut ev = [0u8; 40];
            wr_u32(&mut ev, 8, RUNLIST_PREEMPT_COMPLETE).unwrap();
            wr_u32(&mut ev, 24, 8).unwrap();
            ev[29..37].copy_from_slice(&tagged.to_le_bytes());
            let mut out = [0u8; 64];
            // The sender gets its own pointer back.
            wr_u32(&mut ev, 0, 0xc1a1_0002).unwrap();
            assert_eq!(event_vm(EV_POST_EVENT, &ev, 128), Some(1));
            assert_eq!(translate_event(EV_POST_EVENT, &ev, 7, true, 128, &mut out), Some(40));
            assert_eq!(rd_u64(&out, 29), Some(ptr));
            // Another VM gets nothing.
            wr_u32(&mut ev, 0, 0xc1a3_0002).unwrap();
            assert_eq!(event_vm(EV_POST_EVENT, &ev, 128), None);
            assert!(translate_event(EV_POST_EVENT, &ev, 7, true, 128, &mut out).is_none());
            // Neither does anyone get a pointer without a tag or a cut one.
            wr_u32(&mut ev, 0, 0xc1a1_0002).unwrap();
            assert_eq!(event_vm(EV_POST_EVENT, &ev[..36], 128), None);
            ev[29..37].copy_from_slice(&ptr.to_le_bytes());
            assert_eq!(event_vm(EV_POST_EVENT, &ev, 128), None);
        }
        assert_eq!(tag_event_ptr(1, 0), Some(0));
        assert_eq!(tag_event_ptr(0, 0x1000), None);
        // A guest cannot put in a tag of its own.
        assert_eq!(tag_event_ptr(1, (3 << 57) | 0x1000), None);
    }

    #[test]
    fn events_of_the_host_stay_there() {
        let mut ev = [0u8; 48];
        for client in [0xc1d0_0001, 0xc1a0_0001, 0xc1c1_0001, 0] {
            wr_u32(&mut ev, 0, client).unwrap();
            assert_eq!(event_vm(EV_POST_EVENT, &ev, 128), None, "{client:x}");
        }
        assert_eq!(event_vm(EV_POST_EVENT, &ev[..28], 128), None);
        assert_eq!(event_vm(0x1020, &ev, 128), None);
        wr_u32(&mut ev, 4, 32 * 128).unwrap();
        assert_eq!(event_vm(EV_RC_TRIGGERED, &ev, 128), None);
    }

    #[test]
    fn rc_triggered_gets_the_guest_channel_and_layout() {
        let mut ev = [0u8; 60];
        for (v, off) in (1u32..12).zip((0usize..).step_by(4)) {
            wr_u32(&mut ev, off, v).unwrap();
        }
        wr_u32(&mut ev, 4, 2 * 128 + 0x12).unwrap();
        wr_u32(&mut ev, 44, 12).unwrap(); // rcJournalBufferSize
        assert_eq!(event_vm(EV_RC_TRIGGERED, &ev, 128), Some(3));
        assert_eq!(event_vm(EV_RC_TRIGGERED, &ev, 64), Some(5));
        assert_eq!(event_vm(EV_RC_TRIGGERED, &ev, 0), None);
        for (r620, len) in [(true, 68), (false, 48)] {
            let mut out = [0xffu8; 80];
            assert_eq!(translate_event(EV_RC_TRIGGERED, &ev, 0, r620, 128, &mut out), Some(len));
            assert_eq!(rd_u32(&out, 4), Some(0x12));
            assert_eq!(out[8..41], ev[8..41]);
            assert!(out[41..len].iter().all(|b| *b == 0));
        }
    }
}
