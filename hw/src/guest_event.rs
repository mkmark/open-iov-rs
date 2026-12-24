//! Firmware events for guests.
//!
//! The firmware reports to one RM, the host module. An event that belongs to a
//! guest is rewritten to the guest's own handles and channel numbers, in the
//! layout of the guest's driver, and put on the guest's status queue.

use crate::rpc_codec::{EV_POST_EVENT, EV_RC_TRIGGERED};

/// `hClient` of host clients made for VM `n` is `HOST_CLIENT_BASE + (n << 16) + k`.
const HOST_CLIENT_BASE: u32 = 0xc1a0_0000;
/// Channel numbers of each VM.
const CHIDS_PER_VM: u32 = 128;
/// Most VMs on one GPU.
const MAX_VMS: u32 = 24;

/// `rpc_post_event_v17_00` up to `eventData`.
const POST_EVENT_LEN: usize = 29;
/// `rpc_rc_triggered_v17_02` of 570.144 up to and including `rcJournalBufferSize`.
const RC_LEN_570: usize = 48;
/// The same in R620, with the fields below.
const RC_LEN_R620: usize = 68;
/// Both layouts are the same up to and including `bCallbackNeeded`.
const RC_COMMON: usize = 41;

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
/// that guests do not get.
#[must_use]
pub fn event_vm(function: u32, payload: &[u8]) -> Option<u32> {
    let vm = match function {
        EV_POST_EVENT if payload.len() >= POST_EVENT_LEN => {
            rd_u32(payload, 0)?.checked_sub(HOST_CLIENT_BASE)? >> 16
        }
        EV_RC_TRIGGERED if payload.len() >= RC_LEN_570 => {
            (rd_u32(payload, 4)? / CHIDS_PER_VM).checked_add(1)?
        }
        _ => return None,
    };
    (1..=MAX_VMS).contains(&vm).then_some(vm)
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
    out: &mut [u8],
) -> Option<usize> {
    event_vm(function, payload)?;
    if function == EV_POST_EVENT {
        let out = out.get_mut(..payload.len())?;
        out.copy_from_slice(payload);
        wr_u32(out, 0, client)?;
        return Some(payload.len());
    }
    // The journal is left out: its records differ between driver versions.
    let len = if r620 { RC_LEN_R620 } else { RC_LEN_570 };
    let out = out.get_mut(..len)?;
    out.fill(0);
    out.get_mut(..RC_COMMON)?
        .copy_from_slice(payload.get(..RC_COMMON)?);
    wr_u32(out, 4, rd_u32(payload, 4)? % CHIDS_PER_VM)?;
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
        wr_u32(&mut ev, 8, 0x8b).unwrap();
        ev[32] = 7;
        assert_eq!(event_vm(EV_POST_EVENT, &ev), Some(1));
        assert_eq!(event_client(EV_POST_EVENT, &ev), Some(0xc1a1_0002));
        let mut out = [0u8; 64];
        let n = translate_event(EV_POST_EVENT, &ev, 0xc1d0_0002, true, &mut out).unwrap();
        assert_eq!(n, 33);
        assert_eq!(rd_u32(&out, 0), Some(0xc1d0_0002));
        assert_eq!(out[4..33], ev[4..33]);
        assert!(translate_event(EV_POST_EVENT, &ev, 1, true, &mut out[..32]).is_none());
    }

    #[test]
    fn events_of_the_host_stay_there() {
        let mut ev = [0u8; 48];
        for client in [0xc1d0_0001, 0xc1a0_0001, 0xc1b9_0001, 0] {
            wr_u32(&mut ev, 0, client).unwrap();
            assert_eq!(event_vm(EV_POST_EVENT, &ev), None, "{client:x}");
        }
        assert_eq!(event_vm(EV_POST_EVENT, &ev[..28]), None);
        assert_eq!(event_vm(0x1020, &ev), None);
        wr_u32(&mut ev, 4, 24 * 128).unwrap();
        assert_eq!(event_vm(EV_RC_TRIGGERED, &ev), None);
    }

    #[test]
    fn rc_triggered_gets_the_guest_channel_and_layout() {
        let mut ev = [0u8; 60];
        for (v, off) in (1u32..12).zip((0usize..).step_by(4)) {
            wr_u32(&mut ev, off, v).unwrap();
        }
        wr_u32(&mut ev, 4, 2 * 128 + 0x12).unwrap();
        wr_u32(&mut ev, 44, 12).unwrap(); // rcJournalBufferSize
        assert_eq!(event_vm(EV_RC_TRIGGERED, &ev), Some(3));
        for (r620, len) in [(true, 68), (false, 48)] {
            let mut out = [0xffu8; 80];
            assert_eq!(translate_event(EV_RC_TRIGGERED, &ev, 0, r620, &mut out), Some(len));
            assert_eq!(rd_u32(&out, 4), Some(0x12));
            assert_eq!(out[8..41], ev[8..41]);
            assert!(out[41..len].iter().all(|b| *b == 0));
        }
    }
}
