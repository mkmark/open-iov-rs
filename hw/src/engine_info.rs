//! Engine to runlist map from `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE`.
//!
//! The firmware returns work submit tokens without the runlist. With one channel
//! ID space per runlist, two channels of a guest can share an ID, so the runlist
//! has to come from the engine of the channel.

/// `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE`.
pub const CTRL_FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
/// Size of its parameters: 12 bytes and 32 entries.
pub const DEVICE_INFO_PARAMS: usize = 12 + MAX_ENTRIES * ENTRY;
/// Slots of the map; `NV2080_ENGINE_TYPE` values above `0x3f` are not mapped.
pub const ENGINE_SLOTS: usize = 64;
/// Marks an engine that is not in the table.
pub const NO_RUNLIST: u8 = 0xff;

const MAX_ENTRIES: usize = 32;
const ENTRY: usize = 100;
/// `engineData[ENGINE_INFO_TYPE_RM_ENGINE_TYPE]`.
const OFF_ENGINE: usize = 8;
/// `engineData[ENGINE_INFO_TYPE_RUNLIST]`.
const OFF_RUNLIST: usize = 12;

fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes(s.try_into().ok()?))
}

/// `NV2080_ENGINE_TYPE` of an `RM_ENGINE_TYPE`, for engines with channels.
fn nv2080_engine(rm: u32) -> Option<u32> {
    let (first, nv2080) = match rm {
        0x01..=0x12 => (0x01, 0x01), // GR0-7, COPY0-9
        0x13..=0x1c => (0x13, 0x34), // COPY10-19
        0x1d..=0x24 => (0x1d, 0x13), // NVDEC0-7
        0x25..=0x27 => (0x25, 0x1b), // NVENC0-2
        0x28 => (0x28, 0x3f),        // NVENC3
        0x31 => (0x31, 0x26),        // SEC2
        0x36..=0x3d => (0x36, 0x2b), // NVJPEG0-7
        0x3e => (0x3e, 0x33),        // OFA0
        0x3f => (0x3f, 0x3e),        // OFA1
        _ => return None,
    };
    rm.checked_sub(first)?.checked_add(nv2080)
}

/// Fills `map`, indexed by `NV2080_ENGINE_TYPE`, from the parameters of a reply
/// and returns the number of engines found.
pub fn engine_runlists(params: &[u8], map: &mut [u8; ENGINE_SLOTS]) -> usize {
    map.fill(NO_RUNLIST);
    let count = rd_u32(params, 4)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0)
        .min(MAX_ENTRIES);
    let mut found = 0usize;
    for entry in params.get(12..).unwrap_or(&[]).chunks_exact(ENTRY).take(count) {
        let slot = rd_u32(entry, OFF_ENGINE)
            .and_then(nv2080_engine)
            .and_then(|e| usize::try_from(e).ok())
            .and_then(|e| map.get_mut(e));
        let runlist = rd_u32(entry, OFF_RUNLIST).and_then(|r| u8::try_from(r).ok());
        if let (Some(slot), Some(runlist)) = (slot, runlist) {
            *slot = runlist;
            found = found.saturating_add(1);
        }
    }
    found
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn maps_engines_to_runlists() {
        let mut p = [0u8; DEVICE_INFO_PARAMS];
        // GR0, COPY2, COPY3, NVDEC0, NVENC0, OFA0, and an engine without channels
        let table = [(1u32, 0u32), (0xb, 1), (0xc, 2), (0x1d, 3), (0x25, 6), (0x3e, 5), (0x2d, 9)];
        p[4..8].copy_from_slice(&7u32.to_le_bytes());
        for (i, (engine, runlist)) in table.into_iter().enumerate() {
            let at = 12 + i * ENTRY;
            p[at + 8..at + 12].copy_from_slice(&engine.to_le_bytes());
            p[at + 12..at + 16].copy_from_slice(&runlist.to_le_bytes());
        }
        let mut map = [0u8; ENGINE_SLOTS];
        assert_eq!(engine_runlists(&p, &mut map), 6);
        for (engine, runlist) in [(1, 0), (0xb, 1), (0xc, 2), (0x13, 3), (0x1b, 6), (0x33, 5)] {
            assert_eq!(map[engine], runlist);
        }
        assert_eq!(map.iter().filter(|&&r| r != NO_RUNLIST).count(), 6);
    }

    #[test]
    fn short_or_hostile_tables_do_not_overrun() {
        let mut map = [0u8; ENGINE_SLOTS];
        assert_eq!(engine_runlists(&[], &mut map), 0);
        assert_eq!(map, [NO_RUNLIST; ENGINE_SLOTS]);
        let mut p = [0xffu8; DEVICE_INFO_PARAMS];
        assert_eq!(engine_runlists(&p, &mut map), 0);
        p[8..12].fill(0);
        assert_eq!(engine_runlists(&p[..50], &mut map), 0);
    }
}
