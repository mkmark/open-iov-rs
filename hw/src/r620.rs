//! Guest-side codec for R620 and later drivers (checked against 621.73.07).
//!
//! The host firmware stays 570.144 and the mediator in [`crate::mdev_rpc`]
//! keeps working on 570 layouts. This module translates at the edge:
//!
//! - queue framing: the `GSP ` argument block, MSGQ 2.0 headers and MCTP v2
//!   records (0x18-byte element header, no checksum, no sequence number);
//! - the GMCAPI init command, whose reply carries the static info as NVKV words;
//! - RPC payloads whose layout differs between R620 and 570.
//!
//! [`translate_request`] turns an R620 request into the 570 form, or answers it
//! in place; [`translate_reply`] turns the 570 reply back, using the guest's
//! request as the template so that every reply has the size the guest asked for.

use crate::mdev_rpc::{
    NV_ERR_GENERIC, NV_ERR_NOT_SUPPORTED, RPC_FN_ALLOC_MEMORY, RPC_FN_GSP_RM_ALLOC,
    RPC_FN_GSP_RM_CONTROL,
};
use crate::rpc_codec::MAX_RPC_PAYLOAD_SINGLE;

/// Size of the `GSP_ARGUMENTS_CACHED` prefix that [`parse_args`] reads.
pub const ARGS_LEN: usize = 72;
/// Queue element size.
pub const ELEM_SIZE: usize = 4096;
/// Largest record: 16 elements.
pub const MAX_RECORD: usize = 65536;
/// Size of the MCTP v2 element header.
pub const ELEM_HDR: usize = 0x18;
/// Size of the VRPC message header.
pub const VRPC_HDR: usize = 32;
/// Largest RPC payload in one record; longer ones use continuation records.
pub const MAX_PAYLOAD: usize = MAX_RECORD - ELEM_HDR - VRPC_HDR;
/// Size of the GMCAPI message header.
pub const GMCAPI_HDR: usize = 40;
/// Size of the MSGQ 2.0 transmit header.
pub const TX_HDR: usize = 32;

/// GMCAPI command: initialise GSP-RM and return the static info.
pub const GMCAPI_GSP_INIT: u32 = 0x0001_0001;
/// GMCAPI command: suspend GSP-RM. It has no reply.
pub const GMCAPI_GSP_SUSPEND: u32 = 0x0001_0004;

const ARGS_MAGIC: u32 = 0x2050_5347; // "GSP "
const MCTP_MAGIC: u32 = 0x4d43_5450; // "MCTP"
const MCTP_HEADER: u32 = 0xc000_0001; // start and end of message, version 1
const NVDM_RPC: u32 = 0x2510_de7e;
const NVDM_GMCAPI: u32 = 0x2610_de7e;
const VRPC_VERSION: u32 = 0x0300_0000;
const VRPC_SIGNATURE: u32 = 0x4350_5256; // "VRPC"
const GMCAPI_RESPONSE: u32 = 0x0100_0000;
const GMCAPI_ID_MASK: u32 = 0x00ff_ffff;
/// VGX RPC version the guest uses to pick its `ALLOC_MEMORY` layout (48.12).
const VGX_VERSION: u32 = 0x300c_0000;

const CTRL_HDR: usize = 40;
const CTRL_HDR_570: usize = 24;
const ALLOC_HDR: usize = 32;
/// Length of the 570.144 `GspStaticConfigInfo`.
const SCI_LEN: usize = 1656;

/// `NV_CHANNEL_ALLOC_PARAMS` sizes: R620 inserts `hHandleVASpace` at offset 32.
const CHAN_PARAMS: usize = 376;
const CHAN_PARAMS_570: usize = 368;

const RUSD_INIT: u32 = 0x2080_0afe;
/// `NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION`; the event number is its first field.
const EVENT_SET_NOTIFICATION: u32 = 0x2080_0301;
/// `NV2080_NOTIFIERS_MAXCOUNT` of 570.
const NOTIFIERS_570: u32 = 197;
/// `MMU_VIDMEM_ACCESS_BIT_BUFFER`. The unit records the VRAM accesses of the
/// whole GPU, so no guest gets one. UVM of R620 on Linux refuses the GPU if the
/// allocation fails, but uses the buffer only in a test: say that it exists.
const ACCESS_BIT_BUFFER: u32 = 0xc763;
/// Says whether the guest has memory with ZBC clears (`0x2080_0a69` in 570). The
/// firmware may flush the ZBC table, which all guests share, when none has, so no
/// guest may say so. R620 fails the memory allocation if this fails; 570 does not.
const SET_ZBC_REFERENCED: u32 = 0x0080_200a;
const PCE_CONFIG: u32 = 0x2080_2a0f;
const NVENC_CAPS: u32 = 0x0080_1b02;
const DEVICE_INFO: u32 = 0x2080_1112;
const KERNEL_INTR: u32 = 0x2080_0a5c;
const STATIC_INTR: u32 = 0x2080_170e;
const SM_ORDER_ALL: u32 = 0x2080_0a22;
const SM_ORDER: u32 = 0x2080_121b;
const FLOORSWEEPING: u32 = 0x2080_0a26;
const GR_INFO: u32 = 0x2080_0a2a;
const PPC_MASKS: u32 = 0x2080_0a30;
const REG_ACCESS_MAP: u32 = 0x2080_0a41;
const GPU_INFO: u32 = 0x2080_0102;
const GPU_CACHED_INFO: u32 = 0x2080_0182;
const FB_INFO: u32 = 0x2080_1303;
const DISPLAY_STATIC: u32 = 0x2080_0a01;
const CARVEOUT_REGIONS: u32 = 0x2080_1360;

/// `disabledGinMessage` of the interrupt tables: no such message.
const NO_GIN_MESSAGE: u32 = 511;

/// Controls that GSP firmware 570.144 does not have. Forwarding them returns an
/// error that fails the guest's init, so they succeed with unchanged params.
const R620_ONLY_CTRLS: [u32; 107] = [
    0x0073_0118, 0x0073_0119, 0x0073_011b, 0x0073_011c, 0x0073_0260, 0x0073_0280,
    0x0073_0281, 0x0073_0282, 0x0073_028d, 0x0073_028e, 0x0073_0299, 0x0073_029b,
    0x0073_02a0, 0x0073_02b2, 0x0073_1174, 0x0073_1175, 0x0073_1177, 0x0073_1178,
    0x0073_1180, 0x0073_138d, 0x0073_138f, 0x0073_1391, 0x0073_1392, 0x0080_2046,
    0x2080_01f2, 0x2080_01fd, 0x2080_0a00, 0x2080_0a0f, 0x2080_0af6, 0x2080_0b03,
    0x2080_0b05, 0x2080_0b07, 0x2080_0b12, 0x2080_0b13, 0x2080_0b14, 0x2080_0b15,
    0x2080_0b20, 0x2080_0b21, 0x2080_0b23, 0x2080_0b24, 0x2080_0b9c, 0x2080_0bad,
    0x2080_1037, 0x2080_1110, 0x2080_123e, 0x2080_132a, 0x2080_1360, 0x2080_1361,
    0x2080_1364, 0x2080_1365, 0x2080_170f, 0x2080_182d, 0x2080_1831, 0x2080_1832,
    0x2080_1833, 0x2080_1834, 0x2080_1836, 0x2080_1837, 0x2080_183d, 0x2080_1840,
    0x2080_2069, 0x2080_2214, 0x2080_2a13, 0x2080_2a14, 0x2080_3045, 0x2080_308b,
    0x2080_308c, 0x2080_308d, 0x2080_3091, 0x2080_3092, 0x2080_3095, 0x2080_3097,
    0x2080_3098, 0x2080_3099, 0x2080_309a, 0x2080_309b, 0x2080_309c, 0x2080_309e,
    0x2080_309f, 0x2080_30a3, 0x2080_30a6, 0x2080_30a7, 0x2080_30f9, 0x2080_3402,
    0x2080_3403, 0x2080_3404, 0x2080_3405, 0x2080_3406, 0x2080_3606, 0x2080_400f,
    0x2080_4011, 0x2080_4012, 0x2080_4013, 0x2080_4014, 0x2080_81f3, 0x2080_81f4,
    0x2080_81f5, 0x208f_0510, 0x208f_0511, 0x208f_0512, 0x208f_051a, 0x208f_051b,
    0x83de_022d, 0x83de_022e, 0x83de_0329, 0x90e7_0102, 0xb0cc_011d,
];

/// Controls whose parameters changed size or meaning and that a GA102 guest
/// does not need from the firmware (`NVLink`, MIG, vGPU manager, display,
/// host-changing copy-engine setup). Answered like [`R620_ONLY_CTRLS`].
const R620_RESIZED_CTRLS: [u32; 91] = [
    0x0000_0104, 0x0000_013b, 0x0000_0214, 0x0000_0286, 0x0000_0502, 0x0073_010c,
    0x0073_1158, 0x0073_1360, 0x0073_138c, 0x0080_1110, 0x00f1_0001, 0x00f8_0102,
    0x00fb_0101, 0x00fd_0106, 0x2080_0110, 0x2080_012f, 0x2080_0168, 0x2080_0185,
    0x2080_019b, 0x2080_01a3, 0x2080_030a, 0x2080_0a46, 0x2080_0a4e, 0x2080_0a62,
    0x2080_0a63, 0x2080_0a64, 0x2080_0a7a, 0x2080_0a7d, 0x2080_0a83, 0x2080_0a85,
    0x2080_0a86, 0x2080_0a87, 0x2080_0a8d, 0x2080_0a90, 0x2080_0a93, 0x2080_0a95,
    0x2080_0ac6, 0x2080_110e, 0x2080_120f, 0x2080_1228, 0x2080_1320, 0x2080_1342,
    0x2080_2a05, 0x2080_2a0d, 0x2080_3001, 0x2080_3002, 0x2080_3003, 0x2080_3004,
    0x2080_3005, 0x2080_3014, 0x2080_3015, 0x2080_3028, 0x2080_3029, 0x2080_3039,
    0x2080_303b, 0x2080_303f, 0x2080_3044, 0x2080_3050, 0x2080_3051, 0x2080_3074,
    0x2080_3081, 0x2080_3082, 0x2080_3083, 0x2080_3085, 0x2080_3086, 0x2080_3087,
    0x2080_3089, 0x2080_308e, 0x2080_308f, 0x2080_3504, 0x2080_4001, 0x2080_4003,
    0x2080_4004, 0x2080_4006, 0x208f_1903, 0x30f1_0103, 0x30f1_0104, 0x30f1_0106,
    0xa081_0101, 0xa081_0102, 0xa081_0103, 0xa081_0104, 0xa081_0105, 0xa081_0111,
    0xa081_011c, 0xb0cc_0203, 0xc56f_010b, 0xc637_0101, 0xc637_0103, 0xc637_0105,
    0xc637_0106,
];

// ---------------------------------------------------------------------------
// Bounds-checked access
// ---------------------------------------------------------------------------

fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([*s.first()?, *s.get(1)?]))
}

fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    let lo = rd_u16(b, off)?;
    let hi = rd_u16(b, off.checked_add(2)?)?;
    Some((u32::from(hi) << 16) | u32::from(lo))
}

fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    let lo = rd_u32(b, off)?;
    let hi = rd_u32(b, off.checked_add(4)?)?;
    Some((u64::from(hi) << 32) | u64::from(lo))
}

fn wr_bytes(b: &mut [u8], off: usize, src: &[u8]) -> Option<()> {
    let dst = b.get_mut(off..off.checked_add(src.len())?)?;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s;
    }
    Some(())
}

fn wr_u32(b: &mut [u8], off: usize, v: u32) -> Option<()> {
    wr_bytes(b, off, &v.to_le_bytes())
}

fn wr_u64(b: &mut [u8], off: usize, v: u64) -> Option<()> {
    wr_bytes(b, off, &v.to_le_bytes())
}

/// Copies `len` bytes from `src[s..]` to `dst[d..]`.
fn copy(dst: &mut [u8], d: usize, src: &[u8], s: usize, len: usize) -> Option<()> {
    wr_bytes(dst, d, src.get(s..s.checked_add(len)?)?)
}

fn at(base: usize, index: usize, stride: usize) -> usize {
    base.saturating_add(index.saturating_mul(stride))
}

fn to_u32(v: usize) -> Option<u32> {
    u32::try_from(v).ok()
}

// ---------------------------------------------------------------------------
// Queue framing
// ---------------------------------------------------------------------------

/// Message queue arguments from the R620 argument block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueArgs {
    /// Guest physical address of the queue page table.
    pub shared_mem_pa: u64,
    /// Offset of the command queue in the shared memory.
    pub cmd_queue_off: u64,
    /// Offset of the status queue in the shared memory.
    pub stat_queue_off: u64,
    /// Number of 4 KiB pages in the shared memory.
    pub pte_count: u32,
}

/// Parses `GSP_ARGUMENTS_CACHED` of an R620 guest.
///
/// Returns `None` if the magic is absent (an older guest) or if the guest asks
/// for a framing this module does not implement (encryption, other sizes).
#[must_use]
pub fn parse_args(b: &[u8]) -> Option<QueueArgs> {
    let framing_ok = rd_u32(b, 0)? == ARGS_MAGIC
        && rd_u64(b, 16)? & 1 == 0
        && usize::try_from(rd_u32(b, 48)?).ok()? == ELEM_HDR
        && usize::try_from(rd_u32(b, 52)?).ok()? == ELEM_SIZE
        && usize::try_from(rd_u32(b, 56)?).ok()? == MAX_RECORD;
    if !framing_ok {
        return None;
    }
    Some(QueueArgs {
        shared_mem_pa: rd_u64(b, 24)?,
        cmd_queue_off: rd_u64(b, 32)?,
        stat_queue_off: rd_u64(b, 40)?,
        pte_count: rd_u32(b, 68)?,
    })
}

/// Tells whether an argument block starts with the R620 magic.
#[must_use]
pub fn is_r620_args(b: &[u8]) -> bool {
    rd_u32(b, 0) == Some(ARGS_MAGIC)
}

/// Builds the MSGQ 2.0 transmit header of a queue of `size` bytes whose
/// elements start at `entry_off`. Head and tail live in BAR0 registers.
#[must_use]
pub fn encode_tx_header(size: u32, entry_off: u32) -> Option<[u8; TX_HDR]> {
    let elem = to_u32(ELEM_SIZE)?;
    let count = size.checked_sub(entry_off)?.checked_div(elem)?;
    if count == 0 {
        return None;
    }
    let mut h = [0u8; TX_HDR];
    wr_u32(&mut h, 0, 2)?; // major 2, minor 0
    wr_u32(&mut h, 4, size)?;
    wr_u32(&mut h, 8, elem)?;
    wr_u32(&mut h, 12, count)?;
    wr_u32(&mut h, 16, entry_off)?;
    Some(h)
}

/// Message type of a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    /// A VRPC message.
    Rpc,
    /// A GMCAPI message.
    Gmcapi,
}

/// Location and identity of the message in a command queue record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record {
    /// Message type.
    pub kind: RecordKind,
    /// Number of queue elements the record occupies.
    pub elem_count: u32,
    /// RPC function, or GMCAPI command id.
    pub function: u32,
    /// RPC sequence number (0 for GMCAPI, which has its own in the header).
    pub rpc_seq: u32,
    /// Offset of the message payload. For GMCAPI it includes the GMCAPI header.
    pub payload_off: usize,
    /// Length of the message payload.
    pub payload_len: usize,
}

/// Decodes the header of a record from its first queue element.
#[must_use]
pub fn decode_record(first: &[u8]) -> Option<Record> {
    let total = usize::try_from(rd_u32(first, 4)?).ok()?;
    let body = usize::try_from(rd_u32(first, 0x10)?).ok()?;
    if rd_u32(first, 0)? != MCTP_MAGIC || total > MAX_RECORD || body > total.checked_sub(ELEM_HDR)?
    {
        return None;
    }
    let elem_count = to_u32(total.div_ceil(ELEM_SIZE))?;
    match rd_u32(first, 0xc)? {
        NVDM_RPC => {
            let avail = body.checked_sub(VRPC_HDR)?;
            let function = rd_u32(first, 0x24)?;
            let payload_off = ELEM_HDR.saturating_add(VRPC_HDR);
            let len = usize::try_from(rd_u32(first, 0x20)?).ok()?;
            let mut payload_len = len.checked_sub(VRPC_HDR)?;
            if rd_u32(first, 0x1c)? != VRPC_SIGNATURE || payload_len > avail {
                return None;
            }
            // rpcRmApiAlloc writes the length of the alloc header only.
            if function == RPC_FN_GSP_RM_ALLOC && payload_len >= ALLOC_HDR {
                let params = usize::try_from(rd_u32(first, payload_off.saturating_add(20))?).ok()?;
                let full = ALLOC_HDR.checked_add(params)?;
                let room = total
                    .checked_next_multiple_of(ELEM_SIZE)?
                    .checked_sub(payload_off)?;
                if full <= room {
                    payload_len = payload_len.max(full);
                }
            }
            Some(Record {
                kind: RecordKind::Rpc,
                elem_count,
                function,
                rpc_seq: rd_u32(first, 0x30)?,
                payload_off,
                payload_len,
            })
        }
        NVDM_GMCAPI if body >= GMCAPI_HDR => Some(Record {
            kind: RecordKind::Gmcapi,
            elem_count,
            function: rd_u32(first, ELEM_HDR)? & GMCAPI_ID_MASK,
            rpc_seq: 0,
            payload_off: ELEM_HDR,
            payload_len: body,
        }),
        _ => None,
    }
}

/// Writes the element header and clears the padding of the last element.
/// Returns the padded record length.
fn finish_record(out: &mut [u8], nvdm: u32, body: usize) -> Option<usize> {
    let total = ELEM_HDR.checked_add(body)?;
    let padded = total.checked_next_multiple_of(ELEM_SIZE)?;
    if padded > MAX_RECORD {
        return None;
    }
    out.get_mut(total..padded)?.fill(0);
    wr_u32(out, 0, MCTP_MAGIC)?;
    wr_u32(out, 4, to_u32(total)?)?;
    wr_u32(out, 8, MCTP_HEADER)?;
    wr_u32(out, 0xc, nvdm)?;
    wr_u32(out, 0x10, to_u32(body)?)?;
    wr_u32(out, 0x14, 0)?;
    Some(padded)
}

/// Encodes an RPC reply record. Returns its length, a multiple of [`ELEM_SIZE`].
#[must_use]
pub fn encode_rpc(
    function: u32,
    rpc_result: u32,
    rpc_seq: u32,
    payload: &[u8],
    out: &mut [u8],
) -> Option<usize> {
    let body = VRPC_HDR.checked_add(payload.len())?;
    let hdr = [
        VRPC_VERSION,
        VRPC_SIGNATURE,
        to_u32(body)?,
        function,
        rpc_result,
        rpc_result,
        rpc_seq,
        0,
    ];
    for (i, w) in hdr.iter().enumerate() {
        wr_u32(out, at(ELEM_HDR, i, 4), *w)?;
    }
    wr_bytes(out, ELEM_HDR.saturating_add(VRPC_HDR), payload)?;
    finish_record(out, NVDM_RPC, body)
}

/// Encodes the reply to the GMCAPI message `req`.
///
/// `static_info` is the 570.144 `GspStaticConfigInfo`, already restricted to the
/// guest's slice. It is sent as NVKV words; `None` sends an empty reply.
#[must_use]
pub fn encode_gmcapi_reply(
    req: &[u8],
    status: u32,
    static_info: Option<&[u8]>,
    out: &mut [u8],
) -> Option<usize> {
    let data = ELEM_HDR.saturating_add(GMCAPI_HDR);
    let size = match static_info {
        Some(sci) => encode_static_info(sci, out.get_mut(data..)?)?,
        None => 0,
    };
    out.get_mut(ELEM_HDR..data)?.fill(0);
    let id = rd_u32(req, 0)? & GMCAPI_ID_MASK;
    wr_u32(out, ELEM_HDR, id | GMCAPI_RESPONSE)?;
    wr_u32(out, ELEM_HDR.saturating_add(4), to_u32(size)?)?;
    wr_u64(out, ELEM_HDR.saturating_add(8), rd_u64(req, 8)?)?;
    wr_u32(out, ELEM_HDR.saturating_add(16), status)?;
    finish_record(out, NVDM_GMCAPI, GMCAPI_HDR.checked_add(size)?)
}

// ---------------------------------------------------------------------------
// Static info as NVKV
// ---------------------------------------------------------------------------

/// Writes NVKV words: `(value or count) << 32 | op << 28 | index << 16 | key`.
struct Nvkv<'a> {
    out: &'a mut [u8],
    pos: usize,
}

impl Nvkv<'_> {
    fn word(&mut self, w: u64) -> Option<()> {
        wr_u64(self.out, self.pos, w)?;
        self.pos = self.pos.checked_add(8)?;
        Some(())
    }

    fn head(&mut self, op: u64, index: u16, key: u16, val: u32) -> Option<()> {
        let index = u64::from(index & 0xfff);
        self.word((u64::from(val) << 32) | (op << 28) | (index << 16) | u64::from(key))
    }

    fn imm32(&mut self, index: u16, key: u16, val: u32) -> Option<()> {
        self.head(0, index, key, val)
    }

    fn u64(&mut self, index: u16, key: u16, val: u64) -> Option<()> {
        self.head(2, index, key, 1)?;
        self.word(val)
    }

    fn bytes(&mut self, key: u16, val: &[u8]) -> Option<()> {
        self.head(3, 0, key, to_u32(val.len())?)?;
        let next = self
            .pos
            .checked_add(val.len().checked_next_multiple_of(8)?)?;
        self.out.get_mut(self.pos..next)?.fill(0);
        wr_bytes(self.out, self.pos, val)?;
        self.pos = next;
        Some(())
    }

    fn array64(&mut self, key: u16, vals: &[u64]) -> Option<()> {
        self.head(5, 0, key, to_u32(vals.len())?)?;
        for v in vals {
            self.word(*v)?;
        }
        Some(())
    }
}

/// First `RM_ENGINE_TYPE` and count of each `NVGMC_ENGINE_TYPE`, starting with
/// GR at index 1. The numbering is the same in 570.144 and 621.73.07.
const ENGINE_RANGES: [(u32, u32); 20] = [
    (0, 0),   // none
    (1, 8),   // GR
    (9, 20),  // COPY
    (29, 8),  // NVDEC
    (37, 4),  // NVENC
    (41, 1),  // VP
    (42, 1),  // ME
    (43, 1),  // PPP
    (44, 1),  // MPEG
    (45, 1),  // SW
    (46, 1),  // TSEC
    (47, 1),  // VIC
    (48, 1),  // MP
    (49, 1),  // SEC2
    (50, 1),  // HOST
    (51, 1),  // DPU
    (52, 1),  // PMU
    (53, 1),  // FBFLCN
    (54, 8),  // NVJPEG
    (62, 2),  // OFA
];

fn engine_masks(sci: &[u8]) -> Option<[u64; 20]> {
    let lo = rd_u64(sci, 1204)?;
    let mut masks = [0u64; 20];
    for (m, (first, count)) in masks.iter_mut().zip(ENGINE_RANGES) {
        let all = 1u64.checked_shl(count)?.checked_sub(1)?;
        *m = lo.checked_shr(first)? & all;
    }
    Some(masks)
}

/// Encodes the 570.144 static info as NVKV. Returns the number of bytes.
///
/// The chip's serial identity (ECID, PDI) is left out: it is the host's, and
/// the guest accepts its absence.
fn encode_static_info(sci: &[u8], out: &mut [u8]) -> Option<usize> {
    const SKU: usize = 292;
    const REGIONS: usize = 344;
    if sci.len() < SCI_LEN {
        return None;
    }
    let bit = |off: usize, n: u32| -> Option<u64> {
        Some(if *sci.get(off)? != 0 {
            1u64.checked_shl(n)?
        } else {
            0
        })
    };
    let mut kv = Nvkv { out, pos: 0 };

    for (key, off) in [(0x2000, 1260usize), (0x2001, 1324)] {
        let name = sci.get(off..off.checked_add(63)?)?;
        let len = name.iter().position(|&c| c == 0).unwrap_or(name.len());
        let mut z = [0u8; 64];
        wr_bytes(&mut z, 0, name.get(..len)?)?;
        kv.bytes(key, z.get(..len.checked_add(1)?)?)?;
    }
    kv.bytes(0x2002, sci.get(36..52)?)?; // GID

    for (key, rel) in [(0x0001, 0usize), (0x0002, 20), (0x0003, 44)] {
        kv.imm32(0, key, rd_u32(sci, SKU.checked_add(rel)?)?)?;
    }
    for (key, rel, len) in [
        (0x2003, 4usize, 9usize), // chipSKU
        (0x2004, 13, 5),          // chipSKUMod
        (0x2005, 24, 5),          // project
        (0x2006, 29, 5),          // projectSKU
        (0x2008, 34, 6),          // CDP
        (0x2007, 40, 2),          // projectSKUMod
    ] {
        let off = SKU.checked_add(rel)?;
        kv.bytes(key, sci.get(off..off.checked_add(len)?)?)?;
    }

    for (key, off) in [(0x0ff0, 1600usize), (0x0ff1, 1604), (0x0ff2, 1608)] {
        kv.imm32(0, key, rd_u32(sci, off)?)?;
    }

    // The region count has to come before the regions.
    let regions = u16::try_from(rd_u32(sci, REGIONS)?).ok()?.min(16);
    kv.imm32(0, 0x0010, u32::from(regions))?;
    for i in 0..regions {
        let r = at(REGIONS.saturating_add(8), usize::from(i), 48);
        let flags = bit(r.checked_add(28)?, 0)? // compressed
            | bit(r.checked_add(29)?, 1)? // ISO
            | bit(r.checked_add(30)?, 2)?; // protected
        kv.u64(i, 0x1011, rd_u64(sci, r)?)?;
        kv.u64(i, 0x1012, rd_u64(sci, r.checked_add(8)?)?)?;
        kv.u64(i, 0x1013, rd_u64(sci, r.checked_add(16)?)?)?;
        kv.imm32(i, 0x0011, rd_u32(sci, r.checked_add(24)?)?)?;
        kv.imm32(i, 0x0012, u32::try_from(flags).ok()?)?;
    }

    for (key, off) in [
        (0x1010, 1224usize), // framebuffer length
        (0x1020, 1536),      // BAR1 PDE base
        (0x1021, 1544),      // BAR2 PDE base
        (0x1080, 1640),      // non-WPR heap offset
        (0x1081, 1648),      // FRTS offset
        (0x1200, 1136),      // SR-IOV BAR sizes
        (0x1201, 1144),
        (0x1202, 1152),
    ] {
        kv.u64(0, key, rd_u64(sci, off)?)?;
    }
    kv.imm32(0, 0x0200, rd_u32(sci, 1200)?)?; // sriovMaxGfid
    if *sci.get(1552)? != 0 {
        kv.imm32(0, 0x0050, rd_u32(sci, 1556)?)?; // VBIOS subsystem vendor
        kv.imm32(0, 0x0051, rd_u32(sci, 1560)?)?; // VBIOS subsystem device
    }

    let branding = bit(1517, 0)? // Quadro
        | bit(1518, 1)? // Quadro AD
        | bit(1519, 2)? // NVS
        | bit(1520, 3)? // VGX
        | bit(1523, 4)? // Tesla
        | bit(1522, 5)? // Titan
        | bit(1524, 6)? // mobile
        | bit(1521, 7)?; // GeForce SMB
    kv.u64(0, 0x1000, branding)?;
    // Split of the VA space between server and client RM; poison fuse.
    kv.u64(0, 0x1001, bit(1565, 7)? | bit(1216, 9)?)?;
    kv.array64(0x1100, &engine_masks(sci)?)?;
    kv.imm32(0, 0x0210, VGX_VERSION)?;
    Some(kv.pos)
}

// ---------------------------------------------------------------------------
// Control parameters
// ---------------------------------------------------------------------------

/// R620 and 570.144 parameter sizes of a control that is translated.
fn ctrl_sizes(cmd: u32) -> Option<(usize, usize)> {
    Some(match cmd {
        0x0080_0292 => (804, 404), // class list
        0x0080_1306 => (88, 80),   // compbit store
        NVENC_CAPS => (12, 8),
        GPU_INFO | GPU_CACHED_INFO => (588, 524),
        SM_ORDER_ALL => (81952, 23072),
        FLOORSWEEPING => (11392, 2368),
        GR_INFO => (4032, 3712),
        PPC_MASKS => (2048, 384),
        REG_ACCESS_MAP => (20492, 8204),
        KERNEL_INTR => (2128, 2068),
        0x2080_0ab8 => (5, 3), // PCIe P2P caps
        RUSD_INIT => (16, 8),
        DEVICE_INFO => (3468, 3212),
        SM_ORDER => (10264, 6168),
        FB_INFO => (1028, 460),
        STATIC_INTR => (520, 516),
        PCE_CONFIG => (32, 24),
        0xa06c_0101 | 0xa06f_0103 => (3, 2), // channel scheduling
        _ => return None,
    })
}

/// Calls `f` with the entry offset for each `{u32 index, u32 data}` that fits.
fn info_entries(params: &[u8]) -> impl Iterator<Item = usize> + use<> {
    let max = params.len().saturating_sub(4) >> 3;
    let n = rd_u32(params, 0).and_then(|n| usize::try_from(n).ok());
    (0..n.unwrap_or(0).min(max)).map(|i| at(4, i, 8))
}

/// Number of info indices the 570.144 list of `fw_len` bytes can name.
fn info_limit(fw_len: usize) -> u32 {
    to_u32(fw_len.saturating_sub(4) >> 3).unwrap_or(0)
}

/// Fills the 570 parameters `f` (zeroed) from the guest's `g`.
fn ctrl_request(cmd: u32, g: &[u8], f: &mut [u8]) -> Option<()> {
    match cmd {
        RUSD_INIT => copy(f, 0, g, 8, 8),
        PCE_CONFIG => {
            copy(f, 0, g, 0, 4)?;
            copy(f, 4, g, 8, 20)
        }
        NVENC_CAPS => copy(f, 4, g, 8, 4),
        GPU_INFO | GPU_CACHED_INFO | FB_INFO => {
            // Send an index the firmware does not know as 0, which it does; one
            // unknown index would fail the whole list.
            let limit = info_limit(f.len());
            let mut n = 0u32;
            for off in info_entries(g) {
                if f.get(off..off.checked_add(8)?).is_none() {
                    break;
                }
                let index = rd_u32(g, off)?;
                wr_u32(f, off, if index < limit { index } else { 0 })?;
                n = n.checked_add(1)?;
            }
            wr_u32(f, 0, n)
        }
        SM_ORDER_ALL | FLOORSWEEPING | GR_INFO | PPC_MASKS | REG_ACCESS_MAP | KERNEL_INTR
        | STATIC_INTR => Some(()),
        DEVICE_INFO => copy(f, 0, g, 0, 4),
        SM_ORDER => copy(f, 6152, g, 10248, 16), // GR route
        _ => copy(f, 0, g, 0, f.len()),
    }
}

/// Copies `n` SM order entries of 12 bytes to R620 entries of 20 bytes.
fn copy_sm_order(g: &mut [u8], to: usize, f: &[u8], from: usize, count: usize) -> Option<()> {
    for i in 0..count {
        let src = at(from, i, 12);
        let dst = at(to, i, 20);
        g.get_mut(dst..dst.checked_add(20)?)?.fill(0);
        // gpcId, localTpcId, localSmId, globalTpcId, virtualGpcId
        copy(g, dst, f, src, 10)?;
        // migratableTpcId
        copy(g, dst.checked_add(12)?, f, src.checked_add(10)?, 2)?;
        // virtualTpcId: 570 has none, the global id is its value without MIG
        copy(g, dst.checked_add(18)?, f, src.checked_add(6)?, 2)?;
    }
    Some(())
}

/// Copies one engine's floorsweeping masks: 12 GPCs and 10 TPCs in 570.144,
/// 64 GPCs and 32 TPCs in R620.
fn copy_floorsweeping(g: &mut [u8], gb: usize, f: &[u8], fb: usize) -> Option<()> {
    let (mut s, mut d) = (fb, gb);
    // (570 length, R620 length) of each field in u32
    for (sn, dn) in [
        (1usize, 1usize), // gpcMask
        (12, 64),         // tpcMask
        (12, 64),         // tpcCount
        (1, 1),           // physGpcMask
        (12, 64),         // mmuPerGpc
        (10, 32),         // tpcToPesMap
        (12, 64),         // numPesPerGpc
        (12, 64),         // zcullMask
        (2, 2),           // physGfxGpcMask, numGfxTpc
    ] {
        copy(g, d, f, s, sn.checked_mul(4)?)?;
        s = at(s, sn, 4);
        d = at(d, dn, 4);
    }
    Some(())
}

/// Fills the guest's parameters `g`, which hold its request, from the 570
/// parameters `f` of a successful reply.
fn ctrl_reply(cmd: u32, f: &[u8], g: &mut [u8]) -> Option<()> {
    match cmd {
        RUSD_INIT => Some(()),
        PCE_CONFIG => copy(g, 8, f, 4, 20),
        NVENC_CAPS => {
            g.get_mut(..6)?.fill(0);
            copy(g, 0, f, 0, 4)
        }
        GPU_INFO | GPU_CACHED_INFO | FB_INFO => {
            let limit = info_limit(f.len());
            for off in info_entries(g) {
                let data = off.checked_add(4)?;
                let known = rd_u32(g, off)? < limit;
                let v = rd_u32(f, data).filter(|_| known).unwrap_or(0);
                wr_u32(g, data, v)?;
            }
            Some(())
        }
        KERNEL_INTR => {
            g.fill(0);
            copy(g, 0, f, 0, 2052)?; // tableLen and table
            for c in 0..7usize {
                // {u8 start, u8 end} becomes a mask of subtrees; 0xff is none
                let s = at(2052, c, 2);
                let (start, end) = (*f.get(s)?, *f.get(s.checked_add(1)?)?);
                let mask = if start <= end && end < 64 {
                    let up_to = u64::MAX.checked_shr(63u32.checked_sub(u32::from(end))?)?;
                    up_to & u64::MAX.checked_shl(u32::from(start))?
                } else {
                    0
                };
                wr_u64(g, at(2056, c, 8), mask)?;
            }
            wr_u32(g, 2120, NO_GIN_MESSAGE)
        }
        STATIC_INTR => {
            copy(g, 0, f, 0, 516)?;
            wr_u32(g, 516, NO_GIN_MESSAGE)
        }
        DEVICE_INFO => {
            g.fill(0);
            copy(g, 0, f, 0, 12)?;
            for i in 0..32usize {
                // engineData grew from 16 to 18 words
                let (s, d) = (at(12, i, 100), at(12, i, 108));
                copy(g, d, f, s, 64)?;
                copy(g, d.checked_add(72)?, f, s.checked_add(64)?, 36)?;
            }
            Some(())
        }
        SM_ORDER_ALL => {
            g.fill(0);
            for e in 0..8usize {
                let (s, d) = (at(0, e, 2884), at(0, e, 10244));
                copy_sm_order(g, d, f, s, 240)?;
                copy(g, d.checked_add(10240)?, f, s.checked_add(2880)?, 4)?;
            }
            Some(())
        }
        SM_ORDER => {
            copy_sm_order(g, 0, f, 0, 512)?;
            copy(g, 10240, f, 6144, 4)
        }
        FLOORSWEEPING => {
            g.fill(0);
            for e in 0..8usize {
                copy_floorsweeping(g, at(0, e, 1424), f, at(0, e, 296))?;
            }
            Some(())
        }
        GR_INFO => {
            g.fill(0);
            for e in 0..8usize {
                for i in 0..63usize {
                    wr_u32(g, at(at(0, e, 504), i, 8), to_u32(i)?)?;
                }
                copy(g, at(0, e, 504), f, at(0, e, 464), 464)?;
            }
            Some(())
        }
        PPC_MASKS => {
            g.fill(0);
            for e in 0..8usize {
                copy(g, at(0, e, 256), f, at(0, e, 48), 48)?;
            }
            Some(())
        }
        REG_ACCESS_MAP => {
            g.fill(0);
            copy(g, 0, f, 0, 8 + 4096)?;
            // profilingRangesSize and profilingRanges
            copy(g, 8 + 16384, f, 8 + 4096, 4100)
        }
        _ => copy(g, 0, f, 0, f.len()),
    }
}

/// The same control's number in 570.144.
fn ctrl_number(cmd: u32) -> u32 {
    match cmd {
        // DRAM encryption support and status moved down by one.
        0x2080_1357 => 0x2080_1358,
        0x2080_1358 => 0x2080_1359,
        c => c,
    }
}

/// Status of a control that is answered without the firmware.
fn local_ctrl_status(cmd: u32, params: &[u8]) -> Option<u32> {
    if cmd == DISPLAY_STATIC {
        return Some(NV_ERR_NOT_SUPPORTED);
    }
    let local = R620_ONLY_CTRLS.contains(&cmd)
        || R620_RESIZED_CTRLS.contains(&cmd)
        // Closed-source power and sensor controls. Their R620 layouts are
        // unknown, and the C module never forwards them either.
        || cmd & 0xffff_ff00 == 0x2080_a600
        // bInit is false: the guest releases its shared data page.
        || (cmd == RUSD_INIT && params.first() == Some(&0))
        || cmd == SET_ZBC_REFERENCED
        // An event that 570 does not have and so never raises. The guest
        // unloads if it cannot subscribe to it.
        || (cmd == EVENT_SET_NOTIFICATION
            && rd_u32(params, 0).is_some_and(|event| event >= NOTIFIERS_570));
    local.then_some(0)
}

// ---------------------------------------------------------------------------
// Requests and replies
// ---------------------------------------------------------------------------

/// What to do with a request after [`translate_request`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestAction {
    /// Hand the first `len` bytes of the output to the mediator.
    Forward {
        /// Length of the 570 request.
        len: usize,
    },
    /// The guest's buffer now holds the reply; send it back.
    Reply,
}

/// 570 parameter size of an allocation whose parameters changed in R620.
fn alloc_params_570(class: u32, len: usize) -> Option<usize> {
    match (class, len) {
        (0x9067, 16) => Some(12),                             // context share
        (0x90f1, 56) => Some(48),                             // VA space
        (0xa06c, 32) => Some(20),                             // channel group
        (c, CHAN_PARAMS) if c & 0xff == 0x6f => Some(CHAN_PARAMS_570), // GPFIFO channel
        _ => None,
    }
}

fn params_len(b: &[u8], size_off: usize, hdr: usize) -> Option<usize> {
    let len = usize::try_from(rd_u32(b, size_off)?).ok()?;
    (len <= b.len().checked_sub(hdr)?).then_some(len)
}

fn request_ctrl(guest: &mut [u8], out: &mut [u8]) -> Option<RequestAction> {
    let cmd = rd_u32(guest, 8)?;
    let len = params_len(guest, 16, CTRL_HDR)?;
    let params = guest.get(CTRL_HDR..CTRL_HDR.checked_add(len)?)?;
    if let Some(status) = local_ctrl_status(cmd, params) {
        if cmd == CARVEOUT_REGIONS {
            // Zero regions: the host's scanout carveout is not the guest's.
            guest.get_mut(CTRL_HDR..)?.fill(0);
        }
        wr_u32(guest, 12, status)?;
        return Some(RequestAction::Reply);
    }
    let fw_len = match ctrl_sizes(cmd) {
        Some((g, f)) if g == len => f,
        _ => len,
    };
    let total = CTRL_HDR_570.checked_add(fw_len)?;
    if total > MAX_RPC_PAYLOAD_SINGLE {
        wr_u32(guest, 12, NV_ERR_NOT_SUPPORTED)?;
        return Some(RequestAction::Reply);
    }
    let f = out.get_mut(CTRL_HDR_570..total)?;
    if fw_len == len {
        wr_bytes(f, 0, params)?;
    } else {
        f.fill(0);
        ctrl_request(cmd, params, f)?;
    }
    copy(out, 0, guest, 0, CTRL_HDR_570)?;
    wr_u32(out, 8, ctrl_number(cmd))?;
    wr_u32(out, 16, to_u32(fw_len)?)?;
    Some(RequestAction::Forward { len: total })
}

fn request_alloc(guest: &mut [u8], out: &mut [u8]) -> Option<RequestAction> {
    let len = params_len(guest, 20, ALLOC_HDR)?;
    if rd_u32(guest, 12)? == ACCESS_BIT_BUFFER {
        wr_u32(guest, 16, 0)?;
        return Some(RequestAction::Reply);
    }
    let fw_len = alloc_params_570(rd_u32(guest, 12)?, len).unwrap_or(len);
    let total = ALLOC_HDR.checked_add(fw_len)?;
    if total > MAX_RPC_PAYLOAD_SINGLE {
        return None;
    }
    copy(out, 0, guest, 0, ALLOC_HDR)?;
    wr_u32(out, 20, to_u32(fw_len)?)?;
    if len == CHAN_PARAMS && fw_len == CHAN_PARAMS_570 {
        copy(out, ALLOC_HDR, guest, ALLOC_HDR, 32)?;
        copy(out, ALLOC_HDR + 32, guest, ALLOC_HDR + 36, 32)?; // hUserdMemory
        copy(out, ALLOC_HDR + 64, guest, ALLOC_HDR + 72, CHAN_PARAMS_570 - 64)?;
    } else {
        copy(out, ALLOC_HDR, guest, ALLOC_HDR, fw_len)?;
    }
    Some(RequestAction::Forward { len: total })
}

/// R620 puts `pageArrayGranularity` and `numaNode` before the page descriptor.
fn request_alloc_memory(guest: &[u8], out: &mut [u8]) -> Option<RequestAction> {
    let entries = guest.len().checked_sub(56)?;
    let len = entries.checked_add(48)?;
    // The entries are 4 KiB page numbers; no other granularity is mediated.
    if len > MAX_RPC_PAYLOAD_SINGLE || !matches!(rd_u32(guest, 44)?, 0 | 0x1000) {
        return None;
    }
    copy(out, 0, guest, 0, 44)?;
    wr_u32(out, 44, 0)?;
    copy(out, 48, guest, 56, entries)?;
    Some(RequestAction::Forward { len })
}

/// Translates the guest's R620 request into `out` for the mediator, or turns
/// `guest` into the reply.
///
/// Returns `None` if the request is malformed; send it back with an RPC error.
#[must_use]
pub fn translate_request(function: u32, guest: &mut [u8], out: &mut [u8]) -> Option<RequestAction> {
    match function {
        RPC_FN_GSP_RM_CONTROL => request_ctrl(guest, out),
        RPC_FN_GSP_RM_ALLOC => request_alloc(guest, out),
        RPC_FN_ALLOC_MEMORY => request_alloc_memory(guest, out),
        _ => {
            if guest.len() > MAX_RPC_PAYLOAD_SINGLE {
                return None;
            }
            wr_bytes(out, 0, guest)?;
            Some(RequestAction::Forward { len: guest.len() })
        }
    }
}

fn reply_ctrl(guest: &[u8], fw: &[u8], out: &mut [u8]) -> Option<()> {
    let len = params_len(guest, 16, CTRL_HDR)?;
    let cmd = rd_u32(guest, 8)?;
    let status = rd_u32(fw, 12)?;
    wr_u32(out, 12, status)?;
    // Access rights stay 0, or the guest would cache the results of controls.
    wr_u32(out, 24, 0)?;
    wr_u32(out, 28, 0)?;
    let f = fw.get(CTRL_HDR_570..)?;
    let g = out.get_mut(CTRL_HDR..CTRL_HDR.checked_add(len)?)?;
    match ctrl_sizes(cmd) {
        Some((gl, fl)) if gl == len => {
            // A failed control leaves the guest's own params in place.
            if status == 0 {
                match f.get(..fl) {
                    Some(f) => ctrl_reply(cmd, f, g)?,
                    None => wr_u32(out, 12, NV_ERR_GENERIC)?,
                }
            }
            Some(())
        }
        _ => copy(g, 0, f, 0, len.min(f.len())),
    }
}

fn reply_alloc(guest: &[u8], fw: &[u8], out: &mut [u8]) -> Option<()> {
    let len = params_len(guest, 20, ALLOC_HDR)?;
    copy(out, 0, fw, 0, 20)?; // handles, class, status
    let f = fw.get(ALLOC_HDR..).unwrap_or(&[]);
    let g = out.get_mut(ALLOC_HDR..ALLOC_HDR.checked_add(len)?)?;
    match alloc_params_570(rd_u32(guest, 12)?, len) {
        Some(CHAN_PARAMS_570) if len == CHAN_PARAMS => {
            if f.len() >= CHAN_PARAMS_570 {
                copy(g, 0, f, 0, 32)?;
                copy(g, 36, f, 32, 32)?;
                copy(g, 72, f, 64, CHAN_PARAMS_570 - 64)?;
            }
            Some(())
        }
        Some(fl) => copy(g, 0, f, 0, fl.min(f.len())),
        None => copy(g, 0, f, 0, len.min(f.len())),
    }
}

/// Translates the mediator's 570 reply `fw` to the guest's request `guest`.
/// Returns the reply length in `out`.
#[must_use]
pub fn translate_reply(function: u32, guest: &[u8], fw: &[u8], out: &mut [u8]) -> Option<usize> {
    if !matches!(
        function,
        RPC_FN_GSP_RM_CONTROL | RPC_FN_GSP_RM_ALLOC | RPC_FN_ALLOC_MEMORY
    ) {
        wr_bytes(out, 0, fw)?;
        return Some(fw.len());
    }
    let out = out.get_mut(..guest.len())?;
    wr_bytes(out, 0, guest)?;
    // A reply too short to carry a status leaves the RPC result to report it.
    let _ = match function {
        RPC_FN_GSP_RM_CONTROL => reply_ctrl(guest, fw, out),
        RPC_FN_GSP_RM_ALLOC => reply_alloc(guest, fw, out),
        _ => Some(()),
    };
    Some(guest.len())
}

/// Length of the whole request that starts with the record payload `first`:
/// longer than `first` if continuation records follow.
#[must_use]
pub fn request_len(function: u32, first: &[u8]) -> usize {
    let full = match function {
        RPC_FN_GSP_RM_CONTROL => rd_u32(first, 16)
            .and_then(|n| usize::try_from(n).ok())
            .and_then(|n| n.checked_add(CTRL_HDR)),
        _ => None,
    };
    // Only a record filled to the limit has a continuation.
    full.filter(|_| first.len() >= MAX_PAYLOAD)
        .unwrap_or(0)
        .max(first.len())
}
