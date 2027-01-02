//! Additional hardware codecs are enabled only after decoding the actual
//! probe movie. We accept the 4:2:0 formats negotiated in encode.
use crate::{
    avc,
    video::{Acceleration, Packet, Video},
};
use anyhow::{ensure, Context, Result};

#[derive(Clone, Debug)]
pub enum Config {
    H264(avc::Parameters),
    Hevc(Vec<u8>),
    Av1(Vec<u8>),
}
impl Config {
    pub fn from_packet(enc: Acceleration, bytes: &[u8]) -> Result<Self> {
        match enc {
            Acceleration::Hevc | Acceleration::HevcHdr => {
                Ok(Self::Hevc(hevc_header(bytes, enc.hdr())?))
            }
            Acceleration::Av1 => Ok(Self::Av1(av1_header(bytes)?)),
            _ => Ok(Self::H264(avc::Parameters::from_annex_b(bytes)?)),
        }
    }
    pub fn avc(&self) -> Option<&avc::Parameters> {
        if let Self::H264(p) = self {
            Some(p)
        } else {
            None
        }
    }
    pub fn mp4(&self) -> (&'static [u8; 4], &'static [u8; 4], Vec<u8>) {
        match self {
            Self::H264(p) => (b"avc1", b"avcC", p.config()),
            Self::Hevc(h) => (b"hvc1", b"hvcC", h.clone()),
            Self::Av1(h) => (b"av01", b"av1C", h.clone()),
        }
    }
}
pub fn sample(enc: Acceleration, p: &Packet) -> Result<(bool, Vec<u8>)> {
    match enc {
        Acceleration::Hevc | Acceleration::HevcHdr => {
            let mut out = Vec::new();
            let (mut pic, mut key) = (false, false);
            for unit in avc::nals(&p.data) {
                let ty = hevc_type(unit)?;
                if matches!(ty, 32..=35 | 38) {
                    continue;
                }
                pic |= ty < 32;
                key |= matches!(ty, 16..=21);
                out.extend_from_slice(&u32::try_from(unit.len())?.to_be_bytes());
                out.extend_from_slice(unit);
            }
            ensure!(pic, "No HEVC picture");
            Ok((key, out))
        }
        Acceleration::Av1 => {
            let mut pic = false;
            let mut out = Vec::new();
            obus(&p.data, |ty, unit, _| {
                pic |= matches!(ty, 3 | 6);
                if !matches!(ty, 2 | 15) {
                    out.extend_from_slice(unit)
                }
                Ok(())
            })?;
            ensure!(pic, "No AV1 picture");
            Ok((p.clean, out))
        }
        _ => avc::sample(&p.data),
    }
}
fn hevc_type(nal: &[u8]) -> Result<u8> {
    ensure!(
        nal.len() > 2 && nal[0] & 128 == 0 && nal[1] & 7 != 0,
        "Invalid HEVC unit"
    );
    Ok((nal[0] >> 1) & 63)
}
// Extract profile_tier_level from the SPS RBSP. The 12-byte prefix is
// independent of coding block dimensions and optional sublayer details.
fn hevc_header(stream: &[u8], hdr: bool) -> Result<Vec<u8>> {
    let mut sets = [None; 3];
    for unit in avc::nals(stream) {
        let t = hevc_type(unit)?;
        if matches!(t, 32..=34) {
            ensure!(unit.len() <= 65535, "HEVC parameter set too large");
            sets[usize::from(t - 32)] = Some(unit);
        }
    }
    let sps = sets[1].context("Missing HEVC sequence header")?;
    let mut rbsp = Vec::with_capacity(13);
    let mut zeros = 0;
    for &byte in &sps[2..] {
        if zeros == 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        rbsp.push(byte);
        if rbsp.len() == 13 {
            break;
        }
    }
    ensure!(rbsp.len() == 13, "Truncated HEVC profile");
    let layers = 1 + ((rbsp[0] >> 1) & 7);
    ensure!(layers <= 7, "Invalid temporal layer count");
    if hdr {
        ensure!(rbsp[1] & 31 == 2, "Main 10 profile was not delivered");
    }
    let depth = if hdr { 0xfa } else { 0xf8 };
    let mut cfg = vec![1];
    cfg.extend_from_slice(&rbsp[1..]);
    cfg.extend_from_slice(&[
        0xf0,
        0,
        0xfc,
        0xfd,
        depth,
        depth,
        0,
        0,
        (layers << 3) | ((rbsp[0] & 1) << 2) | 3,
        3,
    ]);
    for (i, u) in sets.into_iter().enumerate() {
        let u = u.context("HEVC parameters missing")?;
        cfg.extend_from_slice(&[0x80 | 32 | (i as u8), 0, 1]);
        cfg.extend_from_slice(&(u.len() as u16).to_be_bytes());
        cfg.extend_from_slice(u);
    }
    Ok(cfg)
}

// Bounded, low-overhead AV1 bitstream. Require the size field so the
// decoder configuration can be separated from each temporal unit.
fn obu(src: &[u8]) -> Result<(u8, usize, usize)> {
    let head = *src.first().context("Missing AV1 OBU")?;
    ensure!(head & 0x83 == 2, "Unsupported AV1 OBU framing");
    let mut i = 1 + usize::from(head & 4 != 0);
    let mut n = 0usize;
    for shift in (0..35).step_by(7) {
        let v = *src.get(i).context("Missing AV1 size")?;
        i += 1;
        n |= usize::from(v & 127) << shift;
        if v & 128 == 0 {
            break;
        }
        ensure!(shift < 28, "AV1 OBU exceeds size limit");
    }
    let end = i.checked_add(n).context("AV1 OBU size overflow")?;
    ensure!(end <= src.len(), "Truncated AV1 OBU");
    Ok(((head >> 3) & 15, i, end))
}
fn obus(mut src: &[u8], mut visit: impl FnMut(u8, &[u8], &[u8]) -> Result<()>) -> Result<()> {
    while !src.is_empty() {
        let (kind, start, end) = obu(src)?;
        visit(kind, &src[..end], &src[start..end])?;
        src = &src[end..];
    }
    Ok(())
}

/// Only used for our fixed-size AV1 encoder output. Some encoders advertise
/// a larger dynamic resolution (e.g. 1920x1088 for 720p). Media Foundation
/// then fails to read the first frame from the fixed-size MP4. Keep av1C
/// and all repeated sequence headers consistent without changing frame OBUs.
pub(crate) fn fixed_av1_size(mut src: &mut [u8], v: Video) -> Result<()> {
    while !src.is_empty() {
        let (kind, start, end) = obu(src)?;
        let (unit, remaining) = src.split_at_mut(end);
        src = remaining;
        let body = &mut unit[start..];
        // AV1 §5.5.1. Main profile, no timing or display-delay fields and
        // one operating point with idc=0. Leave other layouts untouched.
        if kind != 1 || !body.starts_with(&[0, 0, 0]) {
            continue;
        }
        // The level starts at bit 24. A tier bit follows levels above 7.
        // Keep both width field lengths, since frame headers use them too.
        let mut bits = u64::from_be_bytes(
            body.get(1..9)
                .context("Missing AV1 dimensions")?
                .try_into()?,
        );
        let shift = 64 - 16 - 5 - u32::from(body[3] >> 3 > 7) - 8;
        let wb = ((bits >> (shift + 4)) & 15) as u32 + 1;
        let hb = ((bits >> shift) & 15) as u32 + 1;
        for (size, width, offset) in [(v.width, wb, shift - wb), (v.height, hb, shift - wb - hb)] {
            let mask = (1_u64 << width) - 1;
            let maximum = 1 + ((bits >> offset) & mask);
            ensure!(
                (1..=maximum).contains(&u64::from(size)),
                "Invalid AV1 frame size"
            );
            bits = (bits & !(mask << offset)) | (u64::from(size - 1) << offset);
        }
        body[1..9].copy_from_slice(&bits.to_be_bytes());
    }
    Ok(())
}
fn av1_header(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut cfg = None;
    obus(bytes, |kind, unit, body| {
        if kind != 1 {
            return Ok(());
        }
        // Main profile, video sequence, no decoder timing model. A codec
        // emitting another syntax must fail the probe before recording.
        ensure!(unit.len() <= 65535 && body.len() >= 4, "Invalid AV1 header");
        let word = u32::from_be_bytes(body[..4].try_into()?);
        ensure!(word >> 26 == 0, "Unsupported AV1 profile or timing model");
        let level = ((word >> 3) & 31) as u8;
        let tier = if level > 7 {
            ((word >> 2) & 1) as u8
        } else {
            0
        };
        let mut h = vec![0x81, level, (tier << 7) | 12, 0];
        h.extend_from_slice(unit);
        cfg = Some(h);
        Ok(())
    })?;
    cfg.context("Missing AV1 sequence header")
}

pub(crate) fn verify(
    v: crate::video::Video,
    device: &crate::gpu::Device,
    pool: &crate::gpu::Surfaces,
    mut enc: crate::encode::Encoder,
) -> Result<()> {
    use crate::{
        library::scene_video::Pictures,
        mux::{Mux, Probe},
        pattern,
        video::ticks,
    };
    let header = enc.header().ok();
    let mut mux = Mux::new(Probe::default(), v, vec![], header.as_deref())?;
    let mut hdr = v
        .encoder
        .hdr()
        .then(|| crate::capture::hdr::Probe::new(device, v))
        .transpose()?;
    let mut frame = vec![0; if hdr.is_some() { 0 } else { v.surface_size() }];
    for i in 0..Probe::FRAMES {
        let sample = if let Some(h) = &mut hdr {
            h.sample(device, pool, [0., 1., 2.5, 12.5][(i / 3) as usize])?
        } else {
            pattern::reference_frame(v, i, &mut frame);
            pool.upload(device, &frame)?
        };
        let time = ticks(i, v.fps);
        for packet in enc.push(&sample, time, ticks(i + 1, v.fps) - time)? {
            mux.video(packet)?;
        }
    }
    for p in enc.finish()? {
        mux.video(p)?;
    }
    let movie = mux.finish()?.into_bytes();
    #[cfg(test)]
    if v.encoder.hdr() {
        if let Some(dir) = std::env::var_os("SILUNE_CODEC_FIXTURE") {
            std::fs::write(std::path::Path::new(&dir).join("hdr-signal.mp4"), &movie)?;
        }
    }
    let mut decoder =
        Pictures::probe(&movie, 320).context("Windows cannot decode this codec. Select H.264.")?;
    let a = decoder.at(0)?.bgra.clone();
    let b = decoder.at(ticks(Probe::FRAMES - 1, v.fps) as u64)?;
    ensure!(a != b.bgra, "Test frames failed to decode");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_av1_size_preserves_frame_data_and_field_lengths() -> Result<()> {
        let v = Video {
            width: 1280,
            height: 720,
            encoder: Acceleration::Av1,
            ..Video::default()
        };
        // A 1280x720 stream from an encoder accepting up to 1920x1088.
        let source = b"\x0a\x0c\0\0\0\x42\xab\xbf\xc3\xfe\0\x10\xcc\x02";
        let target = b"\x0a\x0c\0\0\0\x42\xaa\x7f\xac\xfe\0\x10\xcc\x02";
        let frame = b"\x32\x04\x10\0\x08\x09";
        let mut data = [source.as_slice(), frame, source].concat();
        fixed_av1_size(&mut data, v)?;
        assert_eq!(data, [target.as_slice(), frame, target].concat());
        fixed_av1_size(&mut data, v)?;
        assert_eq!(av1_header(&data)?, av1_header(target)?);
        assert!(fixed_av1_size(&mut data, Video { width: 1920, ..v }).is_err());
        for n in 1..source.len() {
            assert!(fixed_av1_size(&mut source[..n].to_vec(), v).is_err());
        }
        let mut other = source.to_vec();
        other[4] = 1; // Different operating point.
        let original = other.clone();
        fixed_av1_size(&mut other, v)?;
        assert_eq!(other, original);
        Ok(())
    }

    #[test]
    fn bounded_main_profile_configuration() {
        let header = [10, 4, 0, 0, 0, 0x28];
        assert_eq!(&av1_header(&header).unwrap()[..4], &[0x81, 5, 12, 0]);
        for bad in [
            &[10, 254][..],
            &[10, 4, 0, 0],
            &[18, 1, 1],
            &[10, 4, 128, 0, 0, 0],
        ] {
            assert!(av1_header(bad).is_err());
        }
        let mut hevc = vec![
            0, 0, 1, 64, 1, 12, 0, 0, 1, 66, 1, 1, 1, 96, 0, 0, 3, 0, 144, 0, 0, 3, 0, 0, 3, 0, 120,
        ];
        assert!(hevc_header(&hevc, false).is_err());
        hevc.extend_from_slice(&[0, 0, 1, 68, 1, 192]);
        let config = hevc_header(&hevc, false).unwrap();
        assert_eq!(config[0], 1);
        assert_eq!(config[12], 120);
        assert_eq!(config[22], 3);
    }
    #[test]
    #[ignore = "Probe installed hardware only, synthetic media"]
    fn enumerate_hardware_codec_support() -> Result<()> {
        use crate::{
            mf::MediaRuntime,
            mux::Movie,
            session::{reference, Pipeline},
            video::Video,
        };
        let _mf = MediaRuntime::start()?;
        let tmp = tempfile::tempdir()?;
        let dir = std::env::var_os("SILUNE_CODEC_FIXTURE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| tmp.path().to_owned());
        for encoder in [
            Acceleration::HevcHdr,
            Acceleration::Hevc,
            Acceleration::Av1,
            Acceleration::Hardware,
        ] {
            let video = Video {
                encoder,
                width: 1280,
                height: 720,
                kbps: 6000,
                fps: 30,
            };
            match Pipeline::create(video, None) {
                Ok(p) => {
                    let name = p.description();
                    let m = reference(
                        p,
                        3,
                        2,
                        Movie::create(&dir.join(format!("{encoder:?}.mp4")))?,
                    )?;
                    ensure!(m.frames() == 90);
                    eprintln!("Verified {encoder:?} on {name}");
                }
                Err(e) if !encoder.h264() => eprintln!("Not available {encoder:?}: {e:#}"),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}
