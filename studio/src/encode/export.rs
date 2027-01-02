//! Test the actual offline AVC path including order, MP4 composition and the
//! same Media Foundation decoder used by the editor. No capture is involved.
use super::*;
use crate::{
    library::scene_video::Pictures,
    mux::{Mux, Probe},
    video::ticks,
};

impl Encoder {
    fn reordered(v: Video) -> Result<Self> {
        ensure!(
            v.encoder == Acceleration::Software,
            "Offline software AVC required"
        );
        Self::open(Some(v.validate()?), None, None, true)
    }
    pub(crate) fn verified_export(v: Video) -> Result<Self> {
        probe(v)?;
        Self::reordered(v)
    }
}

fn probe(v: Video) -> Result<()> {
    let mut enc = Encoder::reordered(v)?;
    let header = enc.header().ok();
    let mut mux = Mux::new(Probe::default(), v, vec![], header.as_deref())?;
    mux.enable_composition();
    let mut previous = None;
    let mut reordered = false;
    let mut emit = |packet: Packet| -> Result<()> {
        if previous
            .replace(packet.time)
            .is_some_and(|t| t > packet.time)
        {
            reordered = true;
        }
        mux.video(packet)
    };
    let mut image = vec![0; v.nv12_size()];
    for i in 0..Probe::FRAMES {
        crate::pattern::reference_frame(v, i, &mut image);
        let time = ticks(i, v.fps);
        for packet in enc.push(&mf::sample_bytes(&image)?, time, ticks(i + 1, v.fps) - time)? {
            emit(packet)?;
        }
    }
    for packet in enc.finish()? {
        emit(packet)?;
    }
    ensure!(reordered, "AVC encoder did not reorder pictures");
    let movie = mux.finish()?.into_bytes();
    validate(Pictures::probe(&movie, 640)?, v, Probe::FRAMES)
}

fn validate(mut decoder: Pictures, v: Video, count: u64) -> Result<()> {
    for index in 0..count {
        let pic = decoder.at(ticks(index, v.fps) as u64)?;
        // Read the binary marker in the luma band. A duplicated first frame,
        // a misplaced B picture or a missing tail all fail this check.
        let mut got = 0;
        for bit in 0..8 {
            let x = (bit * 2 + 1) * (v.width as usize / 32) * pic.w / (2 * v.width as usize);
            let y = pic.h / 16;
            let level = *pic
                .bgra
                .get((y * pic.w + x) * 4)
                .context("AVC probe geometry")?;
            if level > 127 {
                got |= 1 << bit;
            }
        }
        ensure!(got == index, "AVC probe frame {index} displayed {got}");
    }
    Ok(())
}

#[test]
fn offline_picture_order() -> Result<()> {
    use crate::{library::scene_video::Input, mux::Movie};
    let _runtime = mf::MediaRuntime::start()?;
    let v = Video {
        width: 640,
        height: 360,
        kbps: 2000,
        fps: 30,
        encoder: Acceleration::Software,
    };
    probe(v)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("multi.mp4");
    let p = crate::session::Pipeline::export(v)?;
    let movie = crate::session::reference(p, 3, 1, Movie::create(&path)?)?;
    assert_eq!(movie.frames(), 90);
    let input = Input::file(std::fs::File::open(&path)?)?;
    validate(Pictures::open(&input, 0, 640)?, v, 90)?;
    Ok(())
}
