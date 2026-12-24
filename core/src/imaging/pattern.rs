//! A generated 12-bit target for trying the viewer without a study.
use super::{AtomicBool, Dimensions, Encoding, Radiograph, Result, Source, check_cancel};

pub(super) fn generate(cancel: &AtomicBool) -> Result<Radiograph> {
    let size = Dimensions::new(1024, 1024)?;
    let mut pixels = Vec::with_capacity(size.pixels());
    for y in -512..512 {
        check_cancel(cancel)?;
        pixels.extend((-512..512).map(|x| sample(x, y)));
    }
    Radiograph::from_samples(
        Source::TestPattern,
        size,
        1.,
        Encoding::unsigned(12),
        pixels,
        None,
        cancel,
    )
}

fn sample(x: i32, y: i32) -> u16 {
    let (u, v) = (x.abs(), y.abs());
    let radius = ((x * x + y * y) as f32).sqrt();
    if (u.max(v) - 492).abs() < 2 || (radius - 369.).abs() < 2. {
        return 3400;
    }
    if (400..464).contains(&v) && u < 448 {
        let ramp = if y < 0 { x + 448 } else { 447 - x };
        return if y < 0 {
            (ramp / 56 * 273) as u16
        } else {
            (ramp * 4095 / 895) as u16
        };
    }
    if radius < 155. {
        // Converging line pairs reveal the effect of magnification.
        if radius < 12. {
            return 2048;
        }
        return if ((y as f32).atan2(x as f32) * 36.).sin() > 0. {
            3900
        } else {
            190
        };
    }
    if radius < 359. {
        if (radius - 172.).abs() < 2. || (radius - 326.).abs() < 2. {
            return 3750;
        }
        let step = ((y as f32).atan2(x as f32) * 8. / std::f32::consts::PI).floor() as i32 + 8;
        let shade = (step % 16) * 240 + 240;
        if (205.0..295.0).contains(&radius) {
            return shade as u16;
        }
        return 1650;
    }
    if (288..448).contains(&u) && (216..376).contains(&v) {
        let period = if y < 0 { 8 } else { 3 };
        let bar = if x < 0 { u } else { v };
        return if (bar / period) % 2 == 0 { 3840 } else { 384 };
    }
    if u > 492 || v > 492 {
        0
    } else if u % 64 < 2 || v % 64 < 2 {
        840
    } else {
        400
    }
}
