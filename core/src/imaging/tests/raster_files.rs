use image::{
    ExtendedColorType, ImageEncoder,
    codecs::{jpeg::JpegEncoder, png::PngEncoder},
};

use super::*;

#[cfg(unix)]
#[test]
fn user_selected_links_must_resolve_to_regular_images() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("image");
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&path, &link).expect("symlink");
    assert_eq!(open(&link, &ACTIVE).err(), Some(Error::Read));
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&[0, 255], 2, 1, ExtendedColorType::L8)
        .expect("PNG");
    std::fs::write(&path, png).expect("image");
    assert_eq!(
        open(&link, &ACTIVE).expect("linked image").samples,
        [0, 255]
    );
    assert_eq!(open(dir.path(), &ACTIVE).err(), Some(Error::Read));
}

#[test]
fn rendered_exports_preserve_their_range_and_reject_color() {
    let mut png = Vec::new();
    let pixels = [256u16, 1024, 4095].map(u16::to_ne_bytes).concat();
    PngEncoder::new(&mut png)
        .write_image(&pixels, 3, 1, ExtendedColorType::L16)
        .expect("PNG");
    let image = raster::decode(&png, &ACTIVE).expect("image");
    assert_eq!(image.samples, [256, 1024, 4095]);
    assert_eq!(gray(&image, image.original), [1, 4, 16]);
    assert_eq!(image.full_range, WindowLevel::range(256., 4095.));
    let mut jpeg = Vec::new();
    JpegEncoder::new(&mut jpeg)
        .encode(&[80; 64], 8, 8, ExtendedColorType::L8)
        .expect("JPEG");
    let image = raster::decode(&jpeg, &ACTIVE).expect("image");
    assert_eq!(gray(&image, image.original), [80; 64]);
    assert_eq!(
        raster::decode(&jpeg[..jpeg.len() - 2], &ACTIVE).err(),
        Some(Error::Invalid)
    );
    let mut rgb = Vec::new();
    PngEncoder::new(&mut rgb)
        .write_image(&[20, 30, 40], 1, 1, ExtendedColorType::Rgb8)
        .expect("color");
    assert_eq!(raster::decode(&rgb, &ACTIVE).err(), Some(Error::Grayscale));
}

#[test]
fn rejects_raster_exports_that_require_an_exif_flip() {
    // A little-endian TIFF header with a single horizontal mirror request.
    let exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x02\0\0\0\0\0\0\0";
    let mut png = Vec::new();
    let mut writer = PngEncoder::new(&mut png);
    writer
        .set_exif_metadata(exif.to_vec())
        .expect("orientation");
    writer
        .write_image(&[0, 255], 2, 1, ExtendedColorType::L8)
        .expect("PNG");
    let mut jpeg = Vec::new();
    let mut writer = JpegEncoder::new(&mut jpeg);
    writer
        .set_exif_metadata(exif.to_vec())
        .expect("orientation");
    writer
        .encode(&[0, 255], 2, 1, ExtendedColorType::L8)
        .expect("JPEG");
    for bytes in [&png, &jpeg] {
        assert_eq!(
            raster::decode(bytes, &ACTIVE).err(),
            Some(Error::Presentation)
        );
    }
}

#[test]
fn validates_the_primary_orientation_before_the_decoder_can_discard_it() {
    fn decode(exif: &[u8]) -> Result<Radiograph> {
        let mut png = Vec::new();
        let mut writer = PngEncoder::new(&mut png);
        writer.set_exif_metadata(exif.to_vec()).expect("EXIF");
        writer
            .write_image(&[0, 255], 2, 1, ExtendedColorType::L8)
            .expect("PNG");
        raster::decode(&png, &ACTIVE)
    }

    // Big-endian EXIF with an IFD starting two bytes after the TIFF header.
    fn directory(orientations: &[(u16, u32, u16)]) -> Vec<u8> {
        let mut bytes = b"MM\0*\0\0\0\x0a\0\0".to_vec();
        bytes.extend((orientations.len() as u16).to_be_bytes());
        for &(kind, count, value) in orientations {
            bytes.extend(0x0112_u16.to_be_bytes());
            bytes.extend(kind.to_be_bytes());
            bytes.extend(count.to_be_bytes());
            bytes.extend(value.to_be_bytes());
            bytes.extend([0; 2]);
        }
        bytes.extend([0; 4]);
        bytes
    }

    let identity = (3, 1, 1);
    let valid = directory(&[identity]);
    assert!(decode(&valid).is_ok());
    let duplicate = directory(&[identity, (3, 1, 2)]);
    for bytes in [&duplicate[..], &valid[..20], &valid[..8]] {
        assert_eq!(decode(bytes).err(), Some(Error::Presentation));
    }
    for field in [(4, 1, 1), (3, 2, 1), (3, 1, 0), (3, 1, 9)] {
        assert_eq!(
            decode(&directory(&[field])).err(),
            Some(Error::Presentation)
        );
    }
}

#[test]
fn jpeg_rejects_overwritten_or_late_metadata_and_skips_nested_payloads() {
    fn segment(marker: u8, data: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0xff, marker];
        bytes.extend(((data.len() + 2) as u16).to_be_bytes());
        bytes.extend(data);
        bytes
    }

    let mut jpeg = Vec::new();
    JpegEncoder::new(&mut jpeg)
        .encode(&[80; 64], 8, 8, ExtendedColorType::L8)
        .expect("JPEG");
    let (start, rest) = jpeg.split_at(2);
    let (jfif, rest) = rest.split_at(2 + usize::from(u16::from_be_bytes([rest[2], rest[3]])));
    assert_eq!(&jfif[4..9], b"JFIF\0");
    let (scan, end) = rest.split_at(rest.len() - 2);
    let decode = |parts: &[&[u8]]| raster::decode(&parts.concat(), &ACTIVE);
    let exif = |value| {
        let mut data = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        data.extend([value, 0, 0, 0, 0, 0, 0, 0]);
        segment(0xe1, &data)
    };
    let flip = exif(2);
    let identity = exif(1);
    let comment = segment(0xfe, &flip);
    assert!(decode(&[start, jfif, &comment, &identity, scan, end]).is_ok());
    for invalid in [
        vec![start, jfif, &flip, &identity, scan, end],
        vec![start, jfif, &identity, &identity, scan, end],
        vec![start, jfif, scan, &flip, end],
        vec![start, jfif, jfif, scan, end],
        vec![start, scan, jfif, end],
    ] {
        assert_eq!(decode(&invalid).err(), Some(Error::Presentation));
    }
}

#[test]
fn rejects_jpeg_with_a_premature_end_of_image_marker() {
    let mut bytes = Vec::new();
    let gradient: Vec<_> = (0..4096).map(|n| (n % 256) as u8).collect();
    JpegEncoder::new(&mut bytes)
        .encode(&gradient, 64, 64, ExtendedColorType::L8)
        .expect("JPEG");
    let scan = bytes
        .windows(2)
        .position(|p| p == [0xff, 0xda])
        .expect("scan");
    bytes.truncate(scan + 16);
    bytes.extend([0xff, 0xd9]);
    assert_eq!(raster::decode(&bytes, &ACTIVE).err(), Some(Error::Invalid));
}

#[test]
fn png_requires_a_complete_verified_datastream() {
    let mut bytes = vec![];
    PngEncoder::new(&mut bytes)
        .write_image(&[0, 127, 255], 3, 1, ExtendedColorType::L8)
        .expect("PNG");
    for end in bytes.len() - 12..bytes.len() {
        assert_eq!(
            raster::decode(&bytes[..end], &ACTIVE).err(),
            Some(Error::Invalid),
            "truncated by {} bytes",
            bytes.len() - end
        );
    }
    *bytes.last_mut().expect("checksum") ^= 1;
    assert_eq!(raster::decode(&bytes, &ACTIVE).err(), Some(Error::Invalid));
}

#[test]
fn rejects_ambiguous_png_presentation_even_when_the_decoder_ignores_a_chunk() {
    use png::chunk::{ChunkType, eXIf, iTXt, pHYs, tEXt, tRNS};
    type Chunk<'a> = (ChunkType, &'a [u8]);

    fn decode(before: &[Chunk<'_>], after: &[Chunk<'_>]) -> Result<Radiograph> {
        let mut bytes = Vec::new();
        let mut writer = png::Encoder::new(&mut bytes, 2, 1)
            .write_header()
            .expect("header");
        for &(kind, data) in before {
            writer.write_chunk(kind, data).expect("metadata");
        }
        writer.write_image_data(&[0, 255]).expect("pixels");
        for &(kind, data) in after {
            writer.write_chunk(kind, data).expect("late metadata");
        }
        writer.finish().expect("end");
        raster::decode(&bytes, &ACTIVE)
    }

    let density = (pHYs, b"\0\0\0\x01\0\0\0\x02\0".as_slice());
    let exif = (eXIf, b"II*\0\x08\0\0\0\0\0\0\0\0\0".as_slice());
    assert!(decode(&[exif], &[]).is_ok());
    assert!(decode(&[], &[exif]).is_err());
    assert!(decode(&[exif, exif], &[]).is_err());
    assert!(decode(&[density, density], &[]).is_err());
    assert!(decode(&[], &[density]).is_err());
    assert!(decode(&[], &[(tRNS, &[0, 0])]).is_err());
    assert!(decode(&[(pHYs, &[0; 8])], &[]).is_err());
    assert!(decode(&[(eXIf, b"II*")], &[]).is_err());
    assert!(decode(&[(tEXt, b"Comment\0ordinary text")], &[]).is_ok());
    assert!(decode(&[(tEXt, b"Raw profile type exif\0")], &[]).is_err());
    let xmp = (
        iTXt,
        b"XML:com.adobe.xmp\0\0\0\0\0<tiff:Orientation>6</tiff:Orientation>".as_slice(),
    );
    assert!(decode(&[], &[xmp]).is_err());
}

#[test]
fn png_pixel_density_preserves_aspect_and_packed_grayscale() {
    let mut bytes = vec![];
    {
        let mut encoder = png::Encoder::new(&mut bytes, 4, 1);
        encoder.set_depth(png::BitDepth::Two);
        encoder.set_pixel_dims(Some(png::PixelDimensions {
            xppu: 150,
            yppu: 100,
            unit: png::Unit::Meter,
        }));
        encoder
            .write_header()
            .expect("header")
            .write_image_data(&[0b00_01_10_11])
            .expect("pixels");
    }
    let image = raster::decode(&bytes, &ACTIVE).expect("PNG");
    assert_eq!(image.samples, [0, 85, 170, 255]);
    assert_eq!(image.row_aspect, 1.5);
}

#[test]
fn jpeg_jfif_density_preserves_pixel_aspect() {
    use image::codecs::jpeg::{PixelDensity, PixelDensityUnit};
    let mut bytes = vec![];
    let mut encoder = JpegEncoder::new(&mut bytes);
    encoder.set_pixel_density(PixelDensity {
        density: (1, 2),
        unit: PixelDensityUnit::PixelAspectRatio,
    });
    encoder
        .encode(&[80; 64], 8, 8, ExtendedColorType::L8)
        .expect("JPEG");
    let image = raster::decode(&bytes, &ACTIVE).expect("JPEG");
    assert_eq!(image.row_aspect, 0.5);
}

#[test]
fn rejects_concatenated_rasters_and_animated_png() {
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&[64, 128], 2, 1, ExtendedColorType::L8)
        .expect("PNG");
    let mut jpeg = Vec::new();
    JpegEncoder::new(&mut jpeg)
        .encode(&[64, 128], 2, 1, ExtendedColorType::L8)
        .expect("JPEG");
    for bytes in [png, jpeg] {
        assert!(raster::decode(&bytes.repeat(2), &ACTIVE).is_err());
    }
    for frames in [1, 2] {
        let mut apng = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut apng, 2, 1);
            encoder.set_animated(frames, 0).expect("animation");
            let mut writer = encoder.write_header().expect("header");
            for _ in 0..frames {
                writer.write_image_data(&[0, 12]).expect("frame");
            }
        }
        assert_eq!(raster::decode(&apng, &ACTIVE).err(), Some(Error::Frames));
    }
}
