mod dicom_files;
mod display;
mod raster_files;

use std::collections::BTreeMap;

use tempfile::NamedTempFile;
use vyna_dcm_core::{Tag, TransferSyntax, Vr, sop_class, tags::*};

use super::*;

static ACTIVE: AtomicBool = AtomicBool::new(false);

struct Fixture {
    syntax: TransferSyntax,
    class: &'static str,
    fields: BTreeMap<Tag, (Vr, Vec<u8>)>,
}

impl Fixture {
    fn new() -> Self {
        let mut file = Self {
            syntax: TransferSyntax::ExplicitVrLittleEndian,
            class: sop_class::CR_IMAGE,
            fields: BTreeMap::new(),
        };
        file.text(SOP_INSTANCE_UID, Vr::Ui, "2.25.123");
        file.text(PHOTOMETRIC_INTERPRETATION, Vr::Cs, "MONOCHROME2");
        for (tag, value) in [
            (ROWS, 1),
            (COLUMNS, 3),
            (SAMPLES_PER_PIXEL, 1),
            (BITS_ALLOCATED, 8),
            (BITS_STORED, 8),
            (HIGH_BIT, 7),
            (PIXEL_REPRESENTATION, 0),
        ] {
            file.us(tag, value);
        }
        file.fields
            .insert(PIXEL_DATA, (Vr::Ob, vec![0, 127, 255, 42]));
        file
    }

    fn text(&mut self, tag: Tag, vr: Vr, value: &str) {
        self.fields.insert(tag, (vr, value.as_bytes().to_vec()));
    }

    fn us(&mut self, tag: Tag, value: u16) {
        self.fields
            .insert(tag, (Vr::Us, value.to_le_bytes().to_vec()));
    }

    fn encode(mut self) -> Vec<u8> {
        let mut meta = Vec::new();
        for (tag, uid) in [
            (MEDIA_STORAGE_SOP_CLASS_UID, self.class),
            (MEDIA_STORAGE_SOP_INSTANCE_UID, "2.25.123"),
            (TRANSFER_SYNTAX_UID, self.syntax.uid()),
        ] {
            element(&mut meta, true, tag, Vr::Ui, uid.as_bytes());
        }
        let mut bytes = Vec::new();
        element(
            &mut bytes,
            true,
            FILE_META_INFORMATION_GROUP_LENGTH,
            Vr::Ul,
            &(meta.len() as u32).to_le_bytes(),
        );
        bytes.extend(meta);
        self.text(SOP_CLASS_UID, Vr::Ui, self.class);
        for (tag, (vr, data)) in self.fields {
            element(&mut bytes, self.syntax.is_explicit_vr(), tag, vr, &data);
        }
        bytes
    }

    fn decode(self) -> Result<Radiograph> {
        dicom::decode(&self.encode(), &ACTIVE)
    }
}

fn element(out: &mut Vec<u8>, explicit: bool, tag: Tag, vr: Vr, bytes: &[u8]) {
    out.extend(tag.0.to_le_bytes());
    out.extend(tag.1.to_le_bytes());
    let len = bytes.len().next_multiple_of(2);
    if explicit {
        out.extend(vr.code());
        if vr.uses_long_form() {
            out.extend([0, 0]);
            out.extend((len as u32).to_le_bytes());
        } else {
            out.extend((len as u16).to_le_bytes());
        }
    } else {
        out.extend((len as u32).to_le_bytes());
    }
    out.extend_from_slice(bytes);
    if bytes.len() != len {
        out.push(if vr == Vr::Ui { 0 } else { b' ' });
    }
}

fn gray(image: &Radiograph, display: Display) -> Vec<u8> {
    image
        .render(display, &ACTIVE)
        .expect("frame")
        .pixels()
        .map(|p| {
            let [r, g, b, a] = p.0;
            assert_eq!([g, b, a], [r, r, 255]);
            r
        })
        .collect()
}
