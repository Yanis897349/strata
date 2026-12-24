//! PS3.10 §7 and PS3.5 §7. Index top-level fields without copying values.
//! Never allocate from an element length or search for tag bytes in a value.
use std::sync::atomic::AtomicBool;
use vyna_dcm_core::{
    Tag, TransferSyntax, Vr,
    delimiter::{ITEM, ITEM_DELIMITATION, SEQUENCE_DELIMITATION},
    dictionary_vr, is_valid_uid,
    tags::*,
};

use crate::imaging::{Error, Result, check_cancel};

// The stream is already ordered. Index borrowed slices for the duration of
// decode and interpret only the attributes requested by the display path.
#[derive(Default)]
pub(super) struct Fields<'a>(Vec<(Tag, Vr, &'a [u8])>);

impl<'a> Fields<'a> {
    pub(super) fn get(&self, tag: Tag) -> Option<(Vr, &'a [u8])> {
        let index = self.0.binary_search_by_key(&tag, |field| field.0).ok()?;
        let (_, vr, bytes) = self.0[index];
        Some((vr, bytes))
    }

    pub(super) fn text(&self, tag: Tag) -> Result<Option<&'a str>> {
        let Some((vr, bytes)) = self.get(tag) else {
            return Ok(None);
        };
        if Some(vr) != dictionary_vr(tag) || bytes.len() > 1024 || !bytes.is_ascii() {
            return Err(Error::Invalid);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| Error::Invalid)?;
        Ok(Some(if vr == Vr::Ui {
            text.strip_suffix('\0').unwrap_or(text)
        } else {
            text.trim_matches(' ')
        }))
    }

    pub(super) fn uid(&self, tag: Tag) -> Result<&'a str> {
        self.text(tag)?
            .filter(|uid| is_valid_uid(uid))
            .ok_or(Error::Invalid)
    }

    pub(super) fn us(&self, tag: Tag) -> Result<u16> {
        let Some((Vr::Us, [a, b])) = self.get(tag) else {
            return Err(Error::Invalid);
        };
        Ok(u16::from_le_bytes([*a, *b]))
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    explicit: bool,
    remaining: usize,
    cancel: &'a AtomicBool,
}

impl<'a> Reader<'a> {
    fn word<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (word, tail) = self.bytes.split_first_chunk().ok_or(Error::Invalid)?;
        self.bytes = tail;
        Ok(*word)
    }

    fn header(&mut self) -> Result<(Tag, Vr, u32)> {
        check_cancel(self.cancel)?;
        self.remaining = self.remaining.checked_sub(1).ok_or(Error::TooLarge)?;
        let tag = Tag(
            u16::from_le_bytes(self.word()?),
            u16::from_le_bytes(self.word()?),
        );
        let (vr, len) = if self.explicit && !tag.is_delimiter() {
            let vr = Vr::from_bytes(self.word()?).ok_or(Error::Invalid)?;
            let len = if vr.uses_long_form() {
                if self.word::<2>()? != [0, 0] {
                    return Err(Error::Invalid);
                }
                u32::from_le_bytes(self.word()?)
            } else {
                u32::from(u16::from_le_bytes(self.word()?))
            };
            (vr, len)
        } else {
            let vr = if tag == PIXEL_DATA {
                Vr::Ow
            } else {
                dictionary_vr(tag).unwrap_or(Vr::Un)
            };
            (vr, u32::from_le_bytes(self.word()?))
        };
        if len != u32::MAX && !len.is_multiple_of(2) {
            return Err(Error::Invalid);
        }
        Ok((tag, vr, len))
    }

    fn value(&mut self, tag: Tag, vr: Vr, len: u32, depth: usize) -> Result<&'a [u8]> {
        if len != u32::MAX {
            return self.bytes.split_off(..len as usize).ok_or(Error::Invalid);
        }
        // Skip undefined-length sequences structurally. A nested icon may
        // have its own dimensions and Pixel Data. Never expose those above.
        if depth >= 32 {
            return Err(Error::TooLarge);
        }
        let end = match (tag, vr) {
            (PIXEL_DATA, _) => return Err(Error::TransferSyntax),
            (ITEM, _) => ITEM_DELIMITATION,
            (_, Vr::Sq | Vr::Un) => SEQUENCE_DELIMITATION,
            _ => return Err(Error::Invalid),
        };
        // Undefined-length UN has implicit little-endian contents (PS3.5 §6.2.2).
        let explicit = self.explicit;
        if tag != ITEM && vr == Vr::Un {
            self.explicit = false;
        }
        loop {
            let (child, vr, len) = self.header()?;
            if child == end && len == 0 {
                self.explicit = explicit;
                return Ok(&[]);
            }
            if (end == SEQUENCE_DELIMITATION && child != ITEM)
                || (end == ITEM_DELIMITATION && child.is_delimiter())
            {
                return Err(Error::Invalid);
            }
            self.value(child, vr, len, depth + 1)?;
        }
    }

    fn fields(&mut self, meta: bool) -> Result<Fields<'a>> {
        let mut fields = Fields::default();
        let mut last = if meta {
            FILE_META_INFORMATION_GROUP_LENGTH
        } else {
            Tag(2, u16::MAX)
        };
        while !self.bytes.is_empty() {
            let (tag, mut vr, len) = self.header()?;
            if tag <= last || tag.is_file_meta() != meta || tag.is_delimiter() {
                return Err(Error::Invalid);
            }
            last = tag;
            let bytes = self.value(tag, vr, len, 0)?;
            if !self.explicit && matches!(tag, PIXEL_PADDING_VALUE | PIXEL_PADDING_RANGE_LIMIT) {
                vr = if fields.us(PIXEL_REPRESENTATION)? == 1 {
                    Vr::Ss
                } else {
                    Vr::Us
                };
            }
            fields.0.push((tag, vr, bytes));
        }
        Ok(fields)
    }
}

pub(super) fn read<'a>(bytes: &'a [u8], cancel: &'a AtomicBool) -> Result<Fields<'a>> {
    let mut reader = Reader {
        bytes,
        explicit: true,
        remaining: 65_536,
        cancel,
    };
    if reader.header()? != (FILE_META_INFORMATION_GROUP_LENGTH, Vr::Ul, 4) {
        return Err(Error::Invalid);
    }
    let length = u32::from_le_bytes(reader.word()?) as usize;
    let (group, dataset) = reader
        .bytes
        .split_at_checked(length)
        .ok_or(Error::Invalid)?;
    reader.bytes = group;
    let meta = reader.fields(true)?;
    reader.explicit = match TransferSyntax::from_uid(meta.uid(TRANSFER_SYNTAX_UID)?) {
        Some(TransferSyntax::ExplicitVrLittleEndian) => true,
        Some(TransferSyntax::ImplicitVrLittleEndian) => false,
        _ => return Err(Error::TransferSyntax),
    };
    reader.bytes = dataset;
    let fields = reader.fields(false)?;
    if fields.uid(SOP_CLASS_UID)? != meta.uid(MEDIA_STORAGE_SOP_CLASS_UID)?
        || fields.uid(SOP_INSTANCE_UID)? != meta.uid(MEDIA_STORAGE_SOP_INSTANCE_UID)?
    {
        return Err(Error::Invalid);
    }
    Ok(fields)
}
