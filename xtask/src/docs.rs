use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
};

use github_slugger::Slugger;
use percent_encoding::percent_decode_str;
use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd};

use crate::Result;

const README: &str = "README.md";

#[derive(Default)]
struct Page {
    headings: BTreeSet<String>,
    links: Vec<Link>,
}

struct Link {
    page: PathBuf,
    fragment: String,
    line: usize,
}

pub(super) fn check(files: &BTreeSet<PathBuf>) -> Result<()> {
    for entry in [README, "AGENTS.md"] {
        if !files.contains(Path::new(entry)) {
            return Err(format!("Missing {entry}").into());
        }
    }

    let mut pages = BTreeMap::new();
    for file in files.iter().filter(|file| is_markdown(file)) {
        pages.insert(file.clone(), parse(file, files)?);
    }
    for (source, page) in &pages {
        for link in &page.links {
            if !link.fragment.is_empty()
                && !pages
                    .get(&link.page)
                    .is_some_and(|page| page.headings.contains(&link.fragment))
            {
                return Err(format!(
                    "{}:{}: missing Markdown heading",
                    source.display(),
                    link.line
                )
                .into());
            }
        }
    }

    let mut pending = vec![PathBuf::from(README)];
    while let Some(path) = pending.pop() {
        if let Some(page) = pages.remove(&path) {
            pending.extend(page.links.into_iter().map(|link| link.page));
        }
    }
    if let Some(orphan) = pages.keys().find(|path| path.starts_with("docs")) {
        return Err(format!(
            "Link {} from a page reachable from {README}",
            orphan.display()
        )
        .into());
    }
    Ok(())
}

fn is_markdown(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
}

fn parse(source: &Path, files: &BTreeSet<PathBuf>) -> Result<Page> {
    let text = fs::read_to_string(source)?;
    let mut page = Page::default();
    let mut slugger = Slugger::default();
    let mut heading = None;
    for (event, span) in Parser::new_ext(&text, Options::ENABLE_TABLES).into_offset_iter() {
        let (url, image) = match event {
            Event::Start(Tag::Link { dest_url, .. }) => (dest_url, false),
            Event::Start(Tag::Image { dest_url, .. }) => (dest_url, true),
            Event::Start(Tag::Heading { .. }) => {
                heading = Some(String::new());
                continue;
            }
            Event::Text(text) | Event::Code(text) => {
                if let Some(title) = &mut heading {
                    title.push_str(&text);
                }
                continue;
            }
            Event::End(TagEnd::Heading(_)) => {
                if let Some(title) = heading.take() {
                    page.headings.insert(slugger.slug(&title));
                }
                continue;
            }
            _ => continue,
        };

        let (url, fragment) = url.split_once('#').unwrap_or((&url, ""));
        let local = url.split_once('?').map_or(url, |(path, _)| path);
        if local.contains(':') || local.starts_with("//") {
            continue;
        }
        let line = text[..span.start]
            .bytes()
            .filter(|&byte| byte == b'\n')
            .count()
            + 1;
        let mut target = resolve(source, local)
            .ok_or_else(|| format!("{}:{line}: invalid local path", source.display()))?;
        if !files.contains(&target) {
            if image || !files.iter().any(|file| file.starts_with(&target)) {
                return Err(format!("{}:{line}: broken local link", source.display()).into());
            }
            // A directory is a valid link. GitHub displays its README when present.
            target.push(README);
            if !files.contains(&target) {
                continue;
            }
        }
        if !image && is_markdown(&target) {
            page.links.push(Link {
                page: target,
                fragment: percent_decode_str(fragment).decode_utf8()?.into_owned(),
                line,
            });
        }
    }
    Ok(page)
}

// Resolve GitHub paths against repository entries, never the host filesystem.
fn resolve(source: &Path, url: &str) -> Option<PathBuf> {
    if url.is_empty() {
        return Some(source.to_owned());
    }
    let decoded = percent_decode_str(url).decode_utf8().ok()?;
    let mut target = source.parent()?.to_owned();
    for component in Path::new(decoded.as_ref()).components() {
        match component {
            Component::RootDir => target.clear(),
            Component::CurDir => {}
            Component::ParentDir => {
                if !target.pop() {
                    return None;
                }
            }
            Component::Normal(name) => target.push(name),
            Component::Prefix(_) => return None,
        }
    }
    Some(target)
}
