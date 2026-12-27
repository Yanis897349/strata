#![cfg(test)]

use std::{env, fs, path::Path, process::Command};

use tempfile::TempDir;

fn repository() -> TempDir {
    let dir = tempfile::tempdir().expect("temporary directory");
    let root = dir.path();
    git(root, &["init", "--quiet"]);
    fs::copy("../.gitignore", root.join(".gitignore")).expect("copy project exclusions");
    fs::write(root.join("README.md"), "[Guide](docs/guide.md)").expect("README");
    fs::write(root.join("AGENTS.md"), "[Start](README.md)").expect("agent instructions");
    fs::create_dir(root.join("docs")).expect("docs");
    fs::write(root.join("docs/guide.md"), "[Back](../README.md)").expect("guide");
    git(root, &["add", "."]);
    dir
}

// A hook can pass its real index or worktree through the environment.
fn isolated(root: &Path, program: &str) -> Command {
    let mut command = Command::new(program);
    for (key, _) in env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            command.env_remove(key);
        }
    }
    command
        .current_dir(root)
        .env("GIT_CONFIG_GLOBAL", root.join(".git/unused-config"))
        .env("GIT_CONFIG_NOSYSTEM", "1");
    command
}

fn git(root: &Path, args: &[&str]) {
    let status = isolated(root, "git").args(args).status().expect("git");
    assert!(status.success(), "git {args:?} failed");
}

fn check(root: &Path) -> Result<(), String> {
    let output = isolated(root, env!("CARGO_BIN_EXE_xtask"))
        .arg("--repo")
        .output()
        .expect("run repository checks");
    if output.status.success() {
        Ok(())
    } else {
        let mut log = output.stdout;
        log.extend(output.stderr);
        Err(String::from_utf8_lossy(&log).into_owned())
    }
}

#[test]
fn forced_study_and_weights_are_rejected_without_logging_paths() {
    let repo = repository();
    let root = repo.path();
    git(root, &["config", "core.ignoreCase", "false"]);
    let study = "training/view2/evaluation.json";
    fs::create_dir_all(root.join("training/view2")).expect("contract directory");
    fs::write(root.join(study), "{}").expect("public study contract");
    git(root, &["add", study]);
    let files = [
        "synthetic.DcM",
        "synthetic.dicom.gz",
        "synthetic.JPG",
        "synthetic.ONNX",
        "synthetic.TgZ",
        "synthetic.tgz.part",
        "synthetic.Parquet.part",
        "CHARDI_label.xlsx",
        "idc-index-26.whl",
        "rotation.json",
        "inspiration.json",
        "frozen.json",
        "evaluation.json",
        "view-64.json",
        "view-128.json",
        "view-frozen.json",
        "view-evaluation.json",
        "view2-consistent.json",
        "external-audit.json",
        "frontal.csv",
        "lateral.csv",
    ];
    for file in files {
        fs::write(root.join(file), []).expect("empty placeholder");
        git(root, &["check-ignore", "--quiet", file]);
        git(root, &["add", "--force", file]);
    }
    let check_rejected = || {
        let error = check(root).expect_err("tracked artifacts");
        assert!(
            error.contains(&format!("{} tracked file", files.len())),
            "{error}"
        );
        assert!(!error.contains("synthetic"));
        assert!(files.iter().all(|file| !error.contains(file)));
    };
    check_rejected();

    fs::write(root.join(".gitignore"), "").expect("unstaged rule change");
    check_rejected();
}

#[test]
fn malformed_index_content_does_not_dump_file_bytes() {
    let repo = repository();
    let root = repo.path();
    fs::write(root.join(".gitignore"), [0xff, 42, 43]).expect("synthetic invalid UTF-8");
    git(root, &["add", ".gitignore"]);
    fs::write(root.join(".gitignore"), "").expect("working copy");
    let error = check(root).expect_err("invalid UTF-8");
    assert!(error.contains("non-UTF-8"), "{error}");
    assert!(!error.contains("255, 42, 43"), "{error}");
}

#[test]
fn extensionless_dicom_is_rejected_before_staging() {
    let repo = repository();
    write_header(&repo.path().join("synthetic"));
    let error = check(repo.path()).expect_err("DICOM file");
    assert!(error.contains("DICOM header"), "{error}");
    assert!(!error.contains("synthetic"));
}

fn write_header(file: &Path) {
    let mut bytes = [0u8; 132];
    bytes[128..].copy_from_slice(b"DICM");
    fs::write(file, bytes).expect("synthetic header");
}

#[test]
fn replacing_the_working_copy_does_not_hide_a_staged_header() {
    let repo = repository();
    let file = repo.path().join("synthetic");
    write_header(&file);
    git(repo.path(), &["add", "synthetic"]);
    git(
        repo.path(),
        &["update-index", "--assume-unchanged", "synthetic"],
    );
    fs::write(&file, "replacement").expect("unstaged replacement");

    let error = check(repo.path()).expect_err("staged study");
    assert!(error.contains("DICOM header"), "{error}");
    git(
        repo.path(),
        &["update-index", "--no-assume-unchanged", "synthetic"],
    );
    git(repo.path(), &["add", "synthetic"]);
    check(repo.path()).expect("safe replacement staged");
}

#[test]
fn follows_link_cycles_and_reports_disconnected_guides_and_broken_images() {
    let repo = repository();
    let root = repo.path();
    check(root).expect("valid guide with a backlink");

    fs::write(root.join("README.md"), "`[example](docs/guide.md)`").expect("code span");
    assert!(check(root).expect_err("orphan").contains("reachable"));

    fs::write(root.join("README.md"), "![example](docs/guide.md)").expect("embedded guide");
    assert!(
        check(root)
            .expect_err("not a navigation link")
            .contains("reachable")
    );

    fs::write(root.join("README.md"), "# App\n\n![demo](synthetic.png)").expect("missing image");
    let error = check(root).expect_err("broken image");
    assert!(error.contains("README.md:3"), "{error}");
    assert!(!error.contains("synthetic"));
}

#[test]
fn resolves_repository_links_without_reading_outside_the_tree() {
    let repo = repository();
    let root = repo.path();
    fs::write(root.join("docs/a file.md"), "[Home](/README.md)").expect("guide");
    fs::write(
        root.join("docs/guide.md"),
        "[Next](a%20file.md) [Folder](../docs/)",
    )
    .expect("links");
    check(root).expect("valid repository links");

    fs::write(root.join("AGENTS.md"), "[Outside](../README.md)").expect("outside link");
    assert!(
        check(root)
            .expect_err("outside link")
            .contains("AGENTS.md:1")
    );
}

#[test]
fn a_link_breaks_when_its_heading_disappears() {
    let repo = repository();
    let root = repo.path();
    fs::write(
        root.join("docs/guide.md"),
        "## Run `Strata`!\n\n[Again](#run-strata-1)\n\n## Run Strata\n",
    )
    .expect("duplicate headings");
    fs::write(root.join("README.md"), "[Guide](docs/guide.md#run-strata)").expect("section link");
    check(root).expect("links to both headings");

    fs::write(root.join("docs/guide.md"), "## Install").expect("renamed heading");
    let error = check(root).expect_err("broken section link");
    assert!(error.contains("README.md:1"), "{error}");
}
