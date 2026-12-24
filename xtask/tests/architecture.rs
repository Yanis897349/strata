use std::process::Command;

#[test]
fn the_core_and_probe_dependency_graph_excludes_gpui() {
    // Include optional and target-specific edges, plus build and dev dependencies
    // because the probe is an example. No cross-compilation is needed.
    let tree = Command::new(env!("CARGO"))
        .args([
            "tree",
            "--locked",
            "-p",
            "strata-core",
            "--all-features",
            "--target",
            "all",
            "--prefix",
            "none",
            "--color",
            "never",
        ])
        .output()
        .expect("run cargo tree");
    assert!(
        tree.status.success(),
        "could not inspect strata-core dependencies"
    );
    let packages = std::str::from_utf8(&tree.stdout).expect("Cargo package list");
    for name in packages
        .lines()
        .filter_map(|line| line.split_whitespace().next())
    {
        assert!(
            name != "gpui" && !name.starts_with("gpui_") && !name.starts_with("gpui-"),
            "keep {name} in the desktop package. Inspect cargo tree -p strata-core --all-features --target all -i {name}"
        );
    }
}
