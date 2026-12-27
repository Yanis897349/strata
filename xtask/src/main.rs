mod docs;
mod repository;

use std::{env, process::Command};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let repo_only = match env::args_os().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--repo" => true,
        _ => return Err("usage: cargo verify [--repo]".into()),
    };

    let files = repository::check()?;
    docs::check(&files)?;
    println!("Repository checks passed");
    if repo_only {
        return Ok(());
    }

    for args in [
        &["fmt", "--all", "--check"][..],
        &[
            "clippy",
            "--locked",
            "--workspace",
            "--all-targets",
            "--features",
            "strata-core/view-comparison",
            "--",
            "-D",
            "warnings",
        ],
        &[
            "rustdoc",
            "--locked",
            "-p",
            "strata-core",
            "--lib",
            "--",
            "-D",
            "warnings",
        ],
        &["test", "--locked", "--workspace"],
        // Test the opt-in parity protocol separately from the default desktop build.
        &[
            "test",
            "--locked",
            "-p",
            "strata-core",
            "--example",
            "check_quality",
            "--features",
            "view-comparison",
        ],
        // Tests enable GPUI's test-support feature. Also link the real app.
        &["build", "--locked", "--bin", "strata"],
    ] {
        println!("cargo {}", args.join(" "));
        if !Command::new(env!("CARGO")).args(args).status()?.success() {
            return Err(format!("cargo {} failed", args[0]).into());
        }
    }
    Ok(())
}
