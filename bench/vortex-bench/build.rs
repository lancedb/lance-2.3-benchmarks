use std::{fs, path::Path, process::Command};

fn parse_lock_package(lock: &str, name: &str) -> (String, String) {
    let mut in_pkg = false;
    let mut pkg_name = String::new();
    let mut version = String::new();
    let mut source = String::new();

    for raw_line in lock.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            if in_pkg && pkg_name == name {
                return (version, source);
            }
            in_pkg = true;
            pkg_name.clear();
            version.clear();
            source.clear();
            continue;
        }
        if !in_pkg {
            continue;
        }
        if let Some(val) = line.strip_prefix("name = ") {
            pkg_name = val.trim_matches('"').to_string();
        } else if let Some(val) = line.strip_prefix("version = ") {
            version = val.trim_matches('"').to_string();
        } else if let Some(val) = line.strip_prefix("source = ") {
            source = val.trim_matches('"').to_string();
        }
    }
    if in_pkg && pkg_name == name {
        return (version, source);
    }
    ("unknown".to_string(), "unknown".to_string())
}

fn cmd_stdout(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn extract_profile_dir(out_dir: &str) -> String {
    let parts: Vec<&str> = Path::new(out_dir)
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect();
    for idx in (1..parts.len()).rev() {
        if parts[idx] == "build" {
            return parts[idx - 1].to_string();
        }
    }
    "unknown".to_string()
}

fn main() {
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-changed=src/main.rs");

    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    let opt_level = std::env::var("OPT_LEVEL").unwrap_or_else(|_| "unknown".to_string());
    let debug = std::env::var("DEBUG").unwrap_or_else(|_| "unknown".to_string());
    let out_dir = std::env::var("OUT_DIR").unwrap_or_default();
    let profile_dir = extract_profile_dir(&out_dir);

    println!("cargo:rustc-env=BUILD_PROFILE={profile}");
    println!("cargo:rustc-env=BUILD_PROFILE_DIR={profile_dir}");
    println!("cargo:rustc-env=BUILD_OPT_LEVEL={opt_level}");
    println!("cargo:rustc-env=BUILD_DEBUG={debug}");

    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let rustc_version = cmd_stdout(&rustc, &["--version"]);
    println!("cargo:rustc-env=RUSTC_VERSION={rustc_version}");

    let mut harness_sha = cmd_stdout("git", &["rev-parse", "HEAD"]);
    if harness_sha != "unknown" {
        let is_dirty = Command::new("git")
            .args(["status", "--porcelain"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty())
            .unwrap_or(false);
        if is_dirty {
            harness_sha.push_str("-dirty");
        }
    }
    println!("cargo:rustc-env=HARNESS_GIT_SHA={harness_sha}");

    let lock = fs::read_to_string(Path::new("Cargo.lock")).unwrap_or_default();
    let (vortex_ver, vortex_src) = parse_lock_package(&lock, "vortex");
    let (arrow_ver, _) = parse_lock_package(&lock, "arrow-array");
    let (os_ver, _) = parse_lock_package(&lock, "object_store");

    println!("cargo:rustc-env=VORTEX_LOCKED_VERSION={vortex_ver}");
    println!("cargo:rustc-env=VORTEX_LOCKED_SOURCE={vortex_src}");
    println!("cargo:rustc-env=ARROW_LOCKED_VERSION={arrow_ver}");
    println!("cargo:rustc-env=OBJECT_STORE_LOCKED_VERSION={os_ver}");
}
