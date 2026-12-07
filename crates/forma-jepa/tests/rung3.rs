use serde_json::Value;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

struct TestDir(PathBuf);

impl TestDir {
    fn new(label: &str) -> io::Result<Self> {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("forma-jepa-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn twelve_poses_preserve_physical_volume() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = TestDir::new("poses")?;
    let meshes = tmp.0.join("meshes");
    let out = tmp.0.join("poses");
    fs::create_dir(&meshes)?;
    let cube = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/e2e/fixtures/cube_40mm.stl");
    fs::copy(cube, meshes.join("cube.stl"))?;
    let status = Command::new(env!("CARGO_BIN_EXE_forma-jepa"))
        .args([
            "audit-meshes-v2",
            "--orient-set",
            "12",
            "--scales",
            "62",
            "--size",
            "32",
            "--mesh-dir",
        ])
        .arg(meshes)
        .arg("--out")
        .arg(&out)
        .status()?;
    assert!(status.success());
    let manifest: Value = serde_json::from_slice(&fs::read(out.join("manifest.json"))?)?;
    let entries = manifest["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 12);
    let volume = &entries[0]["volume_cm3"];
    assert!(volume.as_f64().unwrap() > 0.0);
    assert!(entries.iter().all(|entry| entry["volume_cm3"] == *volume));
    Ok(())
}

#[test]
fn blind_and_judged_quartets_match() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = TestDir::new("repair")?;
    let request = tmp.0.join("request.json");
    fs::write(&request, r#"[{"family_id":0,"p":[0.2,0.5,0.4,0.8]}]"#)?;
    let run = |out: &Path, options: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_forma-jepa"))
            .args(["eval-morph-batch", "--size", "32", "--req"])
            .arg(&request)
            .arg("--out")
            .arg(out)
            .args(options)
            .status()
    };
    let blind = tmp.0.join("blind");
    let judge = tmp.0.join("judge");
    assert!(run(&blind, &[])?.success());
    assert!(run(&judge, &["--audit", "--save-heatmaps"])?.success());
    let pixels = fs::read(blind.join("pixels.bin"))?;
    assert_eq!(pixels.len(), 4 * 32 * 32 * 3);
    assert_eq!(pixels, fs::read(judge.join("pixels.bin"))?);
    assert!(!blind.join("states.bin").exists());
    assert!(judge.join("states.bin").exists());
    assert!(!run(&judge, &[])?.success());
    Ok(())
}
