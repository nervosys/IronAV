//! Runs the browser UI's job form code under Node (`tests/ui_js/job_form.js`). Skipped, with a note,
//! where `node` is not installed; GitHub's hosted runners have it.

use std::path::Path;
use std::process::Command;

#[test]
fn the_job_form_sends_only_the_chosen_encoders_options_and_refuses_jobs_whose_input_does_not_open() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if Command::new("node").arg("--version").output().is_err() {
        eprintln!("skipped: node is not installed");
        return;
    }
    let out = Command::new("node").arg(dir.join("tests/ui_js/job_form.js")).arg(dir.join("src/ui.html")).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}{}", String::from_utf8_lossy(&out.stderr));
}
