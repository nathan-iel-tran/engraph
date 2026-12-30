use serde_json::Value;

fn policy() -> Value {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/.github/review-policy.json"
    ))
    .expect("review-policy.json exists");
    serde_json::from_str(&raw).expect("review-policy.json is valid JSON")
}

fn list(policy: &Value, key: &str) -> Vec<String> {
    policy[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key} is an array"))
        .iter()
        .map(|v| v.as_str().expect("entries are strings").to_string())
        .collect()
}

#[test]
fn sensitive_paths_are_owner_only() {
    let owner_only = list(&policy(), "owner_only");
    let required = [
        "src/http.rs",
        "src/serve.rs",
        "src/main.rs",
        "src/config.rs",
        "src/obsidian.rs",
        "src/onboarding.rs",
        "src/llm.rs",
        "src/writer.rs",
        "skills/*",
        "tests/review_policy.rs",
        ".github/workflows/release.yml",
    ];
    for path in required {
        assert!(
            owner_only.iter().any(|p| p == path),
            "{path} must be owner_only"
        );
    }
}

#[test]
fn owner_only_files_exist() {
    let root = env!("CARGO_MANIFEST_DIR");
    for path in list(&policy(), "owner_only") {
        if path.contains('*') || !(path.starts_with("src/") || path.starts_with(".github/")) {
            continue;
        }
        assert!(
            std::path::Path::new(root).join(&path).exists(),
            "{path} is owner_only but missing: renamed? update the policy"
        );
    }
}

#[test]
fn agent_steering_files_are_not_landable() {
    let allow = list(&policy(), "land_allow");
    assert!(
        !allow.iter().any(|p| p.starts_with("skills")),
        "skills must never be in land_allow"
    );
}
