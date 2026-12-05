use simflow_workbench_lib::algorithm_capabilities;

#[test]
fn algorithm_report_is_the_actual_read_only_julia_cli_output() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent().unwrap().parent().unwrap();
    let result = algorithm_capabilities::query(root)
        .expect("the existing Julia CLI must answer the publication query");
    assert!(result.ok, "{}", result.stderr);
    let document = std::fs::read_to_string(root.join("docs/classic_algorithm_capabilities.md")).unwrap();
    let report = document.split_once("\n\n").unwrap().1;
    assert_eq!(result.stdout, report);
    assert!(result.stdout.contains("未验证范围"));
    assert!(!result.stdout.contains("CASE_COMPLETE"));
}
