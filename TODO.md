# TODO

Active work plan. Keep it current; shipped history goes to CHANGELOG.md.

## T-107: include the mobile builds in the release pipeline
The Android APK and the iOS simulator app must be built by the same `build` run that publishes the release, and attached to it. Done when `build.yml` calls the reusable `mobile.yml` on release runs, the `release` job collects both artifacts (with checksums), the unit tests pin the contract, and the docs/changelog describe it.

- [x] Confirm called workflows may keep `concurrency`/`env`/`permissions` and that their artifacts belong to the caller run
- [x] Make `mobile.yml` reusable (`workflow_call`) and give the APK the project version
- [x] Call `mobile.yml` from `build.yml`, wire it into `release.needs`, collect the APK and the iOS zip, extend `SHA256SUMS`
- [x] Update `tests/unit/test_mobile_workflow.py` and `tests/unit/test_build_workflow.py`
- [x] Update `docs/mobile.md`, `README.md`, `AGENTS.md`, `CHANGELOG.md`
- [ ] Run the quality gates and push
- [ ] Verify the mobile call in a real run and report what the release run proves

## T-106: Future suggestions (not implemented)
- [ ] `QProcess` runner for crash isolation (today the pipeline runs in a worker thread)
- [ ] Batching log lines in `LogView` (one `appendPlainText` per N lines)
- [ ] Qt Quick Controls for the mobile client (a native-feeling touch UI; `docs/mobile.md`)
- [ ] Resumable uploads + foreground service (Android) / background `NSURLSession` (iOS)
- [ ] A job list in the mobile client (the server keeps jobs for its TTL)
- [ ] Release signing and store publishing for the mobile packages
- [ ] A real `.app` bundle (`BUNDLE()`) for macOS
- [ ] Prune unused Qt modules/plugins from the frozen bundle to cut its size
