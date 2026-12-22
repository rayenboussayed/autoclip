# TODO

Active work plan. Keep it current; shipped history goes to CHANGELOG.md.

## T-106: Future suggestions (not implemented)
- [ ] `QProcess` runner for crash isolation (today the pipeline runs in a worker thread)
- [ ] Batching log lines in `LogView` (one `appendPlainText` per N lines)
- [ ] Qt Quick Controls for the mobile client (a native-feeling touch UI; `docs/mobile.md`)
- [ ] Resumable uploads + foreground service (Android) / background `NSURLSession` (iOS)
- [ ] A job list in the mobile client (the server keeps jobs for its TTL)
- [ ] Release signing and store publishing for the mobile packages
- [ ] A real `.app` bundle (`BUNDLE()`) for macOS
- [ ] Prune unused Qt modules/plugins from the frozen bundle to cut its size
